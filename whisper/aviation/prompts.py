import argparse
import functools
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence

LEXICON_PATH = os.path.join(os.path.dirname(__file__), "lexicon.json")
MAX_WHISPER_PROMPT_TOKENS = 224
DEFAULT_PROMPT_TOKEN_BUDGET = 210

_BASE_PHRASEOLOGY = (
    "ATC radio, FAA JO 7110.65. "
    "zero one two tree four fife six seven eight niner point decimal. "
    "cleared for takeoff, cleared to land, line up and wait, hold short, taxiing, "
    "squawk, ident, contact, monitor, altimeter, flight level, heading, "
    "radar contact, ILS, RNAV, VOR, RVR, ATIS, D-ATIS, PDC, CPDLC, "
    "LAHSO, TCAS, PIREP, SIGMET, AIRMET, METAR, NOTAM, windshear, "
    "MAYDAY, PAN-PAN, roger, wilco, affirm, negative, expedite, heavy."
)

_TOKEN_CHUNK_RE = re.compile(r"[A-Z]{2,}|[A-Za-z]+|\d+|[^\sA-Za-z\d]")


@functools.lru_cache(maxsize=1)
def load_aviation_lexicon(path: Optional[str] = None) -> Dict[str, Any]:
    """Load the bundled aviation lexicon JSON."""
    target = path or LEXICON_PATH
    with open(target, "r", encoding="utf-8") as handle:
        return json.load(handle)


def estimate_prompt_tokens(text: str) -> int:
    """Conservatively estimate Whisper BPE token count for a prompt string.

    Uses ``tiktoken`` (cl100k_base/gpt2) when available and falls back to a
    conservative regex-based subword estimator so zero external dependencies
    are required.
    """
    cleaned = text.strip()
    if not cleaned:
        return 0

    try:
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding("gpt2")
        return len(enc.encode(cleaned))
    except Exception:
        total = 0
        for chunk in _TOKEN_CHUNK_RE.findall(cleaned):
            if chunk.isupper() and len(chunk) >= 3:
                # Uppercase ICAO codes / STAR fixes split into 2-3 BPE tokens.
                total += max(2, (len(chunk) + 1) // 2)
            elif len(chunk) > 8:
                total += 2
            else:
                total += 1
        return total


def _append_within_budget(
    current: str,
    addition: str,
    token_budget: int,
    separator: str = ", ",
) -> Optional[str]:
    candidate = f"{current}{separator}{addition}" if current else addition
    if estimate_prompt_tokens(candidate) <= token_budget:
        return candidate
    return None


def build_aviation_prompt(
    region_id: Optional[str] = None,
    active_callsigns: Optional[Sequence[str]] = None,
    token_budget: int = DEFAULT_PROMPT_TOKEN_BUDGET,
    include_fixes: bool = True,
    include_callsigns: bool = True,
) -> str:
    """Build a compact Whisper ``--prompt`` string under Whisper's 224-token limit.

    Parameters
    ----------
    region_id:
        Optional region key from ``lexicon.json`` (e.g. ``"socal"``, ``"bay-area"``).
    active_callsigns:
        Optional live callsigns (e.g. from ADS-B) placed ahead of generic carriers.
    token_budget:
        Maximum estimated token count (capped at ``MAX_WHISPER_PROMPT_TOKENS``).
    include_fixes:
        Include verified region STAR/arrival fixes when ``region_id`` is provided.
    include_callsigns:
        Append high-priority airline telephony callsigns while budget remains.
    """
    if token_budget <= 0:
        raise ValueError("token_budget must be a positive integer")
    effective_budget = min(token_budget, MAX_WHISPER_PROMPT_TOKENS)

    lexicon = load_aviation_lexicon()
    prompt = _BASE_PHRASEOLOGY
    if estimate_prompt_tokens(prompt) > effective_budget:
        words = prompt.split()
        trimmed: List[str] = []
        for word in words:
            trial = " ".join(trimmed + [word])
            if estimate_prompt_tokens(trial) <= effective_budget:
                trimmed.append(word)
            else:
                break
        return " ".join(trimmed)

    if active_callsigns:
        cleaned_active = [c.strip() for c in active_callsigns if c and c.strip()]
        if cleaned_active:
            added = _append_within_budget(
                prompt,
                f"Active: {', '.join(cleaned_active)}.",
                effective_budget,
                separator=" ",
            )
            if added is not None:
                prompt = added

    if region_id is not None:
        regions = lexicon.get("regions", {})
        if region_id not in regions:
            valid = ", ".join(sorted(regions.keys()))
            raise KeyError(f"Unknown region_id '{region_id}'. Valid regions: {valid}")
        region = regions[region_id]
        region_items: List[str] = []
        region_items.extend(region.get("facilities", []))
        region_items.extend(region.get("airports", []))
        if include_fixes:
            region_items.extend(region.get("fixes", []))
        region_label = ", ".join(region_items)
        if region_label:
            added = _append_within_budget(
                prompt,
                f"Region {region['label']}: {region_label}.",
                effective_budget,
                separator=" ",
            )
            if added is not None:
                prompt = added
            else:
                for item in region_items:
                    step = _append_within_budget(prompt, item, effective_budget, " ")
                    if step is None:
                        break
                    prompt = step

    if include_callsigns:
        telephonies: List[str] = [
            entry["telephony"] for entry in lexicon.get("airlineCallsigns", [])
        ]
        # Add prioritized callsigns one by one while reserving room for a trailing period.
        prefix_added = False
        for name in telephonies:
            sep = " " if not prefix_added else ", "
            addition = f"Callsigns: {name}" if not prefix_added else name
            candidate = _append_within_budget(
                prompt, addition, effective_budget, separator=sep
            )
            if (
                candidate is None
                or estimate_prompt_tokens(f"{candidate}.") > effective_budget
            ):
                break
            prompt = candidate
            prefix_added = True
        if prefix_added and not prompt.endswith("."):
            prompt = f"{prompt}."

    return prompt


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print a ready-to-use whisper-cli --prompt string for ATC audio."
    )
    parser.add_argument(
        "--region",
        default=None,
        help="Optional region ID (e.g. socal, bay-area, ny-nj, ord).",
    )
    parser.add_argument(
        "--callsign",
        action="append",
        default=[],
        help="Active callsign to prioritize (repeatable).",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=DEFAULT_PROMPT_TOKEN_BUDGET,
        help=f"Max estimated token count (default {DEFAULT_PROMPT_TOKEN_BUDGET}).",
    )
    args = parser.parse_args()
    print(
        build_aviation_prompt(
            region_id=args.region,
            active_callsigns=args.callsign or None,
            token_budget=args.budget,
        )
    )


if __name__ == "__main__":
    main()
