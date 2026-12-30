import importlib.util
import json
import os
import re
import sys
import types
import unittest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_AVIATION_DIR = os.path.join(_REPO_ROOT, "whisper", "aviation")


def _load_aviation_package():
    """Import whisper.aviation normally, or standalone when torch is unavailable."""
    try:
        import whisper.aviation as pkg  # type: ignore

        return pkg
    except ModuleNotFoundError:
        pkg_name = "_whisper_aviation_standalone"
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [_AVIATION_DIR]
        sys.modules[pkg_name] = pkg
        for sub in ("prompts", "corrections", "__init__"):
            full = f"{pkg_name}.{sub}" if sub != "__init__" else pkg_name
            spec = importlib.util.spec_from_file_location(
                full, os.path.join(_AVIATION_DIR, f"{sub}.py")
            )
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full] = mod
            spec.loader.exec_module(mod)
        return sys.modules[pkg_name]


_aviation = _load_aviation_package()
DEFAULT_PROMPT_TOKEN_BUDGET = _aviation.DEFAULT_PROMPT_TOKEN_BUDGET
MAX_WHISPER_PROMPT_TOKENS = _aviation.MAX_WHISPER_PROMPT_TOKENS
apply_aviation_corrections = _aviation.apply_aviation_corrections
apply_aviation_corrections_with_report = (
    _aviation.apply_aviation_corrections_with_report
)
build_aviation_prompt = _aviation.build_aviation_prompt
estimate_prompt_tokens = _aviation.estimate_prompt_tokens
load_aviation_lexicon = _aviation.load_aviation_lexicon
LEXICON_PATH = os.path.join(_AVIATION_DIR, "lexicon.json")

EXPECTED_REGIONS = {
    "bay-area",
    "pnw",
    "socal",
    "phx-las",
    "ord",
    "dc-md",
    "ny-nj",
    "mia",
    "tx",
}


class TestAviationLexicon(unittest.TestCase):
    def setUp(self) -> None:
        self.lexicon = load_aviation_lexicon()

    def test_lexicon_file_valid_and_complete(self) -> None:
        self.assertTrue(os.path.isfile(LEXICON_PATH))
        with open(LEXICON_PATH, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        self.assertEqual(raw["version"], "1.0.0")
        self.assertEqual(len(self.lexicon["natoAlphabet"]), 26)
        self.assertIn("niner", self.lexicon["aviationNumbers"])
        self.assertIn("tree", self.lexicon["aviationNumbers"])
        self.assertIn("fife", self.lexicon["aviationNumbers"])
        self.assertIn("taxiing", self.lexicon["atcActionsAndClearances"])
        self.assertIn("D-ATIS", self.lexicon["atcActionsAndClearances"])
        self.assertIn("LAHSO", self.lexicon["opsAndEmergencyTerms"])
        self.assertIn("MAYDAY", self.lexicon["opsAndEmergencyTerms"])
        self.assertIn("PAN-PAN", self.lexicon["opsAndEmergencyTerms"])
        self.assertGreaterEqual(len(self.lexicon["airlineCallsigns"]), 40)
        self.assertEqual(set(self.lexicon["regions"].keys()), EXPECTED_REGIONS)

    def test_all_correction_rules_compile_and_have_unique_ids(self) -> None:
        seen_ids = set()
        for rule in self.lexicon["correctionRules"]:
            self.assertNotIn(rule["id"], seen_ids)
            seen_ids.add(rule["id"])
            flags = re.IGNORECASE if "i" in rule.get("flags", "") else 0
            re.compile(rule["pattern"], flags)


class TestAviationPrompts(unittest.TestCase):
    def test_global_prompt_fits_budget_and_contains_key_terms(self) -> None:
        prompt = build_aviation_prompt()
        tokens = estimate_prompt_tokens(prompt)
        self.assertGreater(tokens, 60)
        self.assertLessEqual(tokens, DEFAULT_PROMPT_TOKEN_BUDGET)
        self.assertLessEqual(tokens, MAX_WHISPER_PROMPT_TOKENS)
        for token in ("niner", "squawk", "ATIS", "ILS", "RNAV", "MAYDAY", "United"):
            self.assertIn(token, prompt)

    def test_every_region_prompt_fits_budget(self) -> None:
        for region_id, info in load_aviation_lexicon()["regions"].items():
            prompt = build_aviation_prompt(region_id=region_id)
            tokens = estimate_prompt_tokens(prompt)
            self.assertLessEqual(
                tokens,
                DEFAULT_PROMPT_TOKEN_BUDGET,
                msg=f"Region {region_id} exceeded budget: {tokens}",
            )
            self.assertIn(info["airports"][0], prompt)

    def test_active_callsigns_prioritized_and_invalid_region_raises(self) -> None:
        prompt = build_aviation_prompt(
            region_id="socal",
            active_callsigns=["UAL412", "N172SP"],
        )
        self.assertIn("Active: UAL412, N172SP.", prompt)
        self.assertLessEqual(estimate_prompt_tokens(prompt), DEFAULT_PROMPT_TOKEN_BUDGET)
        with self.assertRaises(KeyError):
            build_aviation_prompt(region_id="unknown-region")
        with self.assertRaises(ValueError):
            build_aviation_prompt(token_budget=0)

    def test_small_budget_never_exceeded(self) -> None:
        prompt = build_aviation_prompt(token_budget=25)
        self.assertLessEqual(estimate_prompt_tokens(prompt), 25)


class TestAviationCorrections(unittest.TestCase):
    def test_common_whisper_atc_errors_are_corrected(self) -> None:
        cases = [
            (
                "United 412, contact Nor Cal on one two zero point miner",
                "United 412, contact NorCal on one two zero point niner",
            ),
            (
                "United 412, contact NorCal Departure on 120.9r.",
                "United 412, contact NorCal Departure on 120.9.",
            ),
            (
                "Switch to Los Angeles Center 132.85r",
                "Switch to Los Angeles Center 132.85",
            ),
            (
                "Delta 88, altimeter two miner niner two",
                "Delta 88, altimeter two niner niner two",
            ),
            (
                "Southwest 1234, taxing to runway two eight right via Alpha",
                "Southwest 1234, taxiing to runway two eight right via Alpha",
            ),
            (
                "American 108, squak four five two one and eye dent",
                "American 108, squawk four five two one and ident",
            ),
            (
                "made a, made a, engine fire, declaring emergency",
                "MAYDAY, MAYDAY, engine fire, declaring emergency",
            ),
            (
                "pan pan, pan pan, low fuel remaining",
                "PAN-PAN, PAN-PAN, low fuel remaining",
            ),
            (
                "check at is information bravo and dee at is",
                "check ATIS information bravo and D-ATIS",
            ),
            (
                "cleared r nav approach, backup i l s, v o r, r v r 2400",
                "cleared RNAV approach, backup ILS, VOR, RVR 2400",
            ),
            (
                "t cass RA reported, wind sheer alert, micro burst warning",
                "TCAS RA reported, windshear alert, microburst warning",
            ),
            (
                "pie rep from heavy, sig met active, air met tango, no tam",
                "PIREP from heavy, SIGMET active, AIRMET tango, NOTAM",
            ),
            (
                "line up and weight runway 25 left, clear for takeoff",
                "line up and wait runway 25 left, cleared for takeoff",
            ),
            (
                "clear to land, caution week turbulence, wil co",
                "cleared to land, caution wake turbulence, wilco",
            ),
            (
                "so cal approach, speed bird 117, brick yard 42, read back correct",
                "SoCal approach, Speedbird 117, Brickyard 42, readback correct",
            ),
            (
                "la so in effect, de-icing pad open, alt meter 30.02",
                "LAHSO in effect, deicing pad open, altimeter 30.02",
            ),
            (
                "proceed direct bodega, then expect surfer, diamond, and pirate",
                "proceed direct BDEGA, then expect SERFR, diamond, and pirate",
            ),
            (
                "cleared direct river, via robert, direct eagle, via cameron",
                "cleared direct RIIVR, via ROBER, direct EAGUL, via CAMRN",
            ),
            (
                "expect angel arrival, join hawks, hold at sandbar, direct driller",
                "expect ANJLL arrival, join HAWKZ, hold at SNDBR, direct DRLLR",
            ),
        ]
        for raw, expected in cases:
            self.assertEqual(apply_aviation_corrections(raw), expected)

    def test_non_aviation_english_not_mangled(self) -> None:
        sentences = [
            "There is a minor delay in the terminal this evening.",
            "Robert walked down by the river with a diamond ring.",
            "It was a taxing day at the office.",
            "We made a quick stop before dinner.",
            "The eagle landed near the coastal bridge.",
            "Model 10.5r and amateur 145.9r are not airband frequencies.",
        ]
        for sentence in sentences:
            self.assertEqual(apply_aviation_corrections(sentence), sentence)

    def test_corrections_are_idempotent_and_report_rules(self) -> None:
        sample = "United 412, taxing to gate, squak 1200, contact so cal point miner"
        once, rules = apply_aviation_corrections_with_report(sample)
        twice = apply_aviation_corrections(once)
        self.assertEqual(once, twice)
        self.assertIn("taxiing-spelling", rules)
        self.assertIn("squawk-spelling", rules)
        self.assertIn("facility-socal", rules)
        self.assertIn("niner-after-digit-or-point", rules)


if __name__ == "__main__":
    unittest.main()
