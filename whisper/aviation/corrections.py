import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .prompts import load_aviation_lexicon

_JS_GROUP_RE = re.compile(r"\$(\d+)")

# Spoken digit words including ICAO variants and common Whisper homophones.
DIGIT_WORDS: Dict[str, str] = {
    "0": "0",
    "zero": "0",
    "oh": "0",
    "o": "0",
    "1": "1",
    "one": "1",
    "wun": "1",
    "won": "1",
    "2": "2",
    "two": "2",
    "too": "2",
    "to": "2",
    "3": "3",
    "three": "3",
    "tree": "3",
    "4": "4",
    "four": "4",
    "fower": "4",
    "for": "4",
    "5": "5",
    "five": "5",
    "fife": "5",
    "6": "6",
    "six": "6",
    "7": "7",
    "seven": "7",
    "8": "8",
    "eight": "8",
    "ait": "8",
    "ate": "8",
    "9": "9",
    "nine": "9",
    "niner": "9",
}

_STRICT_DIGIT_WORDS = {k: v for k, v in DIGIT_WORDS.items() if k != "to"}

_TEENS: Dict[str, int] = {
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_TENS: Dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

NATO_TO_LETTER: Dict[str, str] = {
    "alpha": "A",
    "alfa": "A",
    "bravo": "B",
    "charlie": "C",
    "delta": "D",
    "echo": "E",
    "foxtrot": "F",
    "golf": "G",
    "hotel": "H",
    "india": "I",
    "juliett": "J",
    "juliet": "J",
    "kilo": "K",
    "lima": "L",
    "mike": "M",
    "november": "N",
    "oscar": "O",
    "papa": "P",
    "quebec": "Q",
    "romeo": "R",
    "sierra": "S",
    "tango": "T",
    "uniform": "U",
    "victor": "V",
    "whiskey": "W",
    "x-ray": "X",
    "xray": "X",
    "yankee": "Y",
    "zulu": "Z",
}

_DIGIT_TOKEN_RE = "|".join(sorted(DIGIT_WORDS.keys(), key=len, reverse=True))
_STRICT_DIGIT_TOKEN_RE = "|".join(
    sorted(_STRICT_DIGIT_WORDS.keys(), key=len, reverse=True)
)
_OCTAL_WORD_RE = (
    r"(?:[0-7]|zero|oh|o|one|wun|won|two|too|tree|three|four|fower|for|fife|five|six|seven)"
)
_NATO_TOKEN_RE = "|".join(
    sorted((re.escape(k) for k in NATO_TO_LETTER.keys()), key=len, reverse=True)
)

_SPOKEN_FREQ_RE = re.compile(
    rf"\b({_STRICT_DIGIT_TOKEN_RE})\s+({_STRICT_DIGIT_TOKEN_RE})\s+({_STRICT_DIGIT_TOKEN_RE})\s+"
    rf"(?:point|decimal)\s+({_STRICT_DIGIT_TOKEN_RE})(?:\s+({_STRICT_DIGIT_TOKEN_RE}))?(?:\s+({_STRICT_DIGIT_TOKEN_RE}))?\b",
    re.IGNORECASE,
)

_ALTIMETER_SPOKEN_RE = re.compile(
    rf"\b(altimeter)\s+({_STRICT_DIGIT_TOKEN_RE})\s+({_STRICT_DIGIT_TOKEN_RE})\s+({_STRICT_DIGIT_TOKEN_RE})\s+({_STRICT_DIGIT_TOKEN_RE})\b",
    re.IGNORECASE,
)
_ALTIMETER_SPACED_RE = re.compile(
    r"\b(altimeter)\s+(\d{2})\s*(\d{2})\b",
    re.IGNORECASE,
)

_SPEED_TOKEN_RE = (
    r"(?:\d{1,2}"
    r"|(?:twenty|thirty|forty|fifty|sixty)(?:\s+(?:one|won|two|too|tree|three|four|for|fife|five|six|seven|eight|ate|nine|niner))?"
    r"|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen"
    rf"|(?:{_STRICT_DIGIT_TOKEN_RE})(?:\s+(?:{_STRICT_DIGIT_TOKEN_RE}))?)"
)
_WIND_RE = re.compile(
    rf"\b(wind|winds)\s+({_STRICT_DIGIT_TOKEN_RE}|\d{{3}})(?:\s+({_STRICT_DIGIT_TOKEN_RE})\s+({_STRICT_DIGIT_TOKEN_RE}))?\s+"
    rf"(at)\s+({_SPEED_TOKEN_RE})(?:\s+(gusting|gusts)\s+({_SPEED_TOKEN_RE}))?\b",
    re.IGNORECASE,
)

_SQUAWK_SPOKEN_RE = re.compile(
    rf"\b(squawk)\s+({_OCTAL_WORD_RE})\s+({_OCTAL_WORD_RE})\s+({_OCTAL_WORD_RE})\s+({_OCTAL_WORD_RE})\b",
    re.IGNORECASE,
)

_RUNWAY_SPOKEN_RE = re.compile(
    rf"\b(?:runway|rwy)\s+(?:(\d{{1,2}})|({_DIGIT_TOKEN_RE})(?:\s+({_DIGIT_TOKEN_RE}))?)"
    r"(?:\s+(left|right|center|centre|[LRC]))?\b",
    re.IGNORECASE,
)

_AIRLINE_PREFIXES = (
    "Air Force One",
    "Frontier Flight",
    "Spirit Wings",
    "Sun Country",
    "Blue Streak",
    "Air Shuttle",
    "Air Canada",
    "Air France",
    "All Nippon",
    "Japan Air",
    "Coast Guard",
    "Southwest",
    "Aeromexico",
    "Lufthansa",
    "Allegiant",
    "American",
    "Hawaiian",
    "Brickyard",
    "Endeavor",
    "Speedbird",
    "Singapore",
    "Shamrock",
    "Emirates",
    "Frontier",
    "JetBlue",
    "SkyWest",
    "WestJet",
    "Volaris",
    "United",
    "Alaska",
    "Spirit",
    "Qatari",
    "Cathay",
    "Qantas",
    "Virgin",
    "Delta",
    "Avelo",
    "Envoy",
    "FedEx",
    "Giant",
    "Polar",
    "Connie",
    "Moxy",
    "UPS",
    "KLM",
)
_AIRLINE_RE = "|".join(re.escape(name) for name in _AIRLINE_PREFIXES)
_NON_DIGIT_TO_FOLLOW_RE = (
    r"(?:runway|rwy|gate|ramp|apron|approach|departure|tower|ground|center|"
    r"hold|taxi|taxiing|maintain|descend|climb|fly|cross|turn|the|alpha|bravo|"
    r"charlie|delta|echo|foxtrot|golf|hotel|india|juliett?|kilo|lima|mike|"
    r"november|oscar|papa|quebec|romeo|sierra|tango|uniform|victor|whiskey|zulu)"
)
_PAIR_WORD_RE = (
    r"(?:ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:\s+(?:one|won|two|too|tree|three|four|for|fife|five|six|seven|eight|ate|nine|niner))?)"
)
_CALLSIGN_DIGITS_RE = re.compile(
    rf"\b({_AIRLINE_RE})\s+(?:(?:is|was|at|uh|um)\s+)?((?:(?:{_STRICT_DIGIT_TOKEN_RE})\s+hundred(?:\s+(?:and\s+)?(?:{_PAIR_WORD_RE}|{_STRICT_DIGIT_TOKEN_RE}))?(?!\s*(?:thousand|feet|ft|knots?|kts?|nm|miles?|deg|degrees?))|"
    rf"(?:{_DIGIT_TOKEN_RE}|{_PAIR_WORD_RE})(?:\s+(?:{_DIGIT_TOKEN_RE}|{_PAIR_WORD_RE})){{0,3}}))\b",
    re.IGNORECASE,
)

# Tail number: November + 1..5 digit/homophone words + 0..2 NATO words.
_TAIL_RE = re.compile(
    rf"\bnovember\s+((?:{_STRICT_DIGIT_TOKEN_RE})(?:\s+(?:{_STRICT_DIGIT_TOKEN_RE})){{0,4}})"
    rf"((?:\s+(?:{_NATO_TOKEN_RE})){{1,2}})\b",
    re.IGNORECASE,
)

# Sequential NATO phonetic run (2+ words in a row, space or comma separated).
_NATO_RUN_RE = re.compile(
    rf"\b({_NATO_TOKEN_RE})(?:\s*,?\s+({_NATO_TOKEN_RE}))+\b",
    re.IGNORECASE,
)
_NATO_SINGLE_WORD_RE = re.compile(rf"\b({_NATO_TOKEN_RE})\b", re.IGNORECASE)

# Single NATO letter allowed only when anchored by explicit aviation context.
_NATO_SINGLE_CONTEXT_RE = re.compile(
    r"\b(information|info|atis|hold\s+short(?:\s+of)?|hold\s+on|taxi(?:\s+via)?|taxiing(?:\s+via)?|"
    r"via|exit(?:\s+at)?|vacate(?:\s+(?:at|via))?|cross\s+taxiway|at\s+taxiway|taxiway|"
    r"turn\s+(?:left|right)\s+(?:on|via)|push(?:ing|back)?|spot|alley|ramp|apron|closure|closed|"
    r"terminal|concourse|pad)\s+"
    rf"({_NATO_TOKEN_RE})\b",
    re.IGNORECASE,
)
_NATO_SINGLE_TRAILING_CONTEXT_RE = re.compile(
    rf"\b({_NATO_TOKEN_RE})\s+(closure|closed|ramp|apron|intersection|alley|spot|lane|taxiway|hold)\b",
    re.IGNORECASE,
)
_NATO_GATE_RE = re.compile(
    rf"\b(gate|stand)\s+({_NATO_TOKEN_RE})(?:\s+(\d{{1,3}}|{_STRICT_DIGIT_TOKEN_RE}))?\b",
    re.IGNORECASE,
)

_NON_RUNWAY_SUFFIX_WORDS = {"and", "at", "via", "for", "cleared", "hold", "is", "to"}


def _to_python_flags(js_flags: str) -> int:
    flags = 0
    if "i" in js_flags:
        flags |= re.IGNORECASE
    if "m" in js_flags:
        flags |= re.MULTILINE
    return flags


def _to_python_replacement(js_replacement: str) -> str:
    """Convert JS-style ``$1`` backreferences into Python ``\\1`` syntax."""
    return _JS_GROUP_RE.sub(r"\\\1", js_replacement)


def _compile_rules(
    rules: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Tuple[Dict[str, Any], re.Pattern, str]]:
    source_rules = (
        rules
        if rules is not None
        else load_aviation_lexicon().get("correctionRules", [])
    )
    compiled: List[Tuple[Dict[str, Any], re.Pattern, str]] = []
    for rule in source_rules:
        pattern = re.compile(
            rule["pattern"], _to_python_flags(rule.get("flags", "gi"))
        )
        replacement = _to_python_replacement(rule["replacement"])
        compiled.append((rule, pattern, replacement))
    return compiled


def _parse_speed_phrase(phrase: str) -> Optional[str]:
    tokens = phrase.lower().split()
    if not tokens:
        return None
    if len(tokens) == 1:
        tok = tokens[0]
        if tok.isdigit():
            return tok
        if tok in _TEENS:
            return str(_TEENS[tok])
        if tok in _TENS:
            return str(_TENS[tok])
        if tok in _STRICT_DIGIT_WORDS:
            return _STRICT_DIGIT_WORDS[tok]
        return None
    if len(tokens) == 2:
        if tokens[0] in _TENS and tokens[1] in _STRICT_DIGIT_WORDS:
            return str(_TENS[tokens[0]] + int(_STRICT_DIGIT_WORDS[tokens[1]]))
        if tokens[0] in _STRICT_DIGIT_WORDS and tokens[1] in _STRICT_DIGIT_WORDS:
            return str(
                int(_STRICT_DIGIT_WORDS[tokens[0]] + _STRICT_DIGIT_WORDS[tokens[1]])
            )
    return None


def _parse_callsign_number_tokens(tokens: List[str]) -> Optional[str]:
    if (
        len(tokens) >= 2
        and tokens[1].lower() == "hundred"
        and tokens[0].lower() in _STRICT_DIGIT_WORDS
    ):
        base = int(_STRICT_DIGIT_WORDS[tokens[0].lower()]) * 100
        rest = [t for t in tokens[2:] if t.lower() != "and"]
        if not rest:
            return str(base)
        rem = _parse_callsign_number_tokens(rest)
        if rem is not None and len(rem) <= 2:
            return str(base + int(rem))
        return None

    out = ""
    i = 0
    while i < len(tokens):
        tok = tokens[i].lower()
        if tok in _TEENS:
            out += str(_TEENS[tok])
            i += 1
        elif tok in _TENS:
            val = _TENS[tok]
            if i + 1 < len(tokens) and tokens[i + 1].lower() in _STRICT_DIGIT_WORDS:
                val += int(_STRICT_DIGIT_WORDS[tokens[i + 1].lower()])
                i += 2
            else:
                i += 1
            out += str(val)
        elif tok in DIGIT_WORDS:
            out += DIGIT_WORDS[tok]
            i += 1
        else:
            return None
    return out if 1 <= len(out) <= 4 else None


def normalize_spoken_frequencies(text: str) -> str:
    """Convert spoken VHF airband frequencies (118.000-136.975) to decimal MHz."""

    def _replace(match: re.Match) -> str:
        int_digits = "".join(_STRICT_DIGIT_WORDS[match.group(i).lower()] for i in (1, 2, 3))
        frac_digits = "".join(
            _STRICT_DIGIT_WORDS[match.group(i).lower()]
            for i in (4, 5, 6)
            if match.group(i)
        )
        raw_val = float(f"{int_digits}.{frac_digits}")
        if not (118.0 <= raw_val <= 136.975):
            return match.group(0)
        return f"{int_digits}.{frac_digits}"

    return _SPOKEN_FREQ_RE.sub(_replace, text)


def normalize_altimeter(text: str) -> str:
    """Convert spoken/unpunctuated altimeter readouts to XX.XX inHg."""

    def _replace_spoken(match: re.Match) -> str:
        digits = "".join(_STRICT_DIGIT_WORDS[match.group(i).lower()] for i in (2, 3, 4, 5))
        val = float(f"{digits[:2]}.{digits[2:]}")
        if not (27.0 <= val <= 32.0):
            return match.group(0)
        return f"{match.group(1)} {digits[:2]}.{digits[2:]}"

    def _replace_spaced(match: re.Match) -> str:
        digits = f"{match.group(2)}{match.group(3)}"
        val = float(f"{digits[:2]}.{digits[2:]}")
        if not (27.0 <= val <= 32.0):
            return match.group(0)
        return f"{match.group(1)} {digits[:2]}.{digits[2:]}"

    out = _ALTIMETER_SPOKEN_RE.sub(_replace_spoken, text)
    return _ALTIMETER_SPACED_RE.sub(_replace_spaced, out)


def normalize_wind(text: str) -> str:
    """Convert spoken wind reports (e.g. 'wind two seven zero at one five gusting two five')."""

    def _replace(match: re.Match) -> str:
        label = match.group(1)
        g2 = match.group(2).lower()
        g3 = match.group(3)
        g4 = match.group(4)
        if g2.isdigit() and len(g2) == 3 and g3 is None:
            heading = g2
        elif g3 is not None and g4 is not None:
            heading = (
                _STRICT_DIGIT_WORDS[g2]
                + _STRICT_DIGIT_WORDS[g3.lower()]
                + _STRICT_DIGIT_WORDS[g4.lower()]
            )
        else:
            return match.group(0)
        hdg_num = int(heading)
        if hdg_num > 360:
            return match.group(0)
        speed = _parse_speed_phrase(match.group(6))
        if speed is None:
            return match.group(0)
        result = f"{label} {heading} {match.group(5)} {speed}"
        if match.group(7) and match.group(8):
            gust = _parse_speed_phrase(match.group(8))
            if gust is None:
                return match.group(0)
            result += f" {match.group(7)} {gust}"
        return result

    return _WIND_RE.sub(_replace, text)


def normalize_squawk(text: str) -> str:
    """Convert spoken 4-digit transponder squawk codes to compact octal digits."""

    def _replace(match: re.Match) -> str:
        digits = "".join(_STRICT_DIGIT_WORDS[match.group(i).lower()] for i in (2, 3, 4, 5))
        return f"{match.group(1)} {digits}"

    return _SQUAWK_SPOKEN_RE.sub(_replace, text)


def normalize_runway(text: str) -> str:
    """Convert spoken runway designators (e.g. 'runway two eight right' -> 'RWY 28R')."""

    def _replace(match: re.Match) -> str:
        if match.group(1):
            num_str = match.group(1)
        else:
            low1 = match.group(2).lower()
            # Avoid turning standalone "runway to ..." into "RWY 02 ..." unless paired with a second digit.
            if low1 == "to" and not match.group(3):
                return match.group(0)
            d1 = DIGIT_WORDS[low1]
            d2 = DIGIT_WORDS[match.group(3).lower()] if match.group(3) else ""
            num_str = d1 + d2
        num = int(num_str)
        if not (1 <= num <= 36):
            return match.group(0)
        padded = f"{num:02d}"
        side_raw = match.group(4)
        side = ""
        if side_raw:
            s = side_raw.lower()
            if s in _NON_RUNWAY_SUFFIX_WORDS:
                return f"RWY {padded} {side_raw}"
            side = "L" if s.startswith("l") else "R" if s.startswith("r") else "C"
        return f"RWY {padded}{side}"

    return _RUNWAY_SPOKEN_RE.sub(_replace, text)


def normalize_airline_callsign_digits(text: str) -> str:
    """Convert spoken digit/homophone flight numbers right after airline callsigns."""

    def _replace(match: re.Match) -> str:
        airline = match.group(1)
        raw_tail = match.group(2)
        after = text[match.end() :].lstrip()
        tokens = raw_tail.split()

        # Avoid turning English preposition "to" into "2" (e.g. "United to runway 28R").
        if (
            len(tokens) == 1
            and tokens[0].lower() == "to"
            and (not after or re.match(rf"^{_NON_DIGIT_TO_FOLLOW_RE}\b", after, re.I))
        ):
            return match.group(0)
        if (
            len(tokens) >= 2
            and tokens[-1].lower() == "to"
            and re.match(rf"^{_NON_DIGIT_TO_FOLLOW_RE}\b", after, re.I)
        ):
            prefix_num = _parse_callsign_number_tokens(tokens[:-1])
            if prefix_num is not None:
                return f"{airline} {prefix_num} {tokens[-1]}"

        # Avoid turning altitude/distance phrases (e.g. "United four hundred feet") into "United 4 hundred feet".
        if re.match(r"^(?:hundred|thousand|feet|ft|knots?|kts?|nm|miles?|deg|degrees?)\b", after, re.I):
            return match.group(0)

        digits = _parse_callsign_number_tokens(tokens)
        if digits is None:
            return match.group(0)
        return f"{airline} {digits}"

    return _CALLSIGN_DIGITS_RE.sub(_replace, text)


def normalize_nato_phonetics(text: str) -> str:
    """Convert NATO phonetic sequences, tail numbers, and anchored taxi/ATIS letters.

    Preserves 'Delta' when used as an airline callsign (e.g. 'Delta 88') and avoids
    converting standalone English words outside explicit aviation context.
    """

    def _replace_tail(match: re.Match) -> str:
        digits = "".join(
            _STRICT_DIGIT_WORDS[tok.lower()] for tok in match.group(1).split()
        )
        suffix = "".join(
            NATO_TO_LETTER[tok.lower()] for tok in match.group(2).split()
        )
        return f"N{digits}{suffix}"

    def _replace_run(match: re.Match) -> str:
        words = [m.group(1).lower() for m in _NATO_SINGLE_WORD_RE.finditer(match.group(0))]
        if len(words) < 2:
            return match.group(0)
        return "-".join(NATO_TO_LETTER[w] for w in words)

    def _replace_single(match: re.Match) -> str:
        prefix = match.group(1)
        word = match.group(2).lower()
        return f"{prefix} {NATO_TO_LETTER[word]}"

    def _replace_gate(match: re.Match) -> str:
        prefix = match.group(1)
        letter = NATO_TO_LETTER[match.group(2).lower()]
        num_raw = match.group(3)
        if not num_raw:
            return f"{prefix} {letter}"
        num = num_raw if num_raw.isdigit() else _STRICT_DIGIT_WORDS[num_raw.lower()]
        return f"{prefix} {letter}{num}"

    def _replace_trailing_single(match: re.Match) -> str:
        word = match.group(1).lower()
        suffix = match.group(2)
        return f"{NATO_TO_LETTER[word]} {suffix}"

    out = _TAIL_RE.sub(_replace_tail, text)
    out = _NATO_RUN_RE.sub(_replace_run, out)
    out = _NATO_SINGLE_CONTEXT_RE.sub(_replace_single, out)
    out = _NATO_SINGLE_TRAILING_CONTEXT_RE.sub(_replace_trailing_single, out)
    out = _NATO_GATE_RE.sub(_replace_gate, out)
    return out


_NORMALIZER_STAGES: List[Tuple[str, Any]] = [
    ("spoken-frequency", normalize_spoken_frequencies),
    ("altimeter-readout", normalize_altimeter),
    ("wind-readout", normalize_wind),
    ("squawk-readout", normalize_squawk),
    ("runway-readout", normalize_runway),
    ("callsign-digits", normalize_airline_callsign_digits),
    ("nato-phonetics", normalize_nato_phonetics),
]


def apply_aviation_corrections_with_report(
    text: str,
    rules: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[str, List[str]]:
    """Apply deterministic ATC post-transcription corrections and return rule IDs."""
    if not text:
        return text, []

    current = text
    applied: List[str] = []
    for rule, pattern, replacement in _compile_rules(rules):
        updated, count = pattern.subn(replacement, current)
        if count > 0 and updated != current:
            current = updated
            applied.append(rule["id"])

    if rules is None:
        for stage_id, stage_fn in _NORMALIZER_STAGES:
            updated = stage_fn(current)
            if updated != current:
                current = updated
                applied.append(stage_id)

    return current, applied


def apply_aviation_corrections(
    text: str,
    rules: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """Apply deterministic ATC post-transcription correction rules to Whisper text."""
    corrected, _ = apply_aviation_corrections_with_report(text, rules=rules)
    return corrected
