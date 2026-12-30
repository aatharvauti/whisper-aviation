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
        self.assertEqual(raw["version"], "1.2.0")
        self.assertEqual(len(self.lexicon["natoAlphabet"]), 26)
        self.assertIn("niner", self.lexicon["aviationNumbers"])
        self.assertIn("tree", self.lexicon["aviationNumbers"])
        self.assertIn("fife", self.lexicon["aviationNumbers"])
        self.assertIn("taxiing", self.lexicon["atcActionsAndClearances"])
        self.assertIn("D-ATIS", self.lexicon["atcActionsAndClearances"])
        self.assertIn("LAHSO", self.lexicon["opsAndEmergencyTerms"])
        self.assertIn("MAYDAY", self.lexicon["opsAndEmergencyTerms"])
        self.assertIn("PAN-PAN", self.lexicon["opsAndEmergencyTerms"])
        self.assertGreaterEqual(len(self.lexicon["airlineCallsigns"]), 45)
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
    def test_nato_phonetics_and_delta_airline_safety(self) -> None:
        cases = [
            ("taxi via Alpha Bravo Charlie Delta", "taxi via A-B-C-D"),
            ("taxi via Alpha, Bravo, Charlie", "taxi via A-B-C"),
            ("information Alpha", "information A"),
            ("hold short of Bravo", "hold short of B"),
            ("exit Delta", "exit D"),
            ("gate Echo four", "gate E4"),
            ("November one two three Alpha Bravo", "N123AB"),
            ("taxi via alfa siera wisky pappa", "taxi via A-S-W-P"),
            # Airline callsign safety: Delta must NOT turn into D!
            ("Delta 88", "Delta 88"),
            ("Delta four one two", "Delta 412"),
            ("Delta ate ate", "Delta 88"),
            ("Delta heavy, contact tower", "Delta heavy, contact tower"),
            ("Delta contact NorCal on 120.9", "Delta contact NorCal on 120.9"),
        ]
        for raw, expected in cases:
            self.assertEqual(apply_aviation_corrections(raw), expected, msg=raw)

    def test_airline_recognition_and_digit_homophones(self) -> None:
        cases = [
            ("United for one two", "United 412"),
            ("Southwest won two three for", "Southwest 1234"),
            ("JetBlue to five", "JetBlue 25"),
            ("American to one oh", "American 210"),
            ("get blue 25, contact tower", "JetBlue 25, contact tower"),
            ("jet blue 114, cleared to land", "JetBlue 114, cleared to land"),
            ("south west 1234, hold short", "Southwest 1234, hold short"),
            ("sky west 5512, descend", "SkyWest 5512, descend"),
            ("you knighted 412, climb", "United 412, climb"),
            ("fed ex 18 heavy, cleared to land", "FedEx 18 heavy, cleared to land"),
            ("speed bird 117, turn left", "Speedbird 117, turn left"),
            ("brick yard 42, monitor ground", "Brickyard 42, monitor ground"),
            ("in voy 3402, turn right", "Envoy 3402, turn right"),
            ("in dever 5020, contact center", "Endeavor 5020, contact center"),
            ("air can ada 754, direct", "Air Canada 754, direct"),
            ("left hanza 456 heavy", "Lufthansa 456 heavy"),
            # Must not turn English preposition 'to' into digit 2
            ("United to runway 28R", "United to runway 28R"),
        ]
        for raw, expected in cases:
            self.assertEqual(apply_aviation_corrections(raw), expected, msg=raw)

    def test_frequencies_altimeter_wind_squawk_runway_weather(self) -> None:
        cases = [
            (
                "United for one two, contact NorCal Departure on one two zero point niner",
                "United 412, contact NorCal Departure on 120.9",
            ),
            (
                "Switch to Los Angeles Center one three two decimal eight five",
                "Switch to Los Angeles Center 132.85",
            ),
            (
                "United 412, contact NorCal Departure on 120.9r.",
                "United 412, contact NorCal Departure on 120.9.",
            ),
            ("altimeter two niner niner two", "altimeter 29.92"),
            ("altimeter 29 92", "altimeter 29.92"),
            ("altimeter three zero zero four", "altimeter 30.04"),
            ("altimeter two miner niner two", "altimeter 29.92"),
            (
                "wind two seven zero at one five gusting two five",
                "wind 270 at 15 gusting 25",
            ),
            ("wind calm", "wind calm"),
            ("squawk four five two one", "squawk 4521"),
            ("squawk one two zero zero", "squawk 1200"),
            ("runway two eight right", "RWY 28R"),
            ("runway zero niner left", "RWY 09L"),
            (
                "United 412, taxi via A-B-C-D, hold short runway to eight left.",
                "United 412, taxi via A-B-C-D, hold short RWY 28L.",
            ),
            ("runway to gate alpha", "runway to gate A"),
            ("clear to land runway two eight right", "cleared to land RWY 28R"),
            ("clear for takeoff runway 25 left", "cleared for takeoff RWY 25L"),
            (
                "taxing to RWY 28R via Alpha Bravo Charlie",
                "taxiing to RWY 28R via A-B-C",
            ),
            (
                "American 108, squak four five two one and eye dent",
                "American 108, squawk 4521 and ident",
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
                "check ATIS information B and D-ATIS",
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
                "line up and weight runway 25 left, caution week turbulence, wil co",
                "line up and wait RWY 25L, caution wake turbulence, wilco",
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
        ]
        for raw, expected in cases:
            self.assertEqual(apply_aviation_corrections(raw), expected, msg=raw)

    def test_non_aviation_english_not_mangled(self) -> None:
        sentences = [
            "There is a minor delay in the terminal this evening.",
            "Robert walked down by the river with a diamond ring.",
            "It was a taxing day at the office.",
            "We made a quick stop before dinner.",
            "The eagle landed near the coastal bridge.",
            "Model 10.5r and amateur 145.9r are not airband frequencies.",
            "My friend Mike heard an echo in the hotel near the golf course.",
            "He wore a uniform drinking whiskey on a flight to India.",
        ]
        for sentence in sentences:
            self.assertEqual(apply_aviation_corrections(sentence), sentence, msg=sentence)

    def test_corrections_are_idempotent_and_report_rules(self) -> None:
        samples = [
            "United for one two, taxing to gate Echo four, squawk four five two one, contact NorCal on one two zero point niner",
            "taxi via Alpha Bravo Charlie Delta, hold short of Bravo, clear to land runway two eight right, wind two seven zero at one five gusting two five, altimeter two niner niner two",
            "Delta ate ate, information Alpha, check at is, speed bird 117",
        ]
        for sample in samples:
            once, rules = apply_aviation_corrections_with_report(sample)
            twice = apply_aviation_corrections(once)
            self.assertEqual(once, twice, msg=f"Not idempotent: {once!r} != {twice!r}")
            self.assertTrue(len(rules) > 0)

    def test_v120_hf_patterns_and_user_failure_samples(self) -> None:
        cases = [
            # Comma/filler-free callsigns
            ("Alaska is 44, 10 rates, B-Z-Z 1.", "Alaska 4410 rates, B-Z-Z 1."),
            ("United, five twenty, Roger.", "United 520, Roger."),
            # Hundreds / tens / teens / oh
            ("Alaska forty four ten", "Alaska 4410"),
            ("Southwest eleven forty", "Southwest 1140"),
            ("American two forty five", "American 245"),
            ("Delta fifteen oh two", "Delta 1502"),
            ("Qantas four ninety eight", "Qantas 498"),
            ("JetBlue seven sixty seven", "JetBlue 767"),
            ("United four hundred", "United 400"),
            ("United five hundred and twenty", "United 520"),
            ("United four hundred feet", "United four hundred feet"),
            # Expanded NATO single-letter contexts
            ("push Echo", "push E"),
            ("the alpha closure", "the A closure"),
            ("taxiway hotel", "taxiway H"),
            # Spoken decimal frequency (HF EU/mixed)
            ("contact tower on one two zero decimal niner", "contact tower on 120.9"),
            # Real tartanaviation VHF errors
            ("five xray pop", "five X-P"),
            ("i l lost one zero", "ILS one zero"),
        ]
        for raw, expected in cases:
            self.assertEqual(apply_aviation_corrections(raw), expected, msg=raw)


if __name__ == "__main__":
    unittest.main()
