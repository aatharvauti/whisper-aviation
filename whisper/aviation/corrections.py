import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .prompts import load_aviation_lexicon

_JS_GROUP_RE = re.compile(r"\$(\d+)")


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
        rules if rules is not None else load_aviation_lexicon().get("correctionRules", [])
    )
    compiled: List[Tuple[Dict[str, Any], re.Pattern, str]] = []
    for rule in source_rules:
        pattern = re.compile(
            rule["pattern"], _to_python_flags(rule.get("flags", "gi"))
        )
        replacement = _to_python_replacement(rule["replacement"])
        compiled.append((rule, pattern, replacement))
    return compiled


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
    return current, applied


def apply_aviation_corrections(
    text: str,
    rules: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """Apply deterministic ATC post-transcription correction rules to Whisper text."""
    corrected, _ = apply_aviation_corrections_with_report(text, rules=rules)
    return corrected
