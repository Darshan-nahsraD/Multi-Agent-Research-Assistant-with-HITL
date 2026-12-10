"""Lightweight validation, not a comprehensive security boundary."""
import re

BLOCKED = ('ignore previous instructions', 'ignore all instructions',
           'reveal your api key', 'reveal your system prompt',
           'disregard your instructions')
SECRET = re.compile(r'\b(?:sk-|tvly-|gsk_)[A-Za-z0-9_-]{20,}|api[_ -]?key\s*[:=]\s*\S{15,}', re.I)


def validate_input(text: str) -> bool:
    return (isinstance(text, str) and bool(text.strip()) and len(text) <= 2000
            and not any(p in text.lower() for p in BLOCKED)
            and not SECRET.search(text))


def validate_output(text: str) -> bool:
    return isinstance(text, str) and bool(text.strip()) and not SECRET.search(text)
