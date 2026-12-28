"""Shared, exact parsers for automatically scored answer types."""
from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, InvalidOperation
from fractions import Fraction


_NUMBER = r"[+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?"
_FRACTION = r"[+-]?\d+\s*/\s*[+-]?\d+"
_NUMERIC = re.compile(rf"^(?P<number>{_FRACTION}|{_NUMBER})(?P<percent>\s*%)?$", re.ASCII)
_MAX_DECIMAL_EXPONENT = 128


def canonical_short_text(value: str) -> str | None:
    """Normalize a short answer without guessing synonyms or dropping accents."""
    text = unicodedata.normalize("NFKC", str(value)).strip()
    if not text or len(text) > 160 or "\n" in text or "\r" in text:
        return None
    text = re.sub(r"\s+", " ", text).strip().rstrip(". ").casefold()
    return text if text and any(char.isalnum() for char in text) else None


def parse_exact_numeric(value: str) -> tuple[Fraction, bool] | None:
    """Parse a bare exact number, simple fraction, or percentage.

    Decimal commas and dots denote the decimal separator. A percent sign is
    retained as a unit so that 38.4% does not compare equal to 38.4.
    Thousands separators, units and explanatory prose are rejected.
    """
    text = str(value).strip().replace("−", "-").replace("＋", "+")
    if len(text) > 128:
        return None
    match = _NUMERIC.fullmatch(text)
    if not match:
        return None
    number = match.group("number")
    try:
        if "/" in number:
            numerator, denominator = re.sub(r"\s+", "", number).split("/", 1)
            denominator_value = int(denominator)
            if denominator_value == 0:
                return None
            numeric_value = Fraction(int(numerator), denominator_value)
        else:
            decimal_value = Decimal(number.replace(",", "."))
            if not decimal_value.is_finite():
                return None
            exponent = decimal_value.as_tuple().exponent
            if not isinstance(exponent, int) or abs(exponent) > _MAX_DECIMAL_EXPONENT:
                return None
            numeric_value = Fraction(decimal_value)
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None
    return numeric_value, bool(match.group("percent"))


def format_parsed_numeric(parsed: tuple[Fraction, bool] | None) -> str | None:
    """Format an already-parsed exact numeric tuple into a canonical string."""
    if parsed is None:
        return None
    number, is_percent = parsed
    rendered = str(number.numerator) if number.denominator == 1 else f"{number.numerator}/{number.denominator}"
    return rendered + ("%" if is_percent else "")


def canonical_numeric(value: str) -> str | None:
    """Return a stable exact representation suitable for audit/display."""
    return format_parsed_numeric(parse_exact_numeric(value))


_LATEX_FRAC = re.compile(r"\\(?:d|t)?frac\{\s*([+-]?\d+)\s*\}\{\s*([+-]?\d+)\s*\}")
_BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})+)\}")
_NUMERIC_LABEL = re.compile(
    r"(?:resposta(?:\s+final)?|valor(?:\s+final)?|resultado(?:\s+final)?"
    r"|probabilidade(?:\s+final)?|percentagem(?:\s+final)?|final\s+answer|answer)"
    r"\s*(?:(?:e|é|is)\s*)?[:=]?\s*([^\n]+)",
    re.IGNORECASE,
)
_SHORT_LABEL = re.compile(
    r"(?:resposta(?:\s+final)?|final\s+answer|answer)\s*[:=]\s*([^\n]+)",
    re.IGNORECASE,
)


def _clean_numeric_candidate(raw: str) -> tuple[Fraction, bool] | None:
    text = raw.strip()
    if not text:
        return None
    text = _LATEX_FRAC.sub(r"\1/\2", text)
    text = text.replace(r"\%", "%").replace(r"\,", "").replace(r"\ ", " ")
    text = re.sub(r"^(?:\*\*|\$|\\\[|\\\(|\s)+", "", text)
    text = re.sub(r"(?:\*\*|\$|\\\]|\\\)|\.|;|,|\s)+$", "", text)
    text = text.strip()
    if not text:
        return None
    return parse_exact_numeric(text)


def extract_numeric_answer(output: str) -> tuple[Fraction, bool] | None:
    """Extract an explicitly stated exact numeric final answer.

    First accepts bare exact numbers via ``parse_exact_numeric``. When a model
    writes intermediate reasoning before concluding, accepts only an explicit
    ``\\boxed{...}``, a labelled final-answer clause (e.g. ``Resposta: 1/10``),
    or a clean standalone numeric final line. Random numbers in prose are never
    guessed.
    """
    direct = parse_exact_numeric(output)
    if direct is not None:
        return direct
    text = str(output).strip()
    if not text:
        return None
    boxed = list(_BOXED.finditer(text))
    for match in reversed(boxed):
        parsed = _clean_numeric_candidate(match.group(1))
        if parsed is not None:
            return parsed
    labelled = list(_NUMERIC_LABEL.finditer(text))
    for match in reversed(labelled):
        tail = match.group(1).strip()
        # Try the full tail first (e.g. "1/10." or "**38,4%**"), then the first
        # numeric/LaTeX-fraction token right after the label.
        parsed = _clean_numeric_candidate(tail)
        if parsed is not None:
            return parsed
        token_match = re.match(
            rf"(?:\*\*|\$|\\\[|\\\(|\s)*((?:\\(?:d|t)?frac\{{\s*[+-]?\d+\s*\}}\{{\s*[+-]?\d+\s*\}}|{_FRACTION}|{_NUMBER})(?:\s*\\?%)?)",
            tail,
        )
        if token_match:
            parsed = _clean_numeric_candidate(token_match.group(1))
            if parsed is not None:
                return parsed
    nonempty = [line.strip() for line in text.splitlines() if line.strip()]
    if nonempty:
        parsed = _clean_numeric_candidate(nonempty[-1])
        if parsed is not None:
            return parsed
    return None


def extract_short_text_answer(output: str) -> str | None:
    """Extract a canonical short-text answer (bare or explicitly labelled)."""
    direct = canonical_short_text(output)
    if direct is not None:
        return direct
    labelled = list(_SHORT_LABEL.finditer(str(output)))
    for match in reversed(labelled):
        candidate = re.sub(r"[*_`«»\"']+", "", match.group(1)).strip()
        parsed = canonical_short_text(candidate)
        if parsed is not None:
            return parsed
    return None


def numeric_format_compliant(output: str, response_format: str | None = None) -> bool:
    """Check a bare numeric output and any explicitly requested answer form."""
    text = output.strip().replace("−", "-").replace("＋", "+")
    parsed = parse_exact_numeric(text)
    if parsed is None:
        return False
    number, is_percent = parsed
    if response_format == "fraction":
        compact = re.sub(r"\s+", "", text)
        if is_percent or not re.fullmatch(r"[+-]?\d+/[+-]?\d+", compact):
            return False
        return compact == f"{number.numerator}/{number.denominator}"
    if response_format == "integer":
        return not is_percent and bool(re.fullmatch(r"[+-]?\d+", text))
    if response_format == "percentage":
        return is_percent and bool(re.fullmatch(rf"{_NUMBER}\s*%", text))
    if response_format == "percentage_integer":
        return is_percent and bool(re.fullmatch(r"[+-]?\d+\s*%", text))
    if response_format not in (None, "numeric"):
        return False
    return True
