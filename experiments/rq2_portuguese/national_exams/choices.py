"""Reading of the option letter in a response, for the three exam studies.

``campaign_choice``  six 9B-class models on National Exams PT and the device comparison
``domain_choice``    the domain fine-tunes, which often write "a opção correta é $\\boxed{B}$"
``phone_choice``     the on-device runs, which also accept an explicit label ("Resposta final: B")

The reference answer is never used to read a response, and nothing is guessed from the text of an
option or from a bare number.
"""
from __future__ import annotations

import re
import unicodedata

FIRST_LINE = (r'^\(([A-F])\)', r'^([A-F])[.)](?:\s|$)', r'^([A-F])\s+\(([A-F])\)')
PATTERNS = (
    r'(?:resposta|alternativa|opcao)\s+(?:correta|correcta|final)(?:\s+e)?\s*[:=]?\s+(?:a\s+)?opcao\s*\(?([a-f])\)?\b',
    r'(?:resposta|alternativa|opcao)\s+(?:correta|correcta|final)(?:\s+e)?\s*[:=]?\s*\(?([a-f])\)?\b(?!\s+opcao\b)',
    r'resposta\s*[:=]\s*\(?([a-f])\)?\b',
    r'afirmacao\s+falsa\s+e\s+a\s+\(\s*([a-f])\s*\)',
    r'\be\s+a\s+opcao\s*\(?([a-f])\)?\b',
    r'answer\s+(?:is|:)\s*(?:option\s*)?\(?([a-f])\)?\b',
    r'\bis\s+the\s+correct\s+option\s*\(?([a-f])\)?\b',
)
# "a resposta correta é a (B)": the article "a" is not option A.
CLAUSE = re.compile(
    r'(?:resposta|alternativa|opcao)\s+(?:correta|correcta|final)'
    r'(?:\s+e)?\s*[:=]?\s*a\s+(?:opcao\s*)?\(\s*([a-d])\s*\)', re.I)
# "a opção correta é $\boxed{B}$": the verb "é" is not option E.
VERB = re.compile(r'((?:resposta|alternativa|op[cç][aã]o)\s+(?:correta|correcta|final))\s+[ée](?:\s*:)?'
                  r'(?=[\s$*\\(]|$)', re.IGNORECASE)
LABEL = re.compile(
    r'^\s*(?:[-*>\u2022]\s*)?(?:a\s+)?'
    r'(?:resposta(?:\s+(?:final|correta|correcta))?|'
    r'letra(?:\s+(?:correta|da\s+(?:resposta|opcao|alternativa)|'
    r'correspondente\s+a\s+(?:opcao|alternativa)))?)'
    r'\s*(?:e|:|=)\s*[:=]?\s*(?:a\s+)?(?:(?:opcao|alternativa|letra)\s*[:=]?\s*)?'
    r'(?!a\s+[a-z]{2})\(?([a-f])\)?(?=$|[\s.,;:)])', re.I | re.M)


def _plain(text: str) -> str:
    """Lower case without accents or Markdown marks."""
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('ascii').lower()
    return re.sub(r'[*_`#>]+', ' ', text)


def _first_line(text: str) -> str:
    return re.sub(r'^[\s*#>\-\u2022]+', '', text.strip().splitlines()[0].strip()).replace('*', '').strip()


def _base_choice(output: str) -> str | None:
    text = output.strip()
    if not text:
        return None
    first = _first_line(text)
    for pattern in FIRST_LINE:
        match = re.match(pattern, first, re.IGNORECASE)
        if match:
            return (match.group(1) or match.group(2)).upper()
    if first.upper() in {'A', 'B', 'C', 'D', 'E', 'F'}:
        return first.upper()
    lines = text.splitlines()
    normalized = _plain('\n'.join(lines))
    for pattern in PATTERNS:
        matches = list(re.finditer(pattern, normalized, re.IGNORECASE))
        if matches:
            return matches[-1].group(1).upper()
    boxed = list(re.finditer(r'\\boxed\{\s*\(?([a-f])\)?\s*\}', text, re.IGNORECASE))
    if boxed:
        return boxed[-1].group(1).upper()
    nonempty = [line.strip() for line in lines if line.strip()]
    if nonempty:
        last = re.sub(r'^[\s*_`#>\-\u2022]+|[\s*_`]+$', '', nonempty[-1]).strip()
        tail = re.fullmatch(r'\(?([A-F])\)?[.)]?', last, re.IGNORECASE)
        if tail:
            return tail.group(1).upper()
    return None


def _read(output: str, labels: bool) -> str | None:
    original = _base_choice(output)
    if not output.strip():
        return original
    first = _first_line(output)
    if first.upper() in {'A', 'B', 'C', 'D', 'E', 'F'} or any(re.match(p, first, re.I) for p in FIRST_LINE):
        return original
    normalized = _plain(output)
    found = list(CLAUSE.finditer(normalized))
    if found:
        return found[-1].group(1).upper()
    if original is not None or not labels:
        return original
    labelled = {match.group(1).upper() for match in LABEL.finditer(normalized)}
    return labelled.pop() if len(labelled) == 1 else None


def campaign_choice(output: str) -> str | None:
    """Letter at the start of the response, else the last explicit answer clause, \\boxed or final line."""
    return _read(output, labels=False)


def phone_choice(output: str) -> str | None:
    """campaign_choice, plus a labelled answer line when no letter was found and every label agrees."""
    return _read(output, labels=True)


def domain_choice(output: str) -> str | None:
    """campaign_choice with the verb "é" after "opção correta" read as a colon."""
    return campaign_choice(VERB.sub(r'\1: ', unicodedata.normalize('NFC', output)))


# ---- text to read when a response opens a reasoning trace; an unclosed trace holds no answer
def final_segment(text: str) -> str:
    """Domain fine-tunes: the text after the last closing tag."""
    if '<think>' not in text:
        return text
    return text.rsplit('</think>', 1)[1] if '</think>' in text else ''


def visible_answer(text: str) -> str:
    """Phones and device comparison: the text after a leading trace, as Ollama's parser gives it."""
    match = re.match(r'^\s*<think>(.*?)</think>', text, re.S)
    if match:
        return text[match.end():]
    return '' if text.lstrip().startswith('<think>') else text
