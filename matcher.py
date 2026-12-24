"""Local SDET skill matching. Set SDET_SEMANTIC_THRESHOLD (0..1) to tune recall."""

import csv
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

MAX_CHARS = 20_000
MAX_SENTENCES = 100
DEFAULT_THRESHOLD = 0.42  # Starter-example cutoff, not a calibrated probability.
MIN_SCORE_MARGIN = 0.04  # Abstain when the top two catalog descriptions score similarly.
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Separators allowed between modifiers sharing a test head, e.g. "API, web or batch tests".
_CONJUNCTION = r"\b(?:and/or|and|or)\b"
_JOIN = rf"\s*(?:,(?:\s*{_CONJUNCTION})?|[/&]|{_CONJUNCTION})\s*"
_SEPARATOR = re.compile(rf"[,/&]|{_CONJUNCTION}", re.I)
_TEST_CONTEXT = re.compile(r"\b(?:tests?|testing|QA|quality assurance)\b", re.I)
_CHECK_BEHAVIOR = re.compile(
    r"\b(?:check(?:s|ed|ing)?|verif(?:y|ies|ied|ying|ication)|validat(?:e|es|ed|ing|ion)"
    r"|assert(?:s|ed|ing|ions?)?|debug(?:s|ged|ging)?|measur(?:e|es|ed|ing)"
    r"|benchmark(?:s|ed|ing)?)\b", re.I)


class _Catalog(NamedTuple):
    rows: list
    names: dict
    contextual: dict  # Phrases like "automation assets" need a test cue within the clause.
    modifiers: dict   # Bare modifiers need a shared test head, not just a nearby test cue.
    terms: re.Pattern
    modifier: re.Pattern
    series: re.Pattern
    ambiguous: re.Pattern


def _choices(terms):
    return "(?:" + "|".join(re.escape(t).replace(r"\ ", r"[ \t]+")
                             for t in sorted(terms, key=len, reverse=True)) + ")"


@lru_cache(maxsize=1)
def _catalog():
    with Path(__file__).with_name("skills.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    def entries(row, field):
        return [s.strip() for s in row[field].split(";") if s.strip()]

    names, contextual, modifiers = {}, {}, {}
    for row in rows:
        skill = row['skill']
        for name in [skill, *entries(row, 'example_tools')]:
            names[name.casefold()] = name  # Tools retain their own labels.
        for field, mapping in [('aliases', names), ('test_context_aliases', contextual),
                               ('test_modifiers', modifiers)]:
            mapping.update((a.casefold(), skill) for a in entries(row, field))

    def bounded(choices):
        # ASCII case-insensitive terms with Unicode word boundaries, as for named tools.
        return r"(?<!\w)(?ai:" + _choices(choices) + r")(?!\w)"

    mod = bounded(modifiers)
    # Consume an entire sequence even without a head, avoiding retries at each comma.
    series = re.compile(rf"(?P<items>{mod}(?:{_JOIN}{mod})*)(?P<head>\s+test(?:s|ing)?\b)?", re.I)
    ambiguous = re.compile(r"(?<!\w)" + _choices(modifiers.keys() | contextual.keys()) + r"s?(?!\w)", re.I)
    terms = re.compile(bounded(names.keys() | contextual.keys() | modifiers.keys()))
    return _Catalog(rows, names, contextual, modifiers, terms, re.compile(mod), series, ambiguous)


@lru_cache(maxsize=1)
def _semantic_index():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Semantic matching needs sentence-transformers; use semantic=False for keywords only.") from exc
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    descriptions = [f"{r['skill']}. {r['description']}" for r in _catalog().rows]
    return model, _encode(model, descriptions)


def _encode(model, sentences):
    return model.encode(sentences, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)


def _wording(fragment):
    s = fragment.casefold().replace("’", "'")
    if re.search(r"\b(?:must not|mustn't|prohibited|forbidden)\b", s):
        return "Excluded"
    if re.search(r"\b(?:not|never)\s+(?:(?:strictly|necessarily|explicitly)\s+)?"
                 r"(?:required|needed|mandatory|essential|necessary|a requirement|a must|require|need|have to)\b"
                 r"|\bno\b.*\b(?:required|needed|necessary)\b|\bno (?:need|requirement)\b"
                 r"|n't\s+(?:require|required|need|needed|mandatory|necessary|have to)\b", s):
        return "Not required"
    if re.search(r"\b(?:not|never|no|without)\b|n't\b", s):
        return "Mentioned"  # Don't turn unrecognized negations into requirements.
    if re.search(r"\boptional\b", s):
        return "Optional"
    if re.search(r"\b(?:prefer(?:red|able|ably)?|nice[ -]to[ -]have|a plus|bonus|desirable)\b", s):
        return "Preferred"
    if re.search(r"\b(?:must|mandatory|require[ds]?|essential|need to)\b|\brequirements?\s*:", s):
        return "Required"
    return "Mentioned"


def _parts(clause):
    """Split a list without losing the source positions of its elements."""
    start = 0
    for sep in _SEPARATOR.finditer(clause):
        yield start, clause[start:sep.start()]
        start = sep.end()
    yield start, clause[start:]


def _clause_parts(clause, catalog):
    # Record only modifiers syntactically attached to 'test(s)/testing'. A later
    # mention of testing elsewhere in the sentence must not license a bare 'API'.
    test_spans = {}
    for series in catalog.series.finditer(clause):
        if series['head']:
            for item in catalog.modifier.finditer(clause, *series.span('items')):
                test_spans[item.start()] = series.end() if item.end() == series.end('items') else item.end()

    test_context = _TEST_CONTEXT.search(clause)
    for offset, part in _parts(clause):
        if not part.strip():
            continue
        matches, bare = [], False
        for m in catalog.terms.finditer(part):
            key = ' '.join(m[0].casefold().split())
            name = catalog.names.get(key)
            end = m.end()
            if key in catalog.modifiers and offset + m.start() in test_spans:
                name = catalog.modifiers[key]
                end = test_spans[offset + m.start()] - offset
            elif not name and test_context:
                name = catalog.contextual.get(key)
            if name:
                matches.append(name)
                if not (part[:m.start()] + part[end:]).strip(" \t-*•.!?"):
                    bare = True
        yield matches, bare, _wording(part)


def _exact(evidence, catalog):
    seen = set()
    for clause in re.split(r";|\b(?:but|while|whereas|however|although)\b", evidence, flags=re.I):
        parts = list(_clause_parts(clause, catalog))
        # Share a cue across a bare list ("Must know Jenkins and SQL"), not independent clauses.
        qualified = [(matches, wording) for matches, bare, wording in parts if not bare]
        shared = qualified[0][1] if len(qualified) == 1 and qualified[0][0] else 'Mentioned'
        for matches, bare, wording in parts:
            if bare:
                wording = shared
            for name in matches:
                if (name, wording) not in seen:
                    seen.add((name, wording))
                    yield [name, wording, "Exact keyword", evidence]


def find_skills(text: str, *, semantic: bool = True) -> list[list[str]]:
    """Return [name, wording, method, verbatim evidence] rows in source order.

    Raises ValueError rather than silently truncating oversized postings. Keyword
    mode never imports a model library. Semantic mode may download weights on
    first use and considers only sentences/bullets without exact matches.
    """
    if len(text) > MAX_CHARS:
        raise ValueError(f"Posting exceeds {MAX_CHARS:,} characters.")
    sentences = [s.strip() for line in text.splitlines()
                 for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
    if not sentences:
        return []
    if len(sentences) > MAX_SENTENCES:
        raise ValueError(f"Posting exceeds {MAX_SENTENCES} sentences or bullet lines.")
    catalog = _catalog()
    groups = [list(_exact(s, catalog)) for s in sentences]
    # MiniLM can rank "API testing" highly for plain "API development" on topic
    # overlap alone. Require evidence of checking when overloaded terms are present.
    pending = [i for i, s in enumerate(sentences) if not groups[i] and
               (not catalog.ambiguous.search(s) or _TEST_CONTEXT.search(s) or _CHECK_BEHAVIOR.search(s))]
    if semantic and pending:
        cutoff = float(os.environ.get("SDET_SEMANTIC_THRESHOLD", DEFAULT_THRESHOLD))
        if not 0 <= cutoff <= 1:
            raise ValueError("SDET_SEMANTIC_THRESHOLD must be between 0 and 1.")
        model, vectors = _semantic_index()
        # Unit-normalized vectors: dot product equals cosine similarity.
        scores = _encode(model, [sentences[i] for i in pending]) @ vectors.T
        for i, similarities in zip(pending, scores):
            best, runner_up = similarities.argsort()[-2:][::-1]
            score = float(similarities[best])
            if score >= cutoff and score - float(similarities[runner_up]) >= MIN_SCORE_MARGIN:
                wording = _wording(sentences[i])
                if wording in {"Mentioned", "Required"}:
                    wording = "Inferred"  # The catalog skill itself wasn't named.
                groups[i].append([catalog.rows[best]["skill"], wording, f"Semantic suggestion ({score:.2f})", sentences[i]])
    return [row for group in groups for row in group]
