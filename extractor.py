"""Extract literal mentions from a posting, without consulting the skill catalog."""

import re
from functools import lru_cache

from matcher import MAX_CHARS, MAX_SENTENCES

MODEL_NAME = "urchade/gliner_small-v2.1"
MODEL_REVISION = "4e091416cf7c3481db542c2a3d26156916f3a47f"
_LABELS = ["software tool", "technical skill", "testing method", "programming language", "soft skill"]
# A conservative UTF-8 byte budget leaves room for subwords and the label prompt
# even on punctuation-heavy input. Evidence is never shortened to this limit.
_WINDOW_BYTES = 160


@lru_cache(maxsize=1)
def _get_model():
    from gliner import GLiNER

    model = GLiNER.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    return model.to("cpu").eval()


def _windows(sentence):
    """Yield (character offset, exact slice) windows, splitting only at whitespace."""
    words = list(re.finditer(r"\S+", sentence))
    first = 0
    while first < len(words):
        start = words[first].start()
        stop = first
        while stop < len(words):
            end = words[stop].end()
            if end - start > _WINDOW_BYTES or len(sentence[start:end].encode("utf-8")) > _WINDOW_BYTES:
                break
            stop += 1
        if stop == first:
            raise ValueError(f"A token exceeds {_WINDOW_BYTES} UTF-8 bytes. Split the token before extraction.")
        yield start, sentence[start:words[stop - 1].end()]
        if stop == len(words):
            break
        # Keep about half the words as context; always consume at least one.
        first += max(1, (stop - first) // 2)


def extract_mentions(text: str) -> list[list[str]]:
    """Return [literal phrase, 'Mentioned', 'GLiNER span', evidence] in source order.

    Sentences and bullet lines use the same boundaries and limits as matcher.
    Repeated occurrences are distinct. Overlapping spans keep the longest
    prediction (earliest on ties); no requirement or preference is inferred.
    """
    if len(text) > MAX_CHARS:
        raise ValueError(f"Posting exceeds {MAX_CHARS:,} characters.")
    sentences = [s.strip() for line in text.splitlines()
                 for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
    if len(sentences) > MAX_SENTENCES:
        raise ValueError(f"Posting exceeds {MAX_SENTENCES} sentences or bullet lines.")

    # Validate all windows before expensive inference (including model loading).
    inputs = [(sentence, list(_windows(sentence))) for sentence in sentences]
    rows = []
    for sentence, windows in inputs:
        spans = set()
        for offset, window in windows:
            for entity in _get_model().predict_entities(window, _LABELS, threshold=0.5):
                start, end = entity.get("start"), entity.get("end")
                if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(window):
                    continue
                phrase = window[start:end]
                if phrase == entity.get("text") and phrase.strip():
                    spans.add((offset + start, offset + end))

        kept, occupied = [], set()
        for start, end in sorted(spans, key=lambda s: (s[0] - s[1], s[0])):
            positions = range(start, end)
            if occupied.isdisjoint(positions):
                occupied.update(positions)
                kept.append((start, end))
        for start, end in sorted(kept):
            rows.append([sentence[start:end], "Mentioned", "GLiNER span", sentence])
    return rows
