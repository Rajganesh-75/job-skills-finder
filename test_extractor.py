"""Checks for extracting literal mentions rather than guessing catalog labels."""
import pytest
import extractor
from matcher import find_skills


def test_spans_quote_original_and_reject_unbacked_predictions(monkeypatch):
    sentence = 'Experience with DeltaRunner is not required.'
    start = sentence.index('DeltaRunner')
    span = dict(start=start, end=start+len('DeltaRunner'), text='DeltaRunner')

    class FakeModel:
        def predict_entities(self, text, labels, threshold):
            return [span, span, dict(start=start, end=span['end'], text='a different tool'),
                    dict(start=-1, end=4, text='oops')]

    monkeypatch.setattr(extractor, '_get_model', FakeModel)
    assert extractor.extract_mentions(sentence) == [['DeltaRunner', 'Mentioned', 'GLiNER span', sentence]]


def test_empty_does_not_load_model(monkeypatch):
    monkeypatch.setattr(extractor, '_get_model', lambda: pytest.fail('unnecessary model load'))
    assert extractor.extract_mentions(' \n ') == []


def test_rejects_oversize_posting():
    with pytest.raises(ValueError):
        extractor.extract_mentions('x' * 20001)


def test_uncatalogued_tool_with_real_extractor():
    sentence = 'Write contract tests using Pact.'
    assert 'Pact' not in {r[0] for r in find_skills(sentence, semantic=False)}
    rows = extractor.extract_mentions(sentence)
    assert any('Pact' in phrase for phrase, *_ in rows)
    assert all(phrase in sentence and evidence == sentence for phrase, _, _, evidence in rows)
