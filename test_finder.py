"""Run these with pytest. Two checks exercise the actual HF model (no mock)."""
import pytest
from matcher import find_skills


def test_direct_tool_preserves_evidence():
    text = 'You must know Playwright.'
    assert find_skills(text, semantic=False) == [['Playwright', 'Required', 'Exact keyword', text]]


def test_negative_does_not_create_requirement():
    text = 'Playwright experience is not required.'
    assert find_skills(text) == [['Playwright', 'Not required', 'Exact keyword', text]]


def test_preferred_is_not_required():
    assert find_skills('Jenkins preferred.')[0][1] == 'Preferred'


def test_empty():
    assert find_skills(' \n ') == []


def test_length_limit():
    with pytest.raises(ValueError):
        find_skills('x' * 20001)


def test_paraphrase_improves_on_keywords():
    sentence = 'Check that our services return the right status codes and response bodies.'
    assert find_skills(sentence, semantic=False) == []
    matches = find_skills(sentence)
    assert any(r[0] == 'API testing' and r[1] == 'Inferred' and r[3] == sentence for r in matches)


def test_unrelated_with_real_model():
    assert find_skills('We offer free lunch.') == []


@pytest.mark.parametrize('semantic', [False, True], ids=['keywords', 'keywords-plus-ai'])
def test_real_posting_returns_expected_skills_per_sentence(semantic):
    cases = {
        'Design, develop, and maintain automated test frameworks for web, API, batch, and integration testing.': {
            'Test automation framework development', 'Web testing', 'API testing', 'Batch testing', 'Integration testing'},
        'Execute functional, regression, integration, UAT, and end-to-end test scenarios.': {
            'Functional testing', 'Regression testing', 'Integration testing', 'User acceptance testing', 'End-to-end testing'},
        'Develop reusable automation assets to improve test efficiency and coverage.': {'Test automation development'},
    }
    rows = find_skills('\n'.join(cases), semantic=semantic)
    assert len(rows) == sum(map(len, cases.values()))
    for sentence, expected in cases.items():
        assert {name for name, _, _, evidence in rows if evidence == sentence} == expected


def test_short_forms_need_a_test_context():
    assert find_skills('Develop web and API documentation.') == []
    assert {r[0] for r in find_skills('Write batch and web tests.')} == {'Batch testing', 'Web testing'}
