import random

import pytest
import spacy

from grammar_scorer import corrupt as C


@pytest.fixture(scope="module")
def nlp():
    return spacy.load("sv_core_news_sm")


def apply(op, nlp, text, seed=0, vocab=frozenset()):
    doc = nlp(text)
    edit = op(doc, random.Random(seed), vocab)
    return None if edit is None else C.render(doc, [edit])


def test_v2_word_order(nlp):
    assert apply(C.v2_word_order, nlp, "Efter jobbet gick jag till gymmet.") == "Efter jobbet jag gick till gymmet."


def test_v2_skips_questions_and_subject_first(nlp):
    assert apply(C.v2_word_order, nlp, "Jag gick till gymmet.") is None
    assert apply(C.v2_word_order, nlp, "Varför gick du dit?") is None


def test_definiteness_strips_suffix(nlp):
    assert apply(C.definiteness, nlp, "Den gamla bron renoverades.") == "Den gamla bro renoverades."


def test_gender_swaps_article(nlp):
    assert apply(C.gender, nlp, "Ett barn satt på bänken.") == "En barn satt på bänken."


def test_pronoun_case_keeps_capitalisation(nlp):
    assert apply(C.pronoun, nlp, "De bodde i Malmö.") == "Dem bodde i Malmö."


def test_compound_split_needs_vocabulary(nlp):
    text = "Hon köpte en vinterjacka."
    assert apply(C.compound_split, nlp, text) is None
    assert apply(C.compound_split, nlp, text, vocab=frozenset({"vinter", "jacka"})) == "Hon köpte en vinter jacka."


def test_render_cleans_spaces_after_deletion(nlp):
    doc = nlp("Vi väntade på bussen, men den kom aldrig.")
    assert C.render(doc, [C.Edit("missing_word", {2: ""})]) == "Vi väntade bussen, men den kom aldrig."


def test_corrupt_is_deterministic_and_changes_text(nlp):
    doc = nlp("Förra året reste vi till Japan, och vi bodde på ett litet hotell i Kyoto.")
    a = C.corrupt(doc, 2, random.Random(7))
    b = C.corrupt(doc, 2, random.Random(7))
    assert a is not None and a == b
    assert a.text != doc.text and 1 <= len(a.edits) <= 2


def test_score_decreases_with_errors():
    scores = [C.score_for(["definiteness"] * n) for n in range(5)]
    assert scores[0] == C.CLEAN_SCORE
    assert scores == sorted(scores, reverse=True)
    assert scores[1] == pytest.approx(0.40)
    assert C.score_for(["learner_error"]) == pytest.approx(0.40)  # unknown kinds count as one error
