import pytest

from scripts.audit_f1_reliability import counts, negative_controls, strict_bio_spans, validated_entities


def test_independent_exact_match_negative_controls():
    cases = negative_controls()
    assert cases['all_o']['f1'] == 0
    assert cases['perfect']['f1'] == 1
    assert cases['wrong_type']['tp'] == 2
    assert cases['shifted_boundary']['fp'] == cases['shifted_boundary']['fn'] == 1
    assert cases['dropped_entity']['fn'] == 1
    assert cases['added_entity']['fp'] == 1
    assert cases['swapped_sentences']['f1'] < 1
    assert cases['duplicate_prediction_rejected']


def test_independent_score_keeps_sentence_id_and_type_in_match_key():
    gold = {'a': {(0, 1, 'CQ')}, 'b': {(0, 1, 'NG')}}
    wrong_sentence = {'a': {(0, 1, 'NG')}, 'b': {(0, 1, 'CQ')}}
    result = counts(gold, wrong_sentence)
    assert (result['tp'], result['fp'], result['fn'], result['f1']) == (0, 2, 2, 0)


def test_reject_duplicate_predictions_instead_of_silently_deduplicating():
    with pytest.raises(ValueError, match='Duplicate entity'):
        validated_entities([[0, 1, 'CQ'], [0, 1, 'CQ']], 'dev:1', 3, ('CQ',))


def test_independent_raw_bio_parser_enforces_boundary_and_type():
    assert strict_bio_spans(['O', 'B-CQ', 'I-CQ', 'O', 'B-NG'], ('CQ', 'NG')) == [
        (1, 3, 'CQ'), (4, 5, 'NG')]
    with pytest.raises(ValueError, match='Illegal raw BIO'):
        strict_bio_spans(['O', 'I-CQ'], ('CQ',))
