import pytest
from src.evaluation.metrics import metrics, error_examples
from src.utils.config import load_config


def test_hand_computed_metrics():
    gold = {('a', 0, 2, 'CQ'), ('a', 3, 4, 'NG')}
    pred = {('a', 0, 2, 'CQ'), ('a', 3, 4, 'SL'), ('b', 0, 2, 'CQ')}
    result = metrics(gold, pred)
    assert result['micro']['precision'] == pytest.approx(1 / 3)
    assert result['micro']['recall'] == .5
    assert result['micro']['f1'] == .4
    assert result['per_type']['CQ']['f1'] == pytest.approx(2 / 3)
    assert result['macro_f1'] == pytest.approx(2 / 15)
    assert any(e.get('reason') == 'type' for e in error_examples(gold, pred))


def test_boundary_and_sentence_identity():
    gold = {('a', 0, 2, 'CQ')}
    assert metrics(gold, {('a', 0, 1, 'CQ')})['micro']['f1'] == 0
    assert metrics(gold, {('b', 0, 2, 'CQ')})['micro']['f1'] == 0
    assert metrics([], [])['micro']['f1'] == 0


def test_fair_configs():
    full = load_config('E1')
    for exp, allowed in [('E2', {'use_dconv'}), ('E3', {'distance_dim'}), ('E4', {'region_dim'})]:
        config = load_config(exp)
        differences = {key for key in full if full[key] != config[key]}
        assert differences == allowed | {'experiment'}
    baseline = load_config('B0')
    for key in ['dataset_path', 'epochs', 'train_split', 'dev_split', 'run_kind',
                'early_stopping_patience', 'early_stopping_min_epochs']:
        assert baseline[key] == full[key]
    assert baseline['baseline_architecture'] == 'bilstm_crf'
    assert baseline['batch_size'] * baseline['accumulation_steps'] == full['batch_size'] * full['accumulation_steps'] == 8
