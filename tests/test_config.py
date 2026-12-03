import pytest

from src.utils.config import load_config


def test_profile_overrides_defaults_and_keeps_cli_seed():
    config = load_config('E1', seed=7, profile='E1_10k')
    assert config['dataset_path'] == 'data/processed/e1_10k'
    assert config['epochs'] == 15
    assert config['run_kind'] == 'e1_10k'
    assert config['legacy_protocol'] is True
    assert config['experiment'] == 'E1'
    assert config['seed'] == 7


def test_pilot_and_profile_are_mutually_exclusive():
    with pytest.raises(ValueError, match='either --pilot or --profile'):
        load_config('E1', pilot=True, profile='E1_10k')


def test_unknown_profile_raises():
    with pytest.raises(FileNotFoundError, match='Unknown config profile'):
        load_config('E1', profile='does_not_exist')


def test_current_protocol_defaults_and_baseline():
    full = load_config('E1')
    baseline = load_config('B0')
    assert full['dataset_path'] == 'data/processed/pap_ner_dedup_audited_v2'
    assert all(load_config(name)['dataset_path'] == full['dataset_path']
               for name in ['B0', 'E2', 'E3', 'E4'])
    assert full['epochs'] == 8 and full['early_stopping_patience'] == 2
    assert baseline['baseline_architecture'] == 'bilstm_crf'


def test_v2_w2ner_extended_budget_is_shared():
    configs = [load_config(name, seed=42, profile='v2_w2ner_10_epochs')
               for name in ('E1', 'E2', 'E3', 'E4')]
    assert {config['epochs'] for config in configs} == {10}
    assert {config['dataset_path'] for config in configs} == {
        'data/processed/pap_ner_dedup_audited_v2'}
    assert {config['early_stopping_patience'] for config in configs} == {2}
