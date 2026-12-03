import json
import pytest
from scripts.aggregate_results import aggregate


def record(seed=42, experiment='E1', protocol='a', kind='full'):
    return {'seed': seed, 'experiment': experiment, 'dataset_manifest_sha256': protocol, 'run_kind': kind,
            'split': 'test_clean', 'micro': {'f1': .8}, 'macro_f1': .6, 'milliseconds_per_sentence': 10.}


def files(tmp_path, records):
    paths = []
    for i, value in enumerate(records):
        path = tmp_path / f'{i}.json'
        path.write_text(json.dumps(value))
        paths.append(path)
    return paths


def test_single_seed_has_no_invented_std(tmp_path):
    table = aggregate(files(tmp_path, [record()]), tmp_path / 'out')
    assert table[0]['micro_f1_sample_std'] is None
    assert not (tmp_path / 'out/results.png').exists()


@pytest.mark.parametrize('rows', [
    [record(), record()],
    [record(), record(seed=123, protocol='b')],
    [record(), record(seed=123, kind='pilot')],
])
def test_incomparable_runs_rejected(tmp_path, rows):
    with pytest.raises(ValueError):
        aggregate(files(tmp_path, rows), tmp_path / 'out')


def test_incomplete_matrix_rejected(tmp_path):
    with pytest.raises(ValueError, match='Missing'):
        aggregate(files(tmp_path, [record()]), tmp_path / 'out', require_complete=True)


def test_complete_single_seed_matrix(tmp_path):
    rows = [record(experiment=name) for name in ('B0', 'E1', 'E2', 'E3', 'E4')]
    table = aggregate(files(tmp_path, rows), tmp_path / 'out', require_complete=True, seeds=(42,))
    assert len(table) == 5
    assert all(row['runs'] == 1 and row['micro_f1_sample_std'] is None for row in table)
    report = json.loads((tmp_path / 'out/results.json').read_text())
    assert report['complete'] is True
