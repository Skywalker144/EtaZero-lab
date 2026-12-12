"""Recovery at real source publication boundaries, including subprocess lifetime."""
from dataclasses import asdict
import importlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import fcntl
import pytest
import torch

from etazero import ROOT
from etazero.config import RunConfig
from katago.train.load_model import load_checkpoint

controller = importlib.import_module('etazero.run')
gpu = pytest.mark.skipif(os.environ.get('ETAZERO_GPU_TESTS') != '1', reason='requires native CUDA and learner')


def wait_until(predicate, seconds=15):
    deadline = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError('Timed out waiting for subprocess boundary')
        time.sleep(.02)


def test_training_requires_matching_sample_epoch_and_cursor_progress():
    start = dict(samples=16, epoch=3)
    plan = dict(files=['a.npz', 'b.npz'])
    cursor = dict(files=plan['files'], batch_size=4, batches=1, epoch_batches=1, subepoch=0)

    def complete(samples, epoch, saved=None, target=24):
        return controller._training_complete(samples, epoch, saved, start, target, plan, 4)

    assert complete(16, 3, target=16)
    assert not complete(16, 3)
    assert not complete(20, 3, cursor)
    assert complete(24, 4)
    for samples, epoch, saved in [(12, 3, None), (28, 4, None), (20, 4, cursor), (20, 3, None),
                                  (24, 3, None), (24, 5, None), (24, 4, cursor), (16, 3, cursor)]:
        with pytest.raises(RuntimeError):
            complete(samples, epoch, saved)
    for field, value in [('files', ['b.npz']), ('batch_size', 8), ('batches', 0),
                         ('epoch_batches', 2), ('subepoch', 1)]:
        with pytest.raises(RuntimeError, match='synchronous file plan'):
            complete(20, 3, {**cursor, field: value})


@pytest.mark.parametrize("extra", [5, 10])
def test_interrupt_before_top_up_restores_request_and_game_count(tmp_path, monkeypatch, extra):
    from dataclasses import replace
    config = replace(recovery_config(tmp_path, 'alphazero'), min_rows=10 + extra,
                     bootstrap_game_multiplier=1.)
    state = dict(completed_rounds=0, active_round=None, accepted_model=None, replay={'rows': 0})
    monkeypatch.setattr(controller, 'plan_sampling', lambda *_: {'games': 10, 'rows_per_game': 1})
    games = []
    interrupted = False
    monkeypatch.setattr(controller, 'published_games', lambda _: sum(games))
    monkeypatch.setattr(controller, 'count_rows', lambda _: sum(games))

    def execute(command, log, **kwargs):
        nonlocal interrupted
        if command[1] != 'selfplay':
            raise RuntimeError("reached shuffle")
        requested = command[command.index('-max-games-total') + 1]
        if games and not interrupted:
            interrupted = True
            raise controller.StopRequested(started=False)
        games.append(requested)
        receipt = command[command.index('-result-file') + 1]
        receipt.write_text(json.dumps(dict(games_requested=requested, completed=True)))

    monkeypatch.setattr(controller, 'execute', execute)
    with pytest.raises(controller.StopRequested):
        controller.run_round(tmp_path, config, state, 'native')
    saved = json.loads((tmp_path / 'state.json').read_text())
    assert saved['round_progress']['selfplay_requested'] == 10
    assert saved['round_progress']['selfplay_attempt_target'] == 10
    with pytest.raises(RuntimeError, match="reached shuffle"):
        controller.run_round(tmp_path, config, saved, 'native')
    assert games == [10, extra]
    assert saved['round_progress']['sampling'] == {'games': sum(games), 'rows': sum(games)}


def test_stage_keeps_directory_locked_after_controller_is_killed(tmp_path):
    # The stage is an actual child process, orphaned by SIGKILL of its controller.
    # Completion is controlled by a file so the lock lifetime has no timing race.
    stage = tmp_path / 'stage.py'
    stage.write_text('import os, time\nfrom pathlib import Path\n'
                     f'root = Path({str(tmp_path)!r})\n'
                     '(root / "ready").write_text(str(os.getpid()))\n'
                     'while not (root / "release").exists(): time.sleep(.02)\n')
    parent_code = (
        'import fcntl, sys\nfrom pathlib import Path\nfrom etazero.run import execute\n'
        f'root = Path({str(tmp_path)!r})\n'
        'with (root / ".lock").open("a") as lock:\n'
        ' fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)\n'
        ' execute([sys.executable, root / "stage.py"], root / "stage.log", lock_fd=lock.fileno())\n')
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'python'))
    parent = subprocess.Popen([sys.executable, '-c', parent_code], env=env, stdout=subprocess.DEVNULL)
    try:
        wait_until(lambda: (tmp_path / 'ready').exists())
        parent.kill()
        parent.wait(timeout=10)
        with (tmp_path / '.lock').open('a') as lock:
            with pytest.raises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            (tmp_path / 'release').touch()

            def acquire():
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return True
                except BlockingIOError:
                    return False

            wait_until(acquire)
    finally:
        (tmp_path / 'release').touch()
        if parent.poll() is None:
            parent.kill()
        parent.wait(timeout=10)


def recovery_config(tmp_path, algorithm, *, fp16=True):
    cfg = tmp_path / 'selfplay.cfg'
    cfg.write_text(f'@include {os.path.relpath(ROOT / "configs/checks/source_go.cfg", tmp_path)}\n'
                   'game = renju\nkomiMean = 0\nbSizes = 3\nmaxMovesPerGame = 9\nbalanceOpeningProb = 0\n'
                   'maxVisits = 8\nuseGraphSearch = false\nsubtreeValueBiasFactor = 0\n'
                   'rootSymmetryPruning = false\ngumbelMaxConsideredActions = 4\n'
                   'cudaUseFP16 = true\n')
    if not fp16:
        with cfg.open('a') as f:
            f.write('inputsUseNHWC = true\neigenUseFP16 = false\n')
    network = {}
    if 'muzero' in algorithm:
        from test_muzero_model import make_model
        network = dict(muzero_network=asdict(make_model('renju').network_config), muzero_unroll_steps=3)
    else:
        network = dict(model_kind='b2c16-fson-mish')
    return RunConfig(selfplay_config=str(cfg), algorithm=algorithm, game='renju',
        canvas=5, batch_size=4, bootstrap_games=4, train_steps=4,
        publish_weights='swa', shuffle_rows_per_file=8, shuffle_keep_rows=512,
        min_rows=1, train_args=('-use-adamw', *(('-use-fp16',) if fp16 else ()), '-no-compile',
            '-lookahead-k', '2', '-swa-period-samples', '8', '-no-longterm-checkpoints'), **network).validate()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('algorithm', ['alphazero', 'gumbel_muzero'])
def test_recover_partial_games_epochs_and_atomic_publications(tmp_path, monkeypatch, algorithm, device):
    flag = 'ETAZERO_GPU_TESTS' if device == 'cuda' else 'ETAZERO_EIGEN_TESTS'
    if os.environ.get(flag) != '1':
        pytest.skip('requires native ' + device + ' backend')
    if device == 'cpu':
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    binary = ROOT / ('build/katago' if device == 'cuda' else 'build-eigen/katago')
    config = recovery_config(tmp_path, algorithm, fp16=device == 'cuda')
    root = tmp_path / 'run'
    fault = ['partial_selfplay']
    actual_execute, actual_save = controller.execute, controller.save_json
    calls = []
    requested_games = []

    def execute(command, log, **kwargs):
        stage = Path(log).name.split('.')[0]
        calls.append(stage)
        command = list(command)
        if stage == 'selfplay':
            index = command.index('-max-games-total') + 1
            requested_games.append(int(command[index]))
            if fault[0] == 'partial_selfplay':
                # Commit one actual game, but lose the process completion receipt.
                command[index] = 1
                actual_execute(command, log, **kwargs)
                Path(command[command.index('-result-file') + 1]).unlink()
                raise RuntimeError('injected partial selfplay')
        if stage == 'train':
            assert '-stop-at-samples' in command
            assert '-no-repeat-files' not in command
            assert '-no-export' in command
        actual_execute(command, log, **kwargs)
        if (stage, fault[0]) in [('selfplay', 'receipt'), ('train', 'partial_train'),
                                ('export', 'partial_export'),
                                ('shuffle', 'partial_shuffle')]:
            raise RuntimeError('injected after source commit')

    def save(path, value):
        # Fail between atomic directory publication and the controller marker.
        if Path(path).name == 'state.json' and value.get('active_round') is not None:
            finished = value['round_progress']['done']
            if (fault[0] == 'train_receipt' and 'train' in finished or
                    fault[0] == 'shuffle_publication' and 'shuffle' in finished or
                    fault[0] == 'model_publication' and 'export' in finished):
                raise RuntimeError('injected after atomic publication')
        actual_save(path, value)

    monkeypatch.setattr(controller, 'execute', execute)
    monkeypatch.setattr(controller, 'save_json', save)

    def interrupted(name):
        fault[0] = name
        with pytest.raises(RuntimeError, match='injected'):
            controller.run(root, config, 1, binary=binary)
        state = json.loads((root / 'state.json').read_text())
        cold = name in ('partial_selfplay', 'receipt')
        assert state['completed_rounds'] == (-1 if cold else 0)
        assert state['active_round'] == (0 if cold else 1)

    interrupted('partial_selfplay')
    input_name = 'random'
    data = root / 'selfplay/000000' / input_name / 'tdata'
    assert controller.published_games(data) == 1
    initial_shards = {p: p.read_bytes() for p in data.glob('*.npz')}
    interrupted('receipt')
    assert requested_games == [4, 3]
    assert controller.published_games(data) == 4
    assert all(p.read_bytes() == content for p, content in initial_shards.items())
    interrupted('partial_shuffle')
    assert calls.count('selfplay') == 2  # Receipt avoids replay after normal native exit.
    interrupted('shuffle_publication')
    snapshot = root / 'shuffleddata/000001'
    shuffled = {p: p.read_bytes() for p in snapshot.rglob('*') if p.is_file()}
    interrupted('partial_train')
    first = load_checkpoint(root / 'train/checkpoint.ckpt')
    assert first['train_state']['global_step_samples'] > 0
    plan = json.loads((root / 'state.json').read_text())['round_progress']['training_plan']
    assert first['train_state']['global_step_samples'] == plan['train_steps'] * config.batch_size
    assert 'epoch_cursor' not in first['train_state']
    assert first['train_state']['export_cycle_counter'] == 1
    assert 'lookahead' in first
    assert bool(first['learner_runtime']['scaler']) == (device == 'cuda')
    interrupted('train_receipt')
    second = load_checkpoint(root / 'train/checkpoint.ckpt')
    # An absolute stop target prevents replay when the controller loses the receipt.
    assert second['train_state']['global_step_samples'] == first['train_state']['global_step_samples']
    assert second['swa_model']['n_averaged'] == first['swa_model']['n_averaged']
    assert all(torch.equal(value, first['model'][key]) for key, value in second['model'].items())
    checkpoint_bytes = (root / 'train/checkpoint.ckpt').read_bytes()
    interrupted('partial_export')
    interrupted('model_publication')
    published = sorted((root / 'models').glob('round-000001-s*'))[-1]
    published_bytes = {p: p.read_bytes() for p in published.iterdir()}
    call_count = len(calls)
    fault[0] = None
    result = controller.run(root, config, 1, binary=binary)
    assert len(calls) == call_count  # Adopt the already published candidate.
    assert result['completed_rounds'] == 1 and result['active_round'] is None
    assert (root / 'train/checkpoint.ckpt').read_bytes() == checkpoint_bytes
    assert all(p.read_bytes() == content for p, content in published_bytes.items())
    assert all(p.read_bytes() == content for p, content in shuffled.items())
    assert all(p.read_bytes() == content for p, content in initial_shards.items())
    assert calls.count('train') == 1 and calls.count('shuffle') == 2 and calls.count('export') == 2
    if config.is_muzero:
        assert calls.count('initialize') == calls.count('initial_export') == 0
    discarded = root / 'rounds/000001/discarded'
    assert any(discarded.glob('000001.tmp.*')) and any(discarded.glob('round-000001-s*.tmp.*'))
    report = json.loads((root / 'rounds/000001/result.json').read_text())
    # Injected state-write failures left the controller clock open on disk.
    # The model/batch commits remain recoverable, but the missing wall interval
    # cannot be reconstructed from source artifacts or reported as exact time.
    assert not report['timing_valid']
    assert report['timing_basis'] == 'observed_wall_incomplete'
    assert report['stage_attempts']['train'] == 1
    assert controller.run(root, config, 1, binary=binary) == result


@gpu
def test_native_interruption_receipt_does_not_claim_quota_completed(tmp_path):
    config = recovery_config(tmp_path, 'alphazero')
    models = tmp_path / 'models'; models.mkdir()
    output = tmp_path / 'data'; output.mkdir()
    receipt = tmp_path / 'completion.json'
    log = tmp_path / 'selfplay.log'
    with log.open('w') as stream:
        process = subprocess.Popen([str(ROOT / 'build/katago'), 'selfplay', '-config', config.selfplay_config,
            '-models-dir', str(models), '-output-dir', str(output), '-max-games-total', '1000000',
            '-result-file', str(receipt)], stdout=stream, stderr=subprocess.STDOUT)
        try:
            wait_until(lambda: 'starting game on new neural net' in log.read_text(), seconds=30)
            process.send_signal(signal.SIGTERM)
            assert process.wait(timeout=30) == 0
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)
    assert json.loads(receipt.read_text()) == {'games_requested': 1000000, 'completed': False}


@pytest.mark.parametrize('role', ['selfplay', 'gatekeeper'])
def test_rounds_use_frozen_native_inputs_and_resume_detects_nested_change(tmp_path, monkeypatch, role):
    from dataclasses import replace
    config = recovery_config(tmp_path, 'alphazero')
    raw = tmp_path / f'{role}-raw.cfg'
    nested = tmp_path / 'subdir'
    nested.mkdir()
    included = nested / 'internal settings.cfg'
    included.write_text('maxVisits = 12\nlabel = "quoted # value"\n')
    (nested / 'second.cfg').write_text('@include = "internal settings.cfg" # relative path\nmaxVisits = 15\n')
    raw.write_text('@include subdir/second.cfg\nnumSearchThreads = 1\n')
    config = replace(config, **{f'{role}_config': str(raw)})
    root = tmp_path / 'run'
    monkeypatch.setattr(controller, 'snapshot_source', lambda p: p.touch())
    with pytest.raises(RuntimeError, match='Source stage exited'):
        controller.run(root, config, 0, binary='/bin/false')
    frozen = root / f'{role}.resolved.cfg'
    binary = ROOT / 'build/katago'
    if binary.is_file():
        def parsed(path):
            output = subprocess.check_output([binary, 'match', '-config', path, '-print-config'], text=True)
            return json.loads(output)['resolved_config']
        assert parsed(raw) == parsed(frozen)
    included.write_text('maxVisits = 12\nlabel = "next value"\n')
    if binary.is_file():
        assert parsed(raw) != parsed(frozen)
    with pytest.raises(ValueError, match='Native run configuration differs'):
        controller.run(root, config, 0, binary='/bin/false')
    assert json.loads((root / 'state.json').read_text())['round_progress']['attempts'] == {'selfplay': 1}


@pytest.mark.parametrize('failure', ['archive', 'publish'])
def test_interrupted_creation_resumes_with_its_original_weights(tmp_path, monkeypatch, failure):
    config = recovery_config(tmp_path, 'alphazero')
    root = tmp_path / 'run'
    weights = tmp_path / 'initial.ckpt'
    weights.write_bytes(b'original-checkpoint')
    def archive(path):
        path.write_bytes(b'incomplete')
        if failure == 'archive':
            raise KeyboardInterrupt
    def rename(path, target):
        if failure == 'publish' and target == root / 'state.json':
            raise KeyboardInterrupt
        return original_rename(path, target)
    original_rename = Path.rename
    with monkeypatch.context() as first:
        first.setattr(controller, 'snapshot_source', archive)
        first.setattr(Path, 'rename', rename)
        with pytest.raises(KeyboardInterrupt):
            controller.run(root, config, 0, binary='/bin/false', weights=weights)
    assert not (root / 'state.json').exists()
    monkeypatch.setattr(controller, 'snapshot_source', lambda path: path.write_bytes(b'archive'))
    if failure == 'publish':
        weights.unlink()  # Fully prepared weights have already been published.
    with pytest.raises(RuntimeError, match='Source stage exited'):
        controller.run(root, config, 0, binary='/bin/false')
    assert (root / 'initial/weights.ckpt').read_bytes() == b'original-checkpoint'
    assert (root / 'state.json').is_file() and not (root / '.etazero-initializing').exists()
    assert json.loads((root / 'source.json').read_text())['initial_weights'] == str(weights)
