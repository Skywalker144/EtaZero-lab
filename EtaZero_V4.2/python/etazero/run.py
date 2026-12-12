"""Synchronous rounds using the source programs, with explicit stage ownership.

Recovery follows published source shards, exact sample checkpoints and atomic
directory publication. Uncommitted work is recomputed without replaying committed stages.
The source learner owns checkpoint state, file selection, and optimizer clocks.
"""
import fcntl
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import uuid

from . import ROOT, __version__
from .native_inputs import native_inputs
from .timing import RoundClock, compiler_seconds, committed_timing
from .replay import count_rows, plan_sampling, plan_training, commit_replay
from .stopping import StopRequest, StopRequested


def save_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp.' + uuid.uuid4().hex)
    try:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def prune_shuffle_snapshots(root, state, *, protected=()):
    """Keep two committed snapshots; the caller must hold the run directory lock.

    An unfinished round is outside the committed range. V4.1 finishes its epoch
    before committing a round, so older committed inputs are no longer needed.
    Explicit protections also allow maintenance of runs with older readers.
    """
    directory = Path(root) / 'shuffleddata'
    try:
        snapshots = sorted((path for path in directory.iterdir()
                            if path.name.isascii() and path.name.isdigit()
                            and int(path.name) <= state['completed_rounds']
                            and not path.is_symlink() and path.is_dir()),
                           key=lambda path: int(path.name))
    except FileNotFoundError:
        return []
    except OSError as error:
        print(f'WARNING: shuffle snapshot cleanup failed: {error}', file=sys.stderr, flush=True)
        return []
    protected = set(protected)
    removed = []
    for path in snapshots[:-2]:
        if path.name in protected or int(path.name) == state['active_round']:
            continue
        try:
            shutil.rmtree(path)
            removed.append(path.name)
        except OSError as error:
            # A partially removed old directory remains eligible on the next call.
            print(f'WARNING: could not remove old shuffle snapshot {path}: {error}',
                  file=sys.stderr, flush=True)
    if removed:
        print(f'Removed {len(removed)} old shuffle snapshots from {directory}', flush=True)
    return removed


def execute(argv, log, *, lock_fd=None, stopping=None):
    """Run source stages; CPU exporters reuse this process's imports."""
    if stopping is not None:
        stopping.check(started=False)
    print('Running:', ' '.join(map(str, argv)), flush=True)
    with (StopRequest() if stopping is None else nullcontext(stopping)) as stop, Path(log).open('w') as stream:
        stop.check(started=False)
        if len(argv) > 1 and Path(argv[1]) in {
                ROOT / 'python/export_model_pytorch.py', ROOT / 'python/export_muzero.py'}:
            from .exporting import execute_export
            execute_export(argv, stream)
            stop.check()
            return
        with subprocess.Popen(list(map(str, argv)), cwd=ROOT / 'python', stdout=stream,
                              stderr=subprocess.STDOUT, start_new_session=True,
                              pass_fds=() if lock_fd is None else ((lock_fd,) if isinstance(lock_fd, int) else lock_fd)) as child:
            stop.child = child
            try:
                if stop.requested:
                    stop.notify_child()
                code = child.wait()
            finally:
                stop.child = None
        stop.check()
        if code:
            raise RuntimeError(f'Source stage exited with {code}; see {log}')


def _learner_progress(path):
    import torch
    state = torch.load(path, map_location='cpu', weights_only=False)['train_state']
    return int(state['global_step_samples']), int(state['export_cycle_counter']), state.get('epoch_cursor')


def checkpoint_progress(path):
    return _learner_progress(path)[:2]


def _training_complete(samples, epoch, cursor, start, target, plan, batch_size):
    """A synchronous file group commits its samples and epoch cleanup together."""
    before = start['samples']
    if not before <= samples <= target:
        raise RuntimeError(f'Learner checkpoint has {samples} samples outside the planned range [{before}, {target}]')
    if samples == target:
        if epoch != start['epoch'] + int(target > before) or cursor is not None:
            raise RuntimeError('Learner reached its sample target without the expected epoch cleanup')
        return True
    if epoch != start['epoch']:
        raise RuntimeError('Learner advanced the epoch before completing the planned samples')
    if cursor is None:
        if samples != before:
            raise RuntimeError('Partial learner checkpoint has no epoch cursor')
    elif (cursor.get('files') != plan['files'] or cursor.get('batch_size') != batch_size or
          cursor.get('subepoch') != 0 or cursor.get('epoch_batches') != cursor.get('batches') or
          cursor.get('batches', -1) * batch_size != samples - before):
        raise RuntimeError('Partial learner checkpoint disagrees with the synchronous file plan')
    return False


def published_games(data):
    """Count source game hashes in atomically published NPZs for recovery accounting.

    Rows already contain targets from a finished game. An interrupted writer can
    lose buffered rows, but no published row is rewritten or turned into a fake
    partial-game target. MuZero shards retain the full referenced trajectories.
    """
    import numpy as np
    games = set()
    for path in sorted(data.glob('*.npz')):
        with np.load(path) as shard:
            hashes = np.unique(shard['globalTargetsNC'][:, 41:47], axis=0)
            games.update(map(tuple, hashes))
    return len(games)


def learner_command(root, config, *, stop_samples=None, epoch_files=None):
    network = (['-muzero-config', root / 'muzero_network.json'] if config.is_muzero else
               ['-model-kind', config.model_kind])
    return [sys.executable, ROOT / 'python/train.py',
        '-traindir', root / 'train', '-latestdatadir', root / 'shuffleddata',
        '-pos-len', config.canvas, '-batch-size', config.batch_size, *network,
        '-input-features', config.game if config.game in {'go', 'xiangqi'} else 'placement',
        '-samples-per-epoch', config.samples_per_epoch,
        '-no-export', '-quit-if-no-data',
        *(['-stop-at-samples', stop_samples] if stop_samples is not None else []),
        *(['-epoch-files', epoch_files] if epoch_files is not None else []),
        *config.train_args,
        *(['-initial-weights', root / 'initial/weights.ckpt'] if (root / 'initial/weights.ckpt').is_file() else [])]


def snapshot_source(destination):
    # One archive at run creation records uncommitted/untracked adaptations too.
    # It is evidence, not a hash contract checked on every read or restart.
    def include(info):
        if any(part in {'__pycache__', '.pytest_cache', 'scratch'} for part in Path(info.name).parts):
            return None
        return info
    with tarfile.open(destination, 'w:gz') as archive:
        for name in ('cpp', 'python', 'scripts', 'configs', 'LICENSE', 'licenses', 'VERSION', 'reference_sources.json'):
            archive.add(ROOT / name, arcname=name, filter=include)


def round_commit_path(root, state):
    number = state['completed_rounds'] + 1
    return root / 'rounds' / f'{number:06d}' / 'commit.json'


def run_round(root, config, state, binary, lock_fd=None, stopping=None):
    number = state['completed_rounds'] + 1
    commit_path = round_commit_path(root, state)
    if commit_path.is_file():
        # A completed round's time/model record is authoritative even when the
        # following state-pointer write was interrupted. Do not time it twice.
        commit = json.loads(commit_path.read_text())
        state.clear()
        state.update(commit['state'])
        save_json(root / 'state.json', state)
        print(f'Recovered committed round {number}', flush=True)
        return
    if state['active_round'] is None:
        state.update(active_round=number, phase='prepare', round_progress={
            'done': [], 'attempts': {}, 'stage_seconds': {}, 'stage_compile_seconds': {},
            'running': None, 'clock_running': False, 'wall_seconds': 0.0, 'compile_seconds': 0.0,
            'timing_valid': True})
    progress = state['round_progress']
    if progress['running'] is not None or progress['clock_running']:
        # The previous controller did not settle its last interval, whether
        # inside a child or between stages. The inherited lease prevents
        # takeover while a child still lives, but cannot recover missing time.
        if progress['running'] in ('train', 'initialize'):
            progress['stage_compile_seconds'][progress['running']] = None
            progress['compile_seconds'] = None
        progress.update(running=None, timing_valid=False)
        print('WARNING: resuming an unobserved controller interval; elapsed stage time is incomplete',
              file=sys.stderr, flush=True)
    clock = RoundClock(progress)
    def persist():
        clock.settle()
        save_json(root / 'state.json', state)
    progress['clock_running'] = True
    try:
        persist()
        _run_round(root, config, state, binary, lock_fd, progress, persist, stopping)
    finally:
        if state['active_round'] is not None:
            progress['clock_running'] = False
            persist()


def _run_round(root, config, state, binary, lock_fd, progress, persist, stopping=None):
    number = state['completed_rounds'] + 1
    directory = root / 'rounds' / f'{number:06d}'
    directory.mkdir(parents=True, exist_ok=True)
    logs = directory / 'logs'
    logs.mkdir(exist_ok=True)

    def done(name):
        return name in progress['done']

    def finish(name):
        if not done(name):
            progress['done'].append(name)
            persist()

    def stage(name, command, **attempt_fields):
        if stopping is not None:
            stopping.check()
        attempt = progress['attempts'].get(name, 0) + 1
        previous_fields = {key: progress[key] for key in attempt_fields if key in progress}
        progress.update(attempt_fields)
        progress['attempts'][name] = attempt
        progress['running'] = name
        state['phase'] = name
        receipt = None
        if name in ('train', 'initialize'):
            timing_dir = directory / 'timing'
            timing_dir.mkdir(exist_ok=True)
            receipt = timing_dir / f'{name}.{attempt}.json'
            command = [command[0], '-m', 'etazero.timed_learner', receipt, *command[1:]]
        persist()
        log = logs / (f'{name}.log' if attempt == 1 else f'{name}.{attempt}.log')
        started = time.monotonic()
        launched = True
        try:
            execute(command, log, lock_fd=lock_fd, stopping=stopping)
        except BaseException as error:
            if isinstance(error, StopRequested) and not error.started:
                launched = False
                for key in attempt_fields:
                    progress.pop(key)
                progress.update(previous_fields)
                if attempt == 1:
                    del progress['attempts'][name]
                else:
                    progress['attempts'][name] = attempt - 1
                log.unlink(missing_ok=True)  # At most an empty capture, no source process ran.
            if not isinstance(error, (RuntimeError, StopRequested)):
                progress['timing_valid'] = False
            raise
        finally:
            wall = time.monotonic() - started
            progress['stage_seconds'][name] = progress['stage_seconds'].get(name, 0.0) + wall
            if receipt is not None and launched:
                compiled = compiler_seconds(receipt, wall)
                old = progress['stage_compile_seconds'].get(name, 0.0)
                progress['stage_compile_seconds'][name] = None if compiled is None or old is None else old + compiled
                if compiled is None:
                    progress['compile_seconds'] = None
                    progress['timing_valid'] = False
                elif progress['compile_seconds'] is not None:
                    progress['compile_seconds'] += compiled
            progress['running'] = None
            persist()

    def retain_partial(path):
        # Only unpublished derived artifacts are moved aside. Raw data and
        # checkpoints stay where their producers committed them.
        if path.exists():
            discarded = directory / 'discarded'
            discarded.mkdir(exist_ok=True)
            path.rename(discarded / (path.name + '.' + uuid.uuid4().hex))

    model_files = (('representation.bin', 'dynamics.bin', 'prediction.bin', 'model.json')
                   if config.is_muzero else ('model.bin',))

    def publish(name, checkpoint, log_name, weights):
        published = root / 'models' / name
        if published.is_dir():
            finish(log_name)
            return published
        candidate = published.with_name(published.name + '.tmp')
        candidate.parent.mkdir(parents=True, exist_ok=True)
        retain_partial(candidate)
        exporter = 'export_muzero.py' if config.is_muzero else 'export_model_pytorch.py'
        layout = ['-pos-len', config.canvas] if config.is_muzero else ['-filename-prefix', 'model']
        stage(log_name, [sys.executable, ROOT / 'python' / exporter,
            '-checkpoint', checkpoint, '-export-dir', candidate,
            '-model-name', f'etazero-v{__version__.replace(".", "_")}-{name}', *layout,
            *(['-use-swa'] if weights == 'swa' else [])])
        if not all((candidate / file).is_file() for file in model_files):
            raise RuntimeError('Source export did not produce a complete model')
        candidate.rename(published)
        finish(log_name)
        return published

    def gate(candidate, baseline):
        # Native gatekeeper moves a hardlinked copy. Published model artifacts
        # remain immutable, including candidates that fail acceptance.
        gate_dir = directory / 'gatekeeper' / candidate.name
        gate_dir.mkdir(parents=True, exist_ok=True)
        receipt = gate_dir / 'result.json'
        testing = gate_dir / 'test' / candidate.name
        if not receipt.is_file():
            for source, target in ((candidate, testing), (baseline, gate_dir / 'accepted' / baseline.name)):
                target.mkdir(parents=True, exist_ok=True)
                for file in model_files:
                    if not (target / file).exists():
                        os.link(source / file, target / file)
            attempt = progress['attempts'].get('gatekeeper', 0) + 1
            matches = gate_dir / 'matches' / str(attempt)
            matches.mkdir(parents=True, exist_ok=True)
            stage('gatekeeper', [binary, 'gatekeeper', '-config', root / 'gatekeeper.resolved.cfg',
                '-test-models-dir', testing.parent, '-accepted-models-dir', gate_dir / 'accepted',
                '-rejected-models-dir', gate_dir / 'rejected', '-sgf-output-dir', matches,
                '-required-candidate-win-prop', config.gatekeeper_required_win_prop,
                '-no-autoreject-old-models', '-result-file', receipt,
                '-override-config', f'game={config.game},useMuZero={str(config.is_muzero).lower()}'])
        if not receipt.is_file():
            raise RuntimeError('Gatekeeper did not commit a decision; candidate and previous accepted model are preserved')
        result = json.loads(receipt.read_text())
        if result['candidate'] != candidate.name or result['baseline'] != baseline.name:
            raise RuntimeError('Gatekeeper receipt does not match this round candidate and baseline')
        destination = gate_dir / ('accepted' if result['accepted'] else 'rejected') / candidate.name
        if not destination.is_dir():
            # Receipt precedes the source directory move, so a killed process
            # can leave the already-decided candidate at its input location.
            destination.parent.mkdir(exist_ok=True)
            testing.rename(destination)
        finish('gatekeeper')
        return (candidate if result['accepted'] else baseline), result

    checkpoint = root / 'train/checkpoint.ckpt'
    accepted = root / state['accepted_model'] if state['accepted_model'] else None
    if number == 0 and (root / 'initial/weights.ckpt').is_file() and accepted is None:
        if not done('initialize'):
            if not checkpoint.is_file():
                stage('initialize', [*learner_command(root, config), '-initialize-only'])
            if checkpoint_progress(checkpoint) != (0, 0):
                raise RuntimeError('Initial learner checkpoint advanced the training clock')
            initial = root / 'initial'
            initial.mkdir(exist_ok=True)
            if not (initial / 'checkpoint.ckpt').exists():
                os.link(checkpoint, initial / 'checkpoint.ckpt')
            finish('initialize')
        accepted = publish('initial', root / 'initial/checkpoint.ckpt', 'initial_export', 'ordinary')

    # Only this fixed model is visible to the source polling loop throughout
    # this round, including all attempts after an interrupted selfplay process.
    models = directory / 'input_models'
    models.mkdir(exist_ok=True)
    input_name = 'random'
    if accepted is not None:
        input_name = accepted.name
        frozen = models / input_name
        frozen.mkdir(exist_ok=True)
        for file in model_files:
            if not (frozen / file).exists():
                os.link(accepted / file, frozen / file)
    output = root / 'selfplay' / f'{number:06d}'
    output.mkdir(parents=True, exist_ok=True)
    data = output / input_name / 'tdata'
    if 'selfplay_target' not in progress:
        sampling_plan = plan_sampling(config, state['replay'], number)
        progress.update(sampling_plan=sampling_plan, selfplay_target=sampling_plan['games'],
                        selfplay_base_games=0, selfplay_base_hashes=0)
        persist()
    while not done('selfplay'):
        attempt = progress['attempts'].get('selfplay', 0)
        receipt = directory / f'selfplay-{attempt}.json'
        completed = None
        if receipt.is_file():
            result = json.loads(receipt.read_text())
            if result['games_requested'] != progress['selfplay_requested']:
                raise RuntimeError('Selfplay completion receipt differs from the recorded request')
            if result['completed']:
                completed = progress['selfplay_attempt_target']
        if completed is None:
            completed = progress['selfplay_base_games'] + published_games(data) - progress['selfplay_base_hashes']
        if completed < progress['selfplay_target']:
            remaining = progress['selfplay_target'] - completed
            receipt = directory / f'selfplay-{attempt + 1}.json'
            stage('selfplay', [binary, 'selfplay', '-config', root / 'selfplay.resolved.cfg',
                '-models-dir', models, '-output-dir', output, '-max-games-total', remaining,
                '-result-file', receipt,
                '-override-config', f'game={config.game},dataBoardLen={config.canvas},switchNetsMidGame=false,'
                f'useMuZero={str(config.is_muzero).lower()},'
                f'rootSearchAlgorithm={"gumbel" if config.is_gumbel else "puct"}'],
                selfplay_requested=remaining, selfplay_attempt_target=progress['selfplay_target'])
            result = json.loads(receipt.read_text())
            if result['games_requested'] != remaining or not result['completed']:
                raise RuntimeError('Selfplay was interrupted before its quota completed; published samples were preserved')
            completed = progress['selfplay_target']
        rows = count_rows(data)
        if number == 0 and rows <= 0:
            raise RuntimeError('Bootstrap produced no valid training rows')
        if number == 1 and state['replay']['rows'] + rows < config.min_rows:
            deficit = config.min_rows - state['replay']['rows'] - rows
            extra = math.ceil(deficit / progress['sampling_plan']['rows_per_game'] * config.bootstrap_game_multiplier)
            # Receipts count all games, including games with zero training rows.
            # Hash counts are only a recovery fallback within an interrupted attempt.
            progress.update(selfplay_base_games=completed, selfplay_base_hashes=published_games(data),
                            selfplay_target=completed + extra)
            persist()
            continue
        progress['sampling'] = {'games': completed, 'rows': rows}
        finish('selfplay')

    shuffle = root / 'shuffleddata' / f'{number:06d}'
    scratch = directory / 'shuffle_scratch'
    if number > 0 and not done('shuffle'):
        if not shuffle.is_dir():
            pending = shuffle.with_name(shuffle.name + '.tmp')
            retain_partial(pending)
            retain_partial(scratch)
            pending.mkdir(parents=True)
            stage('shuffle', [sys.executable, ROOT / 'python/shuffle.py', root / 'selfplay',
                '-input-files-stable',
                '-out-dir', pending / 'train', '-out-tmp-dir', scratch,
                '-num-processes', config.shuffle_processes,
                '-approx-rows-per-out-file', config.shuffle_rows_per_file,
                '-keep-target-rows', config.shuffle_keep_rows,
                '-min-rows', config.min_rows,
                *(['-muzero-unroll-steps', config.muzero_unroll_steps] if config.is_muzero else []),
                *config.shuffle_args])
            if (pending / 'train.json').is_file():
                pending.rename(shuffle)
            else:
                raise RuntimeError('Selfplay reached min_rows but shuffle produced no training snapshot')
        finish('shuffle')
    if scratch.exists():
        try:
            shutil.rmtree(scratch)
        except OSError as error:
            print(f'WARNING: committed shuffle; scratch cleanup failed: {error}', file=sys.stderr, flush=True)

    after, epoch, cursor = _learner_progress(checkpoint) if checkpoint.is_file() else (0, 0, None)
    if 'train_start' not in progress:
        if after != state['total_samples'] or cursor is not None:
            raise RuntimeError('Learner checkpoint disagrees with the last committed round')
        progress['train_start'] = {'samples': after, 'epoch': epoch}
        progress['training_plan'] = (plan_training(config, state['replay'], number,
            progress['sampling']['rows'], shuffle) if number > 0 else
            dict(train_steps=0, snapshot_batches=0, available_credit=0.0))
        persist()
    start, plan = progress['train_start'], progress['training_plan']
    before = start['samples']
    target_samples = before + plan['train_steps'] * config.batch_size
    if not _training_complete(after, epoch, cursor, start, target_samples, plan, config.batch_size):
        # A previous controller could mark a clean learner pause as finished.
        # Never retrain underneath an already staged or published candidate.
        pattern = f'round-{number:06d}-s*'
        if (done('export') or done('gatekeeper') or
                any((root / 'torchmodels_toexport').glob(pattern)) or any((root / 'models').glob(pattern))):
            raise RuntimeError('Partial learner checkpoint after model publication')
        if done('train'):
            if not checkpoint.is_file():
                raise RuntimeError('Cannot recover completed train marker without its checkpoint')
            progress['done'].remove('train')
            persist()
        files_path = directory / 'epoch-files.json'
        save_json(files_path, plan['files'])
        stage('train', learner_command(root, config, stop_samples=target_samples, epoch_files=files_path))
        after, epoch, cursor = _learner_progress(checkpoint) if checkpoint.is_file() else (0, 0, None)
        if not _training_complete(after, epoch, cursor, start, target_samples, plan, config.batch_size):
            raise RuntimeError(f'Learner consumed {after - before} samples; planned {target_samples - before}')
    finish('train')

    # Publish only after the complete file group and source epoch cleanup.
    # Resume training from the full optimizer/Lookahead/SWA checkpoint.
    if after > before:
        candidate = root / 'torchmodels_toexport' / f'round-{number:06d}-s{after}-d{state["replay"]["rows"] + progress["sampling"]["rows"]}'
        candidate.mkdir(parents=True, exist_ok=True)
        if not (candidate / 'model.ckpt').exists():
            os.link(checkpoint, candidate / 'model.ckpt')

    selected = accepted
    published = None
    candidate_models = []
    skipped_candidates = []
    decision = {'accepted': None, 'reason': 'no_export'}
    candidates = sorted((root / 'torchmodels_toexport').glob(f'round-{number:06d}-s*-d*'),
                        key=lambda path: int(path.name.split('-s')[-1].split('-d')[0]))
    for candidate in candidates:
        if candidate.name.endswith('.tmp'):
            continue
        export_checkpoint = candidate / 'model.ckpt'
        if config.publish_weights == 'swa':
            import torch
            weights = torch.load(export_checkpoint, map_location='cpu', weights_only=False)
            swa_ready = int(weights['swa_model']['n_averaged']) > 0
            del weights
            if not swa_ready:
                skipped_candidates.append({'checkpoint': str(export_checkpoint.relative_to(root)),
                                           'reason': 'swa_not_ready'})
                print(f'WARNING: {candidate.name} has no SWA samples yet; skipping this candidate '
                      'and continuing training', file=sys.stderr, flush=True)
                continue
        published = publish(candidate.name, export_checkpoint, 'export', config.publish_weights)
        candidate_models.append(str(published.relative_to(root)))
        if config.gatekeeper_config is not None and selected is not None and selected.name != 'initial':
            selected, decision = gate(published, selected)
        else:
            decision = {'accepted': True, 'reason': 'initial_model'
                        if selected is None or selected.name == 'initial' else 'disabled'}
            selected = published
    if skipped_candidates and published is None:
        decision = {'accepted': None, 'reason': 'swa_not_ready'}
    persist()
    final_state = {**state, **committed_timing(state, progress),
                   'completed_rounds': number, 'accepted_model': str(selected.relative_to(root)) if selected is not None else None,
                   'active_round': None, 'phase': 'idle', 'total_samples': after}
    final_state['replay'] = commit_replay(state['replay'], number, progress['sampling'],
                                        progress['training_plan'], after - before)
    del final_state['round_progress']
    round_timing = dict(wall_seconds=progress['wall_seconds'], compile_seconds=progress['compile_seconds'],
                        seconds=(progress['wall_seconds'] - progress['compile_seconds']) if progress['timing_valid'] else None,
                        timing_valid=progress['timing_valid'])
    candidate_model = str(published.relative_to(root)) if published is not None else None
    save_json(directory / 'commit.json', {'state': final_state, 'round_timing': round_timing,
                                         'sampling': progress['sampling'],
                                         'candidate_model': candidate_model, 'candidate_models': candidate_models,
                                         'skipped_candidates': skipped_candidates, 'gatekeeper': decision})
    state.clear()
    state.update(final_state)
    save_json(root / 'state.json', state)
    try:
        save_json(directory / 'result.json', {'round': number, 'input_model': input_name, 'samples_before': before,
            'samples_after': after, 'model': str(selected.relative_to(root)) if selected is not None else None,
            'candidate_model': candidate_model, 'candidate_models': candidate_models,
            'skipped_candidates': skipped_candidates,
            'gatekeeper': decision, 'published_weights': config.publish_weights if published is not None else None,
            'stage_seconds': progress['stage_seconds'], 'stage_compile_seconds': progress['stage_compile_seconds'],
            'round_timing': round_timing, 'timing_valid': state['timing_valid'],
            'elapsed_seconds': state['elapsed_seconds'], 'timing_basis': state['timing_basis'],
            'stage_attempts': progress['attempts'], 'training_steps': (after - before) // config.batch_size,
            'sampling_plan': progress['sampling_plan'], 'sampling': progress['sampling'],
            'training_plan': progress['training_plan'], 'replay_credit': final_state['replay']['credit'],
            'training_epochs': epoch - progress['train_start']['epoch']})
    except OSError as error:
        print(f'WARNING: round {number} committed, but result.json could not be written: {error}', file=sys.stderr, flush=True)
    print(f'Completed round {number}: source learner samples {before} -> {after}; '
          f'elapsed {state["elapsed_seconds"]:.3f}s ({state["timing_basis"]})', flush=True)


def validate_budget(iterations, max_seconds):
    if iterations is not None and (type(iterations) is not int or iterations < 0):
        raise ValueError('iterations must be a nonnegative final iteration (0 is bootstrap)')
    if max_seconds is not None and (type(max_seconds) not in (int, float) or not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError('max_seconds must be finite and positive')


def verify_native_inputs(root, config):
    inputs = native_inputs(config)
    for name, content in inputs.items():
        saved = root / name
        if not saved.is_file():
            # Older profile runs saved their complete translated selfplay
            # input in config.json even before the first native stage.
            if config.gatekeeper_config is None and config.native_selfplay == content and len(inputs) == 1:
                saved.write_text(content)
            else:
                raise ValueError(f'Missing original native configuration {saved}; use the original source or a new run directory')
        elif saved.read_text() != content:
            raise ValueError(f'Native run configuration differs from {saved}')


def initialize_run(root, config, binary, weights, inputs):
    staging = root / '.etazero-initializing'
    if staging.is_symlink():
        raise ValueError('A new run requires an empty output directory')
    ready = staging / 'ready.json'
    published = json.loads(ready.read_text()) if ready.is_file() else []
    allowed = {'source.json', 'source.tar.gz', 'config.json', 'initial', 'muzero_network.json',
               'selfplay.resolved.cfg', 'gatekeeper.resolved.cfg', 'native-includes', 'state.json'}
    if ready.is_file() and (not isinstance(published, list) or not published or published[-1] != 'state.json' or
                            not set(published).issubset(allowed)):
        raise ValueError('Invalid initialization publication record')
    if any(p.name not in {'.lock', staging.name, *published} for p in root.iterdir()):
        raise ValueError('A new run requires an empty output directory')
    origin = None if weights is None else Path(weights).resolve()
    request_path = staging / 'request.json'
    if request_path.is_file():
        request = json.loads(request_path.read_text())
        if request['config'] != config.serializable() or (origin is not None and str(origin) != request['weights']):
            raise ValueError('Configuration or initial weights differ from the interrupted initialization')
        origin = Path(request['weights']) if request['weights'] is not None else None
    else:
        if staging.exists() and any(not (p.name.startswith('request.json.tmp.') and p.is_file()) for p in staging.iterdir()):
            raise ValueError('Unrecognized initialization directory')
        if origin is not None and not origin.is_file():
            raise ValueError(f'Initial weights not found: {origin}')
        staging.mkdir(exist_ok=True)
        save_json(request_path, {'config': config.serializable(), 'weights': str(origin) if origin is not None else None})
    files = staging / 'files'
    if not ready.is_file():
        if files.exists():
            shutil.rmtree(files)
        files.mkdir()
        for name, text in inputs.items():
            dest = files / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text)
        save_json(files / 'config.json', config.serializable())
        if config.is_muzero:
            save_json(files / 'muzero_network.json', config.muzero_network)
        source = json.loads((ROOT / 'reference_sources.json').read_text())
        revision = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
        snapshot_source(files / 'source.tar.gz')
        save_json(files / 'source.json', {'etazero_version': __version__, 'repository_commit': revision,
                                        'source': source, 'binary': str(binary), 'snapshot': 'source.tar.gz',
                                        'initial_weights': str(origin) if origin is not None else None})
        if origin is not None:
            (files / 'initial').mkdir()
            shutil.copyfile(origin, files / 'initial/weights.ckpt')
        state = dict(completed_rounds=-1, accepted_model=None, active_round=None, phase='idle', total_samples=0,
                     replay=dict(rows=0, credit=0.0, history=[]),
                     wall_seconds=0.0, compile_seconds=0.0, elapsed_seconds=0.0, timing_valid=True,
                     timing_basis='committed_wall_excluding_compile')
        save_json(files / 'state.json', state)
        published = sorted(p.name for p in files.iterdir() if p.name != 'state.json') + ['state.json']
        save_json(ready, published)
    for name in published:
        src, dest = files / name, root / name
        if src.exists():
            if dest.exists() or dest.is_symlink():
                raise ValueError(f'Initialization would overwrite {dest}')
            src.rename(dest)
        elif not dest.exists():
            raise RuntimeError(f'Missing initialization artifact {dest}')
    shutil.rmtree(staging)
    return json.loads((root / 'state.json').read_text())


def run(root, config, iterations=None, binary=None, *, max_seconds=None, weights=None, inherited_fds=()):
    config.validate()
    validate_budget(iterations, max_seconds)
    binary = Path(binary or ROOT / 'build/katago').resolve()
    if not binary.is_file():
        raise ValueError(f'Build the native engine first: {binary}')
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a') as lock, StopRequest() as stopping:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another controller is using {root}') from error
        state_path = root / 'state.json'
        inputs_checked = False
        if state_path.exists():
            if weights is not None:
                raise ValueError('An existing run owns its initialization; resume without weights')
            state = json.loads(state_path.read_text())
            if json.loads((root / 'config.json').read_text()) != config.serializable():
                raise ValueError('Run configuration differs from the existing run')
            staging = root / '.etazero-initializing'
            if (staging / 'ready.json').is_file() and (staging / 'request.json').is_file():
                shutil.rmtree(staging)
        else:
            state = initialize_run(root, config, binary, weights, native_inputs(config))
        if not state['timing_valid']:
            print('WARNING: cumulative timing is incomplete; budgets use observed wall time, not equal-time comparison data',
                  file=sys.stderr, flush=True)
        prune_shuffle_snapshots(root, state)
        plotted = False
        while state['active_round'] is not None or iterations is None or state['completed_rounds'] < iterations:
            stopping.check()
            if state['active_round'] is None and max_seconds is not None and state['elapsed_seconds'] >= max_seconds:
                print(f'Time budget reached after round {state["completed_rounds"]}: '
                      f'{state["elapsed_seconds"]:.3f}s >= {max_seconds:.3f}s', flush=True)
                break
            if not inputs_checked and not round_commit_path(root, state).is_file():
                verify_native_inputs(root, config)
                inputs_checked = True
            run_round(root, config, state, binary, (lock.fileno(), *inherited_fds), stopping=stopping)
            prune_shuffle_snapshots(root, state)
            refresh_plots(root, config)
            plotted = True
        if not plotted and state['completed_rounds'] >= 0:
            refresh_plots(root, config)
        return state


def refresh_plots(root, config):
    if config.auto_plot:
        try:
            from .plotting import plot_run
            plot_run(root)
        except Exception as error:
            print(f'WARNING: plotting failed; committed training remains valid: {error}', file=sys.stderr, flush=True)
