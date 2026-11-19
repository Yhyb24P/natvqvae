"""Fixed-background factorized generation from frozen ESM/task head probability mixtures."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .data import AA, PopulationData, generation_masks, load_yaml, sha256_file, stable_seed, write_json
from .evaluate import _bootstrap
from .fragment_comparison import _require
from .generation_comparison import _site_pair_aggregate
from .model import FrozenEncoder, build_model, load_checkpoint, sample_letters, target_tensors
from .test_data import load_recovered_test

ARMS = ('esm', 'task', 'mixture')
CONTRASTS = (('mixture', 'task'), ('mixture', 'esm'), ('task', 'esm'))
_DIFF_METRICS = ('mean_Hamming', 'unique_sequences', 'mean_site_edit_rate', 'mean_site_entropy',
                 'mean_pair_edit_covariance')
_PAIR_METRICS = ('sample_identity_fraction', 'composition_tv')
_TEST_FILES = ('test.csv', 'test.fasta', 'manifest.json', 'historical_use.json')


def _run_id(arm, seed):
    return f'{arm}_replica{seed}_factorized' if arm == 'esm' else f'{arm}_seed{seed}_factorized'


def _backgrounds(config, data):
    manifest = json.loads(Path(config['backgrounds']).read_text())
    records = {record.sequence_id: record for record in load_recovered_test(data, config['test_data'])}
    paths = [config['study_config'], config['sources'], config['target'], data.sources['population'],
             *data.sources['splits'].values(), *(Path(config['test_data']) / name for name in _TEST_FILES)]
    current = {str(Path(path).resolve()): sha256_file(path) for path in paths}
    recorded = {str(Path(path).resolve()): digest for path, digest in manifest['input_sha256'].items()}
    _require(set(recorded) == set(current) and all(recorded[path] == current[path] for path in recorded),
             'Background manifest input hashes differ')
    selected = {}
    for record in sorted(records.values(), key=lambda row: row.sequence_id):
        selected.setdefault(record.component, record.sequence_id)
    members = [(row['component'], row['sequence_id']) for row in manifest['backgrounds']]
    _require(members == sorted(selected.items()),
             'Background manifest does not contain the fixed component representatives')
    study_generation = data.study['generation']
    jobs = []
    for row in manifest['backgrounds']:
        record = records[row['sequence_id']]
        intervals = record.intervals()
        expected = {**study_generation, 'seed': stable_seed(study_generation['seed'], 'background', record.sequence_id),
                    'regions_1based': {region: [intervals[region][0] + 1, intervals[region][1]]
                                       for region in study_generation['regions_1based']}}
        _require(row['generation'] == expected, 'Background generation settings differ from study config')
        groups = generation_masks(row['generation'], record.sequence)
        _require(groups == row['masks'], 'Background masks differ from fixed manifest')
        jobs.append({'id': record.sequence_id, 'component': record.component, 'sequence': record.sequence,
                     'settings': row['generation'], 'groups': groups})
    kvp40 = manifest['kvp40']
    _require(kvp40['sequence_sha256'] == hashlib.sha256(data.target.sequence.encode()).hexdigest(),
             'Background manifest KVP40 sequence differs')
    _require(kvp40['generation'] == study_generation, 'KVP40 generation settings differ from study config')
    groups = generation_masks(kvp40['generation'], data.target.sequence)
    _require(groups == kvp40['masks'], 'KVP40 masks differ from fixed manifest')
    jobs.append({'id': config['kvp40_id'], 'component': None, 'sequence': data.target.sequence,
                 'settings': kvp40['generation'], 'groups': groups})
    _require(len(jobs) == config['expected_components'] + 1, 'Unexpected background count')
    return manifest, jobs


def _checkpoints(config, data):
    checkpoints, paths = {}, []
    reference = Path(config['reference_generation'])
    for seed in config['seeds']:
        summary_path = Path(config['training']) / f'random_seed{seed}' / 'training_summary.json'
        training = json.loads(summary_path.read_text())
        best = training['checkpoints']['best']
        _require(training['status'] == 'COMPLETED' and training['arm'] == 'deterministic' and
                 training['seed'] == seed and training['initialization'] == {'mode': 'random'} and
                 sha256_file(best['path']) == best['sha256'], 'Selected deterministic checkpoint differs')
        ref_identity = json.loads((reference / f'deterministic_random_seed{seed}_factorized' /
                                   config['kvp40_id'] / 'run_identity.json').read_text())
        _require(ref_identity['checkpoint_sha256'] == best['sha256'],
                 'Reference generation checkpoint differs from selected training checkpoint')
        checkpoints[seed] = {'path': best['path'], 'sha256': best['sha256'], 'step': best.get('step')}
        paths.extend([summary_path, Path(best['path'])])
    return checkpoints, paths


def _esm_hashes(data):
    esm_path = Path(data.sources['esm_model'])
    return {path.name: sha256_file(path) for path in sorted(esm_path.iterdir())
            if path.suffix in {'.json', '.safetensors'} or path.name == 'vocab.txt'}


def export_generation_probabilities(config_path, output, device='cuda'):
    config = load_yaml(config_path)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Probability output already contains files: {output}')
    data = PopulationData(config['sources'], config['study_config'], config['target'])
    manifest, jobs = _backgrounds(config, data)
    checkpoints, checkpoint_paths = _checkpoints(config, data)
    device = torch.device(device)
    paths = [config_path, config['study_config'], config['sources'], config['target'], config['backgrounds'],
             data.sources['population'], *data.sources['splits'].values(),
             *(Path(config['test_data']) / name for name in _TEST_FILES), *checkpoint_paths]
    model_names = ['esm', *[f'task_seed{seed}' for seed in config['seeds']]]
    identity = {
        'status': 'RUNNING', 'amino_acid_order': AA, 'model_order': model_names,
        'input_sha256': {str(path): sha256_file(path) for path in paths},
        'esm_files_sha256': _esm_hashes(data),
        'backgrounds_manifest_sha256': sha256_file(config['backgrounds']),
        'checkpoint_sha256': {str(seed): info['sha256'] for seed, info in checkpoints.items()},
        'code_sha256': {name: sha256_file(Path(__file__).with_name(name))
                        for name in ('head_generation.py', 'model.py', 'data.py', 'test_data.py')},
        'git_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'precision': 'bfloat16 forward, float32 export' if device.type == 'cuda' else 'float32',
        'definition': 'esm: 20AA log probabilities; task: raw float32 logits; masked generation positions under shared masked ESM features',
        'contexts': sum(len(job['groups']) for job in jobs), 'device': str(device),
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'identity.json', identity)
    encoder = FrozenEncoder(data.sources['esm_model'], device)
    models = {seed: build_model(load_checkpoint(info['path'], device='cpu'), device)
              for seed, info in checkpoints.items()}
    arrays = {name: [] for name in model_names}
    queries = []
    started = time.monotonic()
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                         enabled=device.type == 'cuda'):
        for job in jobs:
            groups = job['groups']
            h, valid, mask = encoder([job['sequence']] * len(groups),
                                     [group['positions'] for group in groups])
            h = h.to(device); valid = valid.to(device); mask = mask.to(device)
            esm = encoder.amino_acid_log_probs_from_features(h)
            labels = torch.zeros(len(groups), len(job['sequence']), dtype=torch.long, device=device)
            task_logp = {}
            for seed, model in models.items():
                context = model.encode_context(h, valid, mask)
                targets, _, _, _ = target_tensors(context, mask, labels)
                latent = model.deterministic_context(context, valid, mask)
                task_logp[seed] = model.decode(targets, latent.unsqueeze(0))[0].float()
            for index, group in enumerate(groups):
                positions = torch.tensor(group['positions'], dtype=torch.long, device=device)
                arrays['esm'].append(esm[index, positions].float().cpu().numpy())
                for seed in config['seeds']:
                    arrays[f'task_seed{seed}'].append(
                        task_logp[seed][index, :len(group['positions'])].cpu().numpy())
                queries.append({'background_id': job['id'], 'component': job['component'],
                                'group': group['id'], 'region': group['region'],
                                'mask_size': group['mask_size'], 'positions_0based': group['positions']})
            print(json.dumps({'background': job['id'], 'contexts': len(queries),
                              'seconds': time.monotonic() - started}), flush=True)
    for name in model_names:
        values = np.concatenate(arrays[name])
        _require(bool(np.isfinite(values).all()), f'Invalid exported values: {name}')
        if name == 'esm':
            _require(bool(np.allclose(np.exp(values).sum(-1), 1.0, atol=2e-6)),
                     f'Invalid exported probability normalization: {name}')
        arrays[name] = values
    boundaries = np.cumsum([0, *[len(query['positions_0based']) for query in queries]])
    np.savez_compressed(output / 'site_log_probs.npz', **arrays, boundaries=boundaries)
    write_json(output / 'queries.json', queries)
    identity.update({'status': 'COMPLETED', 'sites': int(boundaries[-1]),
                     'seconds': time.monotonic() - started,
                     'output_sha256': {name: sha256_file(output / name)
                                       for name in ('site_log_probs.npz', 'queries.json')}})
    write_json(output / 'identity.json', identity)
    return {'status': 'COMPLETED', 'contexts': len(queries), 'sites': int(boundaries[-1]), 'output': str(output)}


def _probability_export(config):
    probs_dir = Path(config['probabilities'])
    identity = json.loads((probs_dir / 'identity.json').read_text())
    _require(identity['status'] == 'COMPLETED', 'Probability export is not completed')
    for path, digest in identity['input_sha256'].items():
        _require(sha256_file(path) == digest, f'Probability export input changed: {path}')
    for name, digest in identity['output_sha256'].items():
        _require(sha256_file(probs_dir / name) == digest, f'Probability export output changed: {name}')
    arrays = dict(np.load(probs_dir / 'site_log_probs.npz'))
    queries = json.loads((probs_dir / 'queries.json').read_text())
    boundaries = arrays.pop('boundaries')
    index = {}
    for i, query in enumerate(queries):
        index[(query['background_id'], query['group'])] = slice(int(boundaries[i]), int(boundaries[i + 1]))
    return identity, arrays, index


def _reference_candidates(config, jobs):
    reference = Path(config['reference_generation'])
    expected = {}
    for seed in config['seeds']:
        run = reference / f'deterministic_random_seed{seed}_factorized'
        for job in jobs:
            with (run / job['id'] / 'candidates.csv').open(newline='') as handle:
                for row in csv.DictReader(handle):
                    expected[(seed, job['id'], row['group'], int(row['draw']))] = row['sequence_sha256']
    return expected


def generate_heads(config_path, output):
    config = load_yaml(config_path)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Generation output already contains files: {output}')
    data = PopulationData(config['sources'], config['study_config'], config['target'])
    manifest, jobs = _backgrounds(config, data)
    checkpoints, _ = _checkpoints(config, data)
    identity, arrays, index = _probability_export(config)
    alpha = float(config['alpha'])
    _require(0.0 <= alpha <= 1.0, 'Invalid mixture alpha')
    draws = int(config['draws_per_mask'])
    _require(all(int(job['settings']['draws_per_mask']) == draws for job in jobs),
             'Draws per mask differ from fixed backgrounds')
    reference = _reference_candidates(config, jobs)
    code_sha = {name: sha256_file(Path(__file__).with_name(name))
                for name in ('head_generation.py', 'model.py', 'data.py', 'test_data.py')}
    esm_hashes = _esm_hashes(data)
    attempts = 0
    parity_checked = 0
    started = time.monotonic()
    for seed in config['seeds']:
        for arm in ARMS:
            run_id = _run_id(arm, seed)
            for job in jobs:
                rows = []
                for group in job['groups']:
                    sl = index[(job['id'], group['id'])]
                    esm_logp = arrays['esm'][sl]
                    task_logits = arrays[f'task_seed{seed}'][sl].astype(np.float64)
                    if arm == 'esm':
                        logp = esm_logp
                    elif arm == 'task':
                        logp = task_logits
                    else:
                        shifted = task_logits - task_logits.max(-1, keepdims=True)
                        task_logp = shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))
                        logp = np.logaddexp(np.log1p(-alpha) + esm_logp, np.log(alpha) + task_logp)
                    uniform_seed = stable_seed(job['settings']['seed'], seed, group['id'], 'residues')
                    uniforms = np.random.default_rng(uniform_seed).random((draws, len(group['positions'])))
                    letters = sample_letters(np.broadcast_to(logp, (draws, *logp.shape)), uniforms,
                                             float(job['settings']['temperature']))
                    for draw in range(draws):
                        chars = list(job['sequence'])
                        for position, letter in zip(group['positions'], letters[draw]):
                            chars[position] = str(letter)
                        sequence = ''.join(chars)
                        digest = hashlib.sha256(sequence.encode()).hexdigest()
                        if arm == 'task':
                            parity_checked += 1
                            _require(reference[(seed, job['id'], group['id'], draw)] == digest,
                                     f'Task-arm parity failed: {seed} {job["id"]} {group["id"]} draw {draw}')
                        edits = [{'position': i + 1, 'from': a, 'to': b}
                                 for i, (a, b) in enumerate(zip(job['sequence'], sequence)) if a != b]
                        rows.append({
                            'candidate_id': f'{job["id"]}_{arm}_s{seed}_{group["id"]}_d{draw:02d}',
                            'arm': arm, 'seed': seed, 'group': group['id'], 'distribution': 'factorized',
                            'region': group['region'], 'mask_size': group['mask_size'], 'draw': draw,
                            'sequence': sequence, 'sequence_sha256': digest, 'Hamming': len(edits),
                            'edits': json.dumps(edits, ensure_ascii=False),
                            'z_codes': None, 'log_prior_z': None, 'prior_seed': None,
                            'uniform_seed': uniform_seed,
                        })
                run_dir = output / run_id / job['id']
                run_dir.mkdir(parents=True, exist_ok=True)
                write_json(run_dir / 'masks.json', job['groups'])
                write_json(run_dir / 'run_identity.json', {
                    'arm': arm, 'seed': seed, 'seed_role': 'uniform_replica' if arm == 'esm' else 'task_checkpoint',
                    'distribution': 'factorized', 'alpha': alpha if arm == 'mixture' else None,
                    'background_id': job['id'], 'background_component': job['component'],
                    'target_sha256': hashlib.sha256(job['sequence'].encode()).hexdigest(),
                    'generation': job['settings'], 'uniform_seed_definition':
                        'stable_seed(background generation seed, seed, group id, residues); identical to six-cell factorized runs',
                    'probabilities_identity_sha256': sha256_file(Path(config['probabilities']) / 'identity.json'),
                    'probabilities_output_sha256': identity['output_sha256'],
                    'checkpoint_sha256': checkpoints[seed]['sha256'] if arm != 'esm' else None,
                    'esm_files_sha256': esm_hashes, 'code_sha256': code_sha,
                    'precision': 'float32 esm log probabilities / task raw logits, float64 residue sampling; export bfloat16 forward',
                    'git_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                })
                with (run_dir / 'candidates.csv').open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader(); writer.writerows(rows)
                with (run_dir / 'candidates.fasta').open('w') as handle:
                    for row in rows:
                        handle.write(f'>{row["candidate_id"]}\n{row["sequence"]}\n')
                attempts += len(rows)
            print(json.dumps({'run': run_id, 'attempts': attempts,
                              'seconds': time.monotonic() - started}), flush=True)
    summary = {'status': 'COMPLETED', 'arms': list(ARMS), 'seeds': config['seeds'], 'alpha': alpha,
               'backgrounds': len(jobs), 'draws_per_mask': draws, 'attempts': attempts,
               'parity': {'reference': str(config['reference_generation']), 'checked': parity_checked,
                          'mismatches': 0,
                          'definition': 'task arm sequence SHA256 equals six-cell deterministic factorized candidates per draw'},
               'probabilities': str(config['probabilities']),
               'probabilities_identity_sha256': sha256_file(Path(config['probabilities']) / 'identity.json'),
               'backgrounds_manifest_sha256': sha256_file(config['backgrounds']),
               'seconds': time.monotonic() - started}
    write_json(output / 'batch_generation.json', summary)
    return summary


def _read_run(root, arm, seed, jobs, draws):
    rows_by_background = {}
    for job in jobs:
        path = root / _run_id(arm, seed) / job['id'] / 'candidates.csv'
        with path.open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        _require(len(rows) == len(job['groups']) * draws, f'Draw count differs: {path}')
        expected = {(group['id'], draw) for group in job['groups'] for draw in range(draws)}
        seen = set()
        for row in rows:
            key = row['group'], int(row['draw'])
            _require(key in expected and key not in seen, f'Unexpected/duplicate draw: {path}, {key}')
            _require(row['arm'] == arm and int(row['seed']) == seed and row['distribution'] == 'factorized',
                     f'Run identity differs: {path}, {key}')
            seen.add(key)
        _require(seen == expected, f'Missing draws: {path}')
        rows_by_background[job['id']] = rows
    return rows_by_background


def _composition(rows, masks):
    positions = {mask['id']: mask['positions'] for mask in masks}
    counts = Counter(row['sequence'][position] for row in rows for position in positions[row['group']])
    total = sum(counts.values())
    return {residue: counts.get(residue, 0) / total for residue in AA}


def _tv(left, right):
    return 0.5 * sum(abs(left[residue] - right[residue]) for residue in AA)


def compare_head_generation(config_path, output):
    config = load_yaml(config_path)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Comparison output already contains files: {output}')
    data = PopulationData(config['sources'], config['study_config'], config['target'])
    manifest, jobs = _backgrounds(config, data)
    root = Path(config['generation_root'])
    batch = json.loads((root / 'batch_generation.json').read_text())
    _require(batch['status'] == 'COMPLETED' and batch['parity']['mismatches'] == 0,
             'Generation batch is not completed with clean parity')
    draws = int(config['draws_per_mask'])
    seeds = config['seeds']
    raw = {(arm, seed): _read_run(root, arm, seed, jobs, draws) for arm in ARMS for seed in seeds}
    masks = {job['id']: job['groups'] for job in jobs}
    metrics = {}
    compositions = {}
    for arm in ARMS:
        for seed in seeds:
            for job in jobs:
                rows = raw[(arm, seed)][job['id']]
                aggregate = _site_pair_aggregate(rows, masks[job['id']])
                metrics[(arm, seed, job['id'])] = {
                    'mean_Hamming': float(np.mean([int(row['Hamming']) for row in rows])),
                    'unique_sequences': len({row['sequence_sha256'] for row in rows}),
                    **{key: aggregate[key] for key in ('mean_site_edit_rate', 'mean_site_entropy',
                                                       'mean_pair_edit_covariance')},
                }
                compositions[(arm, seed, job['id'])] = _composition(rows, masks[job['id']])
    pair_stats = {}
    for left, right in CONTRASTS:
        for seed in seeds:
            for job in jobs:
                lrows = {(row['group'], int(row['draw'])): row for row in raw[(left, seed)][job['id']]}
                rrows = {(row['group'], int(row['draw'])): row for row in raw[(right, seed)][job['id']]}
                _require(set(lrows) == set(rrows), 'Paired draw keys differ')
                identical = sum(lrows[key]['sequence_sha256'] == rrows[key]['sequence_sha256'] for key in lrows)
                pair_stats[(left, right, seed, job['id'])] = {
                    'sample_identity_fraction': identical / len(lrows),
                    'composition_tv': _tv(compositions[(left, seed, job['id'])],
                                          compositions[(right, seed, job['id'])]),
                }
    _, arrays, index = _probability_export(config)
    alpha = float(config['alpha'])
    prob_rows = []
    for seed in seeds:
        for job in jobs:
            tv_task, tv_esm, agree_task, agree_esm, sites = [], [], [], [], 0
            for group in job['groups']:
                sl = index[(job['id'], group['id'])]
                esm_p = np.exp(arrays['esm'][sl])
                task_logits = arrays[f'task_seed{seed}'][sl].astype(np.float64)
                shifted = task_logits - task_logits.max(-1, keepdims=True)
                task_p = np.exp(shifted) / np.exp(shifted).sum(-1, keepdims=True)
                mix_p = (1 - alpha) * esm_p + alpha * task_p
                tv_task.append(0.5 * np.abs(mix_p - task_p).sum(-1))
                tv_esm.append(0.5 * np.abs(mix_p - esm_p).sum(-1))
                agree_task.append(mix_p.argmax(-1) == task_p.argmax(-1))
                agree_esm.append(mix_p.argmax(-1) == esm_p.argmax(-1))
                sites += len(group['positions'])
            prob_rows.append({'seed': seed, 'background': job['id'], 'component': job['component'],
                              'sites': sites,
                              'tv_mixture_task': float(np.concatenate(tv_task).mean()),
                              'tv_mixture_esm': float(np.concatenate(tv_esm).mean()),
                              'top1_agreement_mixture_task': float(np.concatenate(agree_task).mean()),
                              'top1_agreement_mixture_esm': float(np.concatenate(agree_esm).mean())})
    held_out = [job for job in jobs if job['component'] is not None]
    kvp40 = next(job for job in jobs if job['component'] is None)
    reps, bootstrap_seed = int(config['uncertainty']['bootstrap_repeats']), int(config['uncertainty']['bootstrap_seed'])
    group_rows = []
    effects = {}
    for left, right in CONTRASTS:
        effects[f'{left}_minus_{right}'] = {}
        for metric in _DIFF_METRICS:
            per_seed, values = [], []
            for job in held_out:
                deltas = [metrics[(left, seed, job['id'])][metric] - metrics[(right, seed, job['id'])][metric]
                          for seed in seeds]
                per_seed.append(deltas)
                values.append(float(np.mean(deltas)))
                for seed, delta in zip(seeds, deltas):
                    group_rows.append({'contrast': f'{left}_minus_{right}', 'metric': metric,
                                       'component': job['component'], 'background': job['id'], 'seed': seed,
                                       'left': metrics[(left, seed, job['id'])][metric],
                                       'right': metrics[(right, seed, job['id'])][metric], 'difference': delta})
            effects[f'{left}_minus_{right}'][metric] = {
                **_bootstrap(values, reps, bootstrap_seed),
                'per_seed_mean': np.asarray(per_seed).mean(0).tolist(),
                'left_mean': float(np.mean([metrics[(left, seed, job['id'])][metric]
                                            for seed in seeds for job in held_out])),
                'right_mean': float(np.mean([metrics[(right, seed, job['id'])][metric]
                                             for seed in seeds for job in held_out])),
            }
        for metric in _PAIR_METRICS:
            per_seed, values = [], []
            for job in held_out:
                parts = [pair_stats[(left, right, seed, job['id'])][metric] for seed in seeds]
                per_seed.append(parts)
                values.append(float(np.mean(parts)))
                for seed, value in zip(seeds, parts):
                    group_rows.append({'contrast': f'{left}_minus_{right}', 'metric': metric,
                                       'component': job['component'], 'background': job['id'], 'seed': seed,
                                       'left': None, 'right': None, 'difference': value})
            effects[f'{left}_minus_{right}'][metric] = {
                **_bootstrap(values, reps, bootstrap_seed),
                'per_seed_mean': np.asarray(per_seed).mean(0).tolist(),
            }
    kvp40_summary = {}
    for left, right in CONTRASTS:
        kvp40_summary[f'{left}_minus_{right}'] = {
            metric: float(np.mean([metrics[(left, seed, kvp40['id'])][metric] -
                                   metrics[(right, seed, kvp40['id'])][metric] for seed in seeds]))
            for metric in _DIFF_METRICS}
        kvp40_summary[f'{left}_minus_{right}'].update({
            metric: float(np.mean([pair_stats[(left, right, seed, kvp40['id'])][metric] for seed in seeds]))
            for metric in _PAIR_METRICS})
    arm_levels = {}
    for arm in ARMS:
        arm_levels[arm] = {
            metric: float(np.mean([metrics[(arm, seed, job['id'])][metric]
                                   for seed in seeds for job in held_out]))
            for metric in ('mean_Hamming', 'unique_sequences', 'mean_site_edit_rate', 'mean_site_entropy')}
    output.mkdir(parents=True, exist_ok=True)
    fieldnames = ['contrast', 'metric', 'component', 'background', 'seed', 'left', 'right', 'difference']
    with (output / 'group_scores.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(group_rows)
    with (output / 'probability_diagnostics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prob_rows[0]))
        writer.writeheader(); writer.writerows(prob_rows)
    summary = {
        'status': 'COMPLETED', 'purpose': config['purpose'], 'alpha': alpha, 'seeds': seeds,
        'backgrounds': len(jobs), 'held_out_components': len(held_out), 'draws_per_mask': draws,
        'attempts': batch['attempts'], 'parity': batch['parity'],
        'generation_batch_sha256': sha256_file(root / 'batch_generation.json'),
        'probabilities_identity_sha256': sha256_file(Path(config['probabilities']) / 'identity.json'),
        'backgrounds_manifest_sha256': sha256_file(config['backgrounds']),
        'input_sha256': {str(path): sha256_file(path) for path in
                         [config_path, config['study_config'], config['sources'], config['target'],
                          config['backgrounds'], root / 'batch_generation.json']},
        'code_sha256': {name: sha256_file(Path(__file__).with_name(name))
                        for name in ('head_generation.py', 'generation_comparison.py', 'evaluate.py', 'data.py')},
        'git_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'bootstrap': {'repeats': reps, 'seed': bootstrap_seed, 'unit': 'held-out component, seed-averaged'},
        'definitions': {
            'mean_Hamming': 'mean edits per draw relative to the background sequence',
            'unique_sequences': 'distinct full-sequence SHA256 among 384 draws per background and seed',
            'mean_site_edit_rate': 'mean over masked sites of the fraction of draws editing that site',
            'mean_site_entropy': 'mean over masked sites of the entropy of sampled residues across draws',
            'mean_pair_edit_covariance': 'mean covariance of site-edit indicators across draws within masks',
            'sample_identity_fraction': 'fraction of paired draws (same background, mask, seed, uniform) with identical sequences',
            'composition_tv': 'total variation distance between sampled masked-residue compositions of the two arms',
            'probability_diagnostics': 'site-level mixture vs head total variation and top-1 agreement from exported probabilities',
        },
        'arm_levels_held_out': arm_levels,
        'effects': effects, 'kvp40': kvp40_summary,
        'probability_diagnostics_mean': {
            key: float(np.mean([row[key] for row in prob_rows if row['component'] is not None]))
            for key in ('tv_mixture_task', 'tv_mixture_esm', 'top1_agreement_mixture_task', 'top1_agreement_mixture_esm')},
        'limits': [
            'Exploratory comparison designed after the six-cell and prediction-head results; not a pre-registered primary endpoint.',
            'Held-out backgrounds have prior evaluation history; one representative per component does not describe within-component variation.',
            'The fixed alpha was fitted on validation for prediction, not for generation; no generation-level fitting was performed.',
            'KVP40 is a single application background and is reported separately, not pooled into component intervals.',
            'Same-uniform pairing reduces sampling variance but does not create independent biological replicates.',
            'Sequence proxies do not establish enzyme activity, net accumulation, or design advantage.',
        ],
    }
    write_json(output / 'summary.json', summary)
    return {'status': 'COMPLETED', 'output': str(output),
            'contrasts': len(effects), 'group_rows': len(group_rows)}