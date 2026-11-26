"""Iterative epistasis-aware multi-site decoding, partner-domain specificity, and KVP40 pocket yield."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .data import AA, PopulationData, load_yaml, mask_panels, sha256_file, stable_seed, write_json
from .evaluate import _bootstrap
from .family_profile import (
    DEFAULT_HMMALIGN,
    align_masked_queries_to_hmm,
    compute_visible_identities,
    score_local_profile_sites,
)
from .fragment_comparison import _require
from .model import FrozenEncoder, build_model, load_checkpoint, sample_letters, target_tensors
from .residual_adapter import forward_head_target_logits, load_head_checkpoint
from .test_data import load_recovered_test

AA_TO_IDX = {ch: i for i, ch in enumerate(AA)}


@torch.no_grad()
def _score_step_batch(sequences, positions_list, encoder, device, mode, head_model=None, alpha=0.5):
    """Return list of (m_i, 20) float64 log-prob arrays for a batch of (seq, positions) pairs."""
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        context, valid, mask = encoder(sequences, positions_list)
        esm_logp = encoder.amino_acid_log_probs_from_features(context)
        context = context.to(device)
        esm_logp = esm_logp.to(device)
        valid = valid.to(device)
        mask = mask.to(device)
        width = context.shape[1]
        dummy_labels = torch.zeros(len(sequences), width, dtype=torch.long, device=device)

        _, _, use, indices = target_tensors(context, mask, dummy_labels)
        esm_t = esm_logp.float().gather(1, indices[..., None].expand(-1, -1, 20))

        if mode == 'esm':
            final_lp = esm_t
        elif mode == 'residual':
            logits, _ = head_model.forward_target_logits(context, esm_logp, valid, mask, indices)
            final_lp = logits.float().log_softmax(-1)
        elif mode in ('deterministic', 'mixture'):
            hidden = head_model.encode_context(context, valid, mask)
            targets, _, _, _ = target_tensors(hidden, mask, dummy_labels)
            latent = head_model.deterministic_context(hidden, valid, mask)
            task_lp = head_model.decode(targets, latent.unsqueeze(0))[0].float().log_softmax(-1)
            if mode == 'deterministic':
                final_lp = task_lp
            else:
                final_lp = torch.logaddexp(math.log(1.0 - alpha) + esm_t, math.log(alpha) + task_lp)
        else:
            raise ValueError(f'Unsupported scoring mode: {mode}')

    out = []
    for i, pos in enumerate(positions_list):
        m = len(pos)
        out.append(final_lp[i, :m].float().cpu().numpy().astype(np.float64))
    return out


def iterative_unmask_generate(sequence, positions_0based, draws, temperature, seed,
                              score_batch_fn, batch_size=16):
    """Order-agnostic confidence-ordered iterative unmasking (exact chain-rule sequential sampling).

    At each step, chooses the remaining masked site with minimum predictive Shannon entropy,
    samples an amino acid at the given temperature, writes it into the visible sequence, and
    re-conditions the remaining masked positions on the updated sequence.
    """
    positions = sorted(int(p) for p in positions_0based)
    _require(len(positions) >= 1 and len(set(positions)) == len(positions), 'Invalid mask positions')
    rng = np.random.default_rng(seed)
    curr_seqs = [list(sequence) for _ in range(draws)]
    rem_pos = [list(positions) for _ in range(draws)]
    chain_logp = np.zeros(draws, dtype=np.float64)
    unmask_orders = [[] for _ in range(draws)]

    for _step in range(len(positions)):
        step_lps = []
        for start in range(0, draws, batch_size):
            b_seqs = [''.join(s) for s in curr_seqs[start:start + batch_size]]
            b_pos = rem_pos[start:start + batch_size]
            step_lps.extend(score_batch_fn(b_seqs, b_pos))
        for i in range(draws):
            lp = step_lps[i]  # (rem_len, 20)
            p = np.exp(lp)
            entropy = -(p * lp).sum(axis=-1)
            # Pick lowest-entropy site deterministically (tie-break by position order)
            pick_idx = int(np.argmin(entropy))
            site = rem_pos[i].pop(pick_idx)
            site_lp = lp[pick_idx]
            u = rng.random()
            letter = str(sample_letters(site_lp[None, :], np.asarray([u]), temperature=temperature)[0])
            curr_seqs[i][site] = letter
            chain_logp[i] += float(site_lp[AA_TO_IDX[letter]])
            unmask_orders[i].append(site)

    results = []
    for i in range(draws):
        cand = ''.join(curr_seqs[i])
        edits = [{'position': p + 1, 'from': sequence[p], 'to': cand[p]}
                 for p in range(len(sequence)) if sequence[p] != cand[p]]
        _require({e['position'] - 1 for e in edits} <= set(positions), 'Iterative edit outside mask')
        results.append({
            'draw': i, 'sequence': cand,
            'sequence_sha256': hashlib.sha256(cand.encode()).hexdigest(),
            'Hamming': len(edits), 'edits': edits,
            'chain_log_prob': float(chain_logp[i]),
            'chain_nll_per_residue': float(-chain_logp[i] / len(positions)),
        })
    return results


def evaluate_chain_rule_joint_nll(sequence, positions_0based, score_batch_fn):
    """Exact properly-normalized multi-site joint NLL under entropy-ordered sequential unmasking.

    Zero target leakage: unmasking order depends ONLY on predictive entropy given currently visible
    residues; the true amino acid at the chosen site is revealed ONLY AFTER scoring its log-prob.
    """
    positions = sorted(int(p) for p in positions_0based)
    rem = list(positions)
    # Mask state is carried via rem: positions inside rem are masked when passed to score_batch_fn,
    # whereas positions removed from rem already contain their true residues from `sequence`!
    total_lp = 0.0
    oneshot_lp = None
    for step_idx in range(len(positions)):
        lp = score_batch_fn([sequence], [rem])[0]  # (len(rem), 20)
        if step_idx == 0:
            oneshot_lp = sum(float(lp[j, AA_TO_IDX[sequence[pos]]]) for j, pos in enumerate(rem))
        p = np.exp(lp)
        entropy = -(p * lp).sum(axis=-1)
        pick_idx = int(np.argmin(entropy))
        site = rem.pop(pick_idx)
        total_lp += float(lp[pick_idx, AA_TO_IDX[sequence[site]]])
    m = len(positions)
    return {
        'oneshot_nll_per_residue': float(-oneshot_lp / m),
        'chain_joint_nll_per_residue': float(-total_lp / m),
        'epistasis_gain_nll': float((-total_lp + oneshot_lp) / m),  # negative = chain joint improves over one-shot
    }


def run_partner_domain_specificity(config_path, output, device=None):
    """Test whether visible cognate Nudix vs cross-component shuffled Nudix alters NMNAT NLL."""
    config = load_yaml(config_path)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Partner specificity output already contains files: {output}')
    output.mkdir(parents=True, exist_ok=True)

    data = PopulationData(config['sources'], config['study'], config['target'])
    records = load_recovered_test(data, config['test_data'])
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    encoder = FrozenEncoder(data.sources['esm_model'], device=device)
    mask_seed = int(data.study['training']['mask_seed'])

    # Deterministic cross-component Nudix swap for every test protein (same length slice or direct Nudix swap)
    # Swap each protein's Nudix domain (nudix_from..nudix_to) with a protein from a DIFFERENT component
    # chosen to have closest Nudix length so sequence length distortion is minimized.
    rng = np.random.default_rng(int(config.get('shuffle_seed', 20261126)))
    ordered = sorted(records, key=lambda r: r.sequence_id)
    swapped_seqs = {}
    swap_log = []
    for rec in ordered:
        n_lo, n_hi = rec.nudix_from - 1, rec.nudix_to
        n_len = n_hi - n_lo
        candidates = [c for c in ordered if c.component != rec.component]
        # Prefer candidates within +-5 aa of Nudix length
        close = [c for c in candidates if abs((c.nudix_to - c.nudix_from + 1) - n_len) <= 5]
        pool = close if close else candidates
        donor = pool[int(rng.integers(0, len(pool)))]
        donor_nudix = donor.sequence[donor.nudix_from - 1:donor.nudix_to]
        # Build swapped sequence preserving NMNAT coordinates exactly (NMNAT is N-terminal!)
        swapped = rec.sequence[:n_lo] + donor_nudix + rec.sequence[n_hi:]
        _require(swapped[rec.nmnat_from - 1:rec.nmnat_to] == rec.sequence[rec.nmnat_from - 1:rec.nmnat_to],
                 'NMNAT sequence altered during Nudix swap')
        swapped_seqs[rec.sequence_id] = swapped
        swap_log.append({'sequence_id': rec.sequence_id, 'component': rec.component,
                         'donor_id': donor.sequence_id, 'donor_component': donor.component,
                         'orig_nudix_len': n_len, 'donor_nudix_len': len(donor_nudix)})

    # Build NMNAT-only queries on all 231 test proteins (6 NMNAT panels per protein = 1,386 queries)
    queries = []
    for rec in ordered:
        for panel in mask_panels(rec, mask_seed):
            if panel['region'] == 'NMNAT':
                queries.append({'record': rec, 'panel': panel})

    # Load heads: ESM, 3 deterministic scratch seeds, 3 residual seeds
    seeds = [int(s) for s in config['seeds']]
    det_models = {}
    res_models = {}
    for s in seeds:
        d_sum = json.loads((Path(config['deterministic_training']) / f'random_seed{s}' / 'training_summary.json').read_text())
        det_models[s] = build_model(load_checkpoint(d_sum['checkpoints']['best']['path'], 'cpu'), device)
        r_sum = json.loads((Path(config['residual_training']) / f'residual_seed{s}' / 'training_summary.json').read_text())
        res_models[s], _ = load_head_checkpoint(r_sum['checkpoints']['best']['path'], device)

    def _eval_condition(use_swapped):
        scores = defaultdict(list)
        for start in range(0, len(queries), 8):
            batch = queries[start:start + 8]
            seqs = [swapped_seqs[q['record'].sequence_id] if use_swapped else q['record'].sequence for q in batch]
            pos_list = [q['panel']['positions'] for q in batch]
            # Shared ESM forward
            esm_lps = _score_step_batch(seqs, pos_list, encoder, device, 'esm')
            for bi, q in enumerate(batch):
                orig = q['record'].sequence
                ps = pos_list[bi]
                lbls = [AA_TO_IDX[orig[p]] for p in ps]
                scores['esm'].append(float(-np.mean([esm_lps[bi][j, lbls[j]] for j in range(len(ps))])))
            for s in seeds:
                det_lps = _score_step_batch(seqs, pos_list, encoder, device, 'deterministic', det_models[s])
                mix_lps = _score_step_batch(seqs, pos_list, encoder, device, 'mixture', det_models[s], alpha=0.5)
                res_lps = _score_step_batch(seqs, pos_list, encoder, device, 'residual', res_models[s])
                for bi, q in enumerate(batch):
                    orig = q['record'].sequence
                    ps = pos_list[bi]
                    lbls = [AA_TO_IDX[orig[p]] for p in ps]
                    scores[f'deterministic_{s}'].append(float(-np.mean([det_lps[bi][j, lbls[j]] for j in range(len(ps))])))
                    scores[f'mixture_{s}'].append(float(-np.mean([mix_lps[bi][j, lbls[j]] for j in range(len(ps))])))
                    scores[f'residual_{s}'].append(float(-np.mean([res_lps[bi][j, lbls[j]] for j in range(len(ps))])))
        return {k: np.asarray(v, dtype=np.float64) for k, v in scores.items()}

    cognate = _eval_condition(False)
    shuffled = _eval_condition(True)

    groups = sorted({q['record'].component for q in queries})
    boot_repeats = int(config.get('bootstrap_repeats', 2000))
    boot_seed = int(config.get('bootstrap_seed', 20261126))

    def _comp_mean(arr):
        return np.asarray([np.mean([arr[i] for i, q in enumerate(queries) if q['record'].component == g]) for g in groups])

    arm_summary = {}
    for arm in ('esm', 'deterministic', 'mixture', 'residual'):
        if arm == 'esm':
            c_g = _comp_mean(cognate['esm'])
            s_g = _comp_mean(shuffled['esm'])
        else:
            c_g = np.mean([_comp_mean(cognate[f'{arm}_{s}']) for s in seeds], axis=0)
            s_g = np.mean([_comp_mean(shuffled[f'{arm}_{s}']) for s in seeds], axis=0)
        # Positive (shuffled - cognate) means real cognate Nudix partner improves NMNAT prediction!
        delta = s_g - c_g
        arm_summary[arm] = {
            'cognate_mean_nll': float(c_g.mean()),
            'shuffled_mean_nll': float(s_g.mean()),
            'shuffled_minus_cognate': _bootstrap(delta, boot_repeats, boot_seed),
            'components_helped_by_cognate': int((delta > 0).sum()),
            'total_components': len(groups),
        }

    result = {'status': 'COMPLETED', 'n_proteins': len(ordered), 'n_components': len(groups),
              'n_nmnat_queries': len(queries), 'arms': arm_summary,
              'code_sha256': sha256_file(Path(__file__))}
    write_json(output / 'summary.json', result)
    write_json(output / 'swap_manifest.json', swap_log)

    lines = ['# 双功能酶伙伴域协同特异性检验（真实 Nudix vs 跨组置换 Nudix → NMNAT 预测）', '',
             '差值为 `NLL(Shuffled Nudix) − NLL(Cognate Nudix)`，正值说明真实伙伴 Nudix 域提供了有助于 NMNAT 预测的跨结构域协同信息。', '',
             '| 模型 | Cognate NMNAT NLL | Shuffled NMNAT NLL | Shuffled − Cognate [95% 组区间] | 受益组数 / 44 |',
             '|---|---:|---:|---|---:|']
    for arm, info in arm_summary.items():
        d = info['shuffled_minus_cognate']
        lines.append(f'| {arm} | {info["cognate_mean_nll"]:.5f} | {info["shuffled_mean_nll"]:.5f} | '
                     f'{d["mean"]:+.5f} [{d["ci95"][0]:+.5f}, {d["ci95"][1]:+.5f}] | '
                     f'{info["components_helped_by_cognate"]} / {info["total_components"]} |')
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'status': 'COMPLETED', 'output': str(output)}


def _make_dynamic_profile_esm_scorer(base_sequence, nmnat_slice, initial_positions_0based,
                                     profile_dir, encoder, device, tau, lam, gate_a, gate_b,
                                     hmmalign_bin=DEFAULT_HMMALIGN):
    """Build a zero-leakage dynamic scorer combining frozen ESM-2 with visible-identity-gated local profile.

    Maps the initial masked background ONCE (with all masked positions replaced by 'X' -> zero target leakage),
    and on every iterative step updates visible match-column residues for any newly unmasked positions,
    recomputing visible-only identities and local clade weights dynamically in milliseconds!
    """
    lo, hi = nmnat_slice
    npz = np.load(Path(profile_dir) / 'NMNAT_profile.npz', allow_pickle=False)
    train_matrix = npz['train_matrix']
    train_weights = npz['train_weights']
    col_counts = npz['col_counts']
    bg_probs = npz['bg_probs']
    n_cols = int(train_matrix.shape[1])
    local_init = [p - lo for p in initial_positions_0based]
    base_qm, base_sc = align_masked_queries_to_hmm(
        [{'query_id': 'bg', 'sequence': base_sequence[lo:hi], 'local_positions_0based': local_init}],
        Path(profile_dir) / 'NMNAT.hmm', n_cols, hmmalign_bin=hmmalign_bin)
    pos_to_col = {p: int(c) for p, c in zip(initial_positions_0based, base_sc[0])}

    def _scorer(sequences, positions_list):
        esm_lps = _score_step_batch(sequences, positions_list, encoder, device, 'esm')
        # Build updated visible match rows for each trajectory in batch
        q_mat = np.repeat(base_qm, len(sequences), axis=0)
        site_cols_list = []
        for bi, (seq, rem_pos) in enumerate(zip(sequences, positions_list)):
            rem_set = set(rem_pos)
            # Any initially masked site that is NO LONGER in rem_set is now visible!
            for p, col in pos_to_col.items():
                if col >= 0 and p not in rem_set:
                    q_mat[bi, col] = AA_TO_IDX[seq[p]]
            site_cols_list.append(np.asarray([pos_to_col[p] for p in rem_pos], dtype=np.int32))
        ids, qual, max_vid, _ = compute_visible_identities(q_mat, train_matrix)
        pl_flat, _ = score_local_profile_sites(train_matrix, train_weights, col_counts, bg_probs,
                                               site_cols_list, ids, qual, tau=tau, pseudocount=lam)
        out = []
        offset = 0
        for bi, rem_pos in enumerate(positions_list):
            m = len(rem_pos)
            pl = pl_flat[offset:offset + m].astype(np.float64)
            offset += m
            alpha = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, gate_a * float(max_vid[bi]) + gate_b))))
            mixed = np.logaddexp(math.log(max(1e-12, 1.0 - alpha)) + esm_lps[bi],
                                 math.log(max(1e-12, alpha)) + pl)
            out.append(mixed)
        return out

    return _scorer


def run_iterative_natv_benchmark(config_path, output, device=None):
    """Run (A) exact chain-rule epistasis NLL on 44 held-out NatV representatives, and
    (B) KVP40 active-site second-shell iterative vs one-shot generation + flank PLL + Boltz-2 ATP+NMN yield.
    """
    config = load_yaml(config_path)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Iterative design output already contains files: {output}')
    output.mkdir(parents=True, exist_ok=True)

    data = PopulationData(config['sources'], config['study'], config['target'])
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    encoder = FrozenEncoder(data.sources['esm_model'], device=device)

    seed = int(config.get('primary_seed', 9201))
    d_sum = json.loads((Path(config['deterministic_training']) / f'random_seed{seed}' / 'training_summary.json').read_text())
    det_model = build_model(load_checkpoint(d_sum['checkpoints']['best']['path'], 'cpu'), device)
    r_sum = json.loads((Path(config['residual_training']) / f'residual_seed{seed}' / 'training_summary.json').read_text())
    res_model, _ = load_head_checkpoint(r_sum['checkpoints']['best']['path'], device)

    # Load frozen Phase 1 profile hyperparameters (fitted strictly on validation!)
    prof_fit = json.loads((Path(config['profile_evaluation_dir']) / 'fitted_profile.json').read_text())['full_fit']['single']
    prof_tau = float(prof_fit['all_panels']['profile_local_tau'])
    prof_lam = float(prof_fit['all_panels']['profile_local_lambda'])
    gate_a = float(prof_fit['gate_esm_profile_local']['a'])
    gate_b = float(prof_fit['gate_esm_profile_local']['b'])
    profile_dir = Path(config['profile_dir'])
    hmmalign = config.get('tools', {}).get('hmmalign', DEFAULT_HMMALIGN)

    static_scorers = {
        'esm': lambda seqs, pos: _score_step_batch(seqs, pos, encoder, device, 'esm'),
        'mixture_50_50': lambda seqs, pos: _score_step_batch(seqs, pos, encoder, device, 'mixture', det_model, alpha=0.5),
        'residual': lambda seqs, pos: _score_step_batch(seqs, pos, encoder, device, 'residual', res_model),
    }

    # --- Part A: Exact Chain-Rule Multi-Site Epistasis NLL on 44 held-out component representatives ---
    bg_manifest = json.loads(Path(config['backgrounds']).read_text())
    test_records = {r.sequence_id: r for r in load_recovered_test(data, config['test_data'])}
    chain_rows = []
    all_arm_names = ['esm', 'mixture_50_50', 'residual', 'gated_esm_profile']
    for row in bg_manifest['backgrounds']:
        rec = test_records[row['sequence_id']]
        masks = [m for m in row['masks'] if m['mask_size'] in (8, 16)]
        for m in masks:
            dyn_fn = _make_dynamic_profile_esm_scorer(
                rec.sequence, (rec.nmnat_from - 1, rec.nmnat_to), m['positions'],
                profile_dir, encoder, device, prof_tau, prof_lam, gate_a, gate_b, hmmalign)
            arm_fns = {**static_scorers, 'gated_esm_profile': dyn_fn}
            for arm_name, fn in arm_fns.items():
                res = evaluate_chain_rule_joint_nll(rec.sequence, m['positions'], fn)
                chain_rows.append({'sequence_id': rec.sequence_id, 'component': rec.component,
                                   'mask_id': m['id'], 'mask_size': m['mask_size'],
                                   'arm': arm_name, **res})

    boot_repeats = int(config.get('bootstrap_repeats', 2000))
    boot_seed = int(config.get('bootstrap_seed', 20261126))
    groups = sorted({r['component'] for r in chain_rows})
    chain_summary = {}
    for arm_name in all_arm_names:
        arm_r = [r for r in chain_rows if r['arm'] == arm_name]
        c_one = np.asarray([np.mean([r['oneshot_nll_per_residue'] for r in arm_r if r['component'] == g]) for g in groups])
        c_chn = np.asarray([np.mean([r['chain_joint_nll_per_residue'] for r in arm_r if r['component'] == g]) for g in groups])
        c_gain = c_chn - c_one
        chain_summary[arm_name] = {
            'oneshot_nll': float(c_one.mean()),
            'chain_joint_nll': float(c_chn.mean()),
            'chain_minus_oneshot': _bootstrap(c_gain, boot_repeats, boot_seed),
            'components_improved': int((c_gain < 0).sum()),
            'total_components': len(groups),
        }
    for left, right in (('gated_esm_profile', 'esm'), ('gated_esm_profile', 'mixture_50_50'),
                        ('gated_esm_profile', 'residual'), ('residual', 'esm'), ('residual', 'mixture_50_50')):
        l_g = np.asarray([np.mean([r['chain_joint_nll_per_residue'] for r in chain_rows if r['arm'] == left and r['component'] == g]) for g in groups])
        r_g = np.asarray([np.mean([r['chain_joint_nll_per_residue'] for r in chain_rows if r['arm'] == right and r['component'] == g]) for g in groups])
        chain_summary[f'chain_{left}_minus_{right}'] = _bootstrap(l_g - r_g, boot_repeats, boot_seed)

    with (output / 'chain_epistasis_nll.csv').open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=list(chain_rows[0]))
        w.writeheader()
        w.writerows(chain_rows)

    # --- Part B: KVP40 NMNAT Active-Site Second-Shell Targeted Redesign ---
    shell_1based = [int(p) for p in config['kvp40_second_shell_1based']]
    anchors = set(data.target.anchors['NMNAT'])
    _require(not (set(shell_1based) & anchors), 'Design shell must not include conserved catalytic anchors')
    shell_0based = [p - 1 for p in shell_1based]
    wt_seq = data.target.sequence
    draws = int(config.get('kvp40_draws', 64))
    temp = float(config.get('kvp40_temperature', 0.8))

    kvp_dyn_fn = _make_dynamic_profile_esm_scorer(
        wt_seq, (data.target.seed_domains['NMNAT'][0] - 1, data.target.seed_domains['NMNAT'][1]),
        shell_0based, profile_dir, encoder, device, prof_tau, prof_lam, gate_a, gate_b, hmmalign)
    kvp_scorers = {**static_scorers, 'gated_esm_profile': kvp_dyn_fn}

    design_pools = {}
    for arm_name, fn in kvp_scorers.items():
        os_lp = fn([wt_seq], [shell_0based])[0]
        rng_os = np.random.default_rng(stable_seed(seed, 'kvp40_oneshot', arm_name))
        u = rng_os.random((draws, len(shell_0based)))
        letters = sample_letters(np.broadcast_to(os_lp, (draws, *os_lp.shape)), u, temperature=temp)
        os_cands = []
        for d in range(draws):
            chars = list(wt_seq)
            for p, ch in zip(shell_0based, letters[d]):
                chars[p] = str(ch)
            cand = ''.join(chars)
            edits = [{'position': p + 1, 'from': wt_seq[p], 'to': cand[p]} for p in range(len(wt_seq)) if wt_seq[p] != cand[p]]
            os_cands.append({'draw': d, 'sequence': cand, 'sequence_sha256': hashlib.sha256(cand.encode()).hexdigest(),
                             'Hamming': len(edits), 'edits': edits})
        design_pools[f'oneshot_{arm_name}'] = os_cands

        it_cands = iterative_unmask_generate(
            wt_seq, shell_0based, draws=draws, temperature=temp,
            seed=stable_seed(seed, 'kvp40_iterative', arm_name), score_batch_fn=fn)
        design_pools[f'iterative_{arm_name}'] = it_cands

    # Score flank pseudo-log-likelihood retention (20 conserved pocket-flanking residues OUTSIDE the mask,
    # including H14, H17, T135, R138!) using frozen ESM-2 to measure whether generated multi-edits perturb
    # the active-site sequence compatibility!
    flank_1based = [int(p) for p in config['kvp40_flank_probe_1based']]
    _require(not (set(flank_1based) & set(shell_1based)), 'Flank probes must be disjoint from designed shell')
    flank_0based = [p - 1 for p in flank_1based]

    @torch.no_grad()
    def _flank_pll(seqs):
        # Single-site masked pseudo-log-likelihood averaged over the flank_0based probe sites
        scores = np.zeros(len(seqs), dtype=np.float64)
        for p in flank_0based:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                for start in range(0, len(seqs), 16):
                    sub = seqs[start:start + 16]
                    lp, _, _ = encoder.amino_acid_log_probs(sub, [[p]] * len(sub))
                    for bi, s in enumerate(sub):
                        scores[start + bi] += float(lp[bi, p, AA_TO_IDX[s[p]]].item())
        return scores / len(flank_0based)

    wt_flank = float(_flank_pll([wt_seq])[0])
    # Score exact iterative chain-rule NLL under ESM-2 and Residual for all pools + compute pairwise AA covariation!
    pool_summaries = {}
    all_cand_rows = []
    for pool_name, cands in design_pools.items():
        seqs = [c['sequence'] for c in cands]
        flank_vals = _flank_pll(seqs)
        delta_flank = flank_vals - wt_flank
        hammings = np.asarray([c['Hamming'] for c in cands], dtype=np.float64)
        uniq = len({c['sequence_sha256'] for c in cands})
        # Site entropy & pairwise mutual information across generated pool (captures AA-level epistasis!)
        site_ents = []
        pair_mis = []
        for idx_i, pi in enumerate(shell_0based):
            ci = Counter(s[pi] for s in seqs)
            pi_arr = np.asarray(list(ci.values()), dtype=np.float64) / len(seqs)
            site_ents.append(float(-(pi_arr * np.log(pi_arr)).sum()))
            for idx_j in range(idx_i + 1, len(shell_0based)):
                pj = shell_0based[idx_j]
                cj = Counter(s[pj] for s in seqs)
                cij = Counter((s[pi], s[pj]) for s in seqs)
                mi = 0.0
                for (a, b), cnt in cij.items():
                    pab = cnt / len(seqs)
                    pa = ci[a] / len(seqs)
                    pb = cj[b] / len(seqs)
                    mi += pab * math.log(pab / (pa * pb))
                pair_mis.append(mi)
        pool_summaries[pool_name] = {
            'draws': len(cands), 'unique_sequences': uniq,
            'mean_Hamming': float(hammings.mean()), 'median_Hamming': float(np.median(hammings)),
            'mean_flank_pll': float(flank_vals.mean()),
            'mean_delta_flank_pll': float(delta_flank.mean()),
            'frac_flank_preserved_gt_minus0_05': float(np.mean(delta_flank >= -0.05)),
            'mean_site_entropy': float(np.mean(site_ents)),
            'mean_pair_aa_mi': float(np.mean(pair_mis)),
        }
        for c, fv, dfv in zip(cands, flank_vals, delta_flank):
            all_cand_rows.append({
                'pool': pool_name, 'draw': c['draw'], 'sequence_sha256': c['sequence_sha256'],
                'Hamming': c['Hamming'], 'flank_pll': float(fv), 'delta_flank_pll': float(dfv),
                'edits': ';'.join(f'{e["from"]}{e["position"]}{e["to"]}' for e in c['edits']),
                'sequence': c['sequence'],
            })

    with (output / 'kvp40_shell_candidates.csv').open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=list(all_cand_rows[0]))
        w.writeheader()
        w.writerows(all_cand_rows)

    summary = {
        'status': 'COMPLETED', 'seed': seed,
        'chain_epistasis_44_components': chain_summary,
        'kvp40_second_shell_1based': shell_1based,
        'kvp40_flank_probe_1based': flank_1based,
        'wt_flank_pll': wt_flank,
        'kvp40_pools': pool_summaries,
        'code_sha256': sha256_file(Path(__file__)),
    }
    write_json(output / 'summary.json', summary)

    lines = ['# NatV 迭代式多位点上位生成与 KVP40 活性口袋二层壳层重设计报告', '',
             '## 1. 44 个保留集天然组分代表上的精确链式多位点联合 NLL（8/16 位点 NMNAT 掩码）', '',
             '| 模型 | 一次性因子化 NLL | 迭代链式联合 NLL | 链式 − 一次性（上位增益） [95% 组区间] | 改善组数 / 44 |',
             '|---|---:|---:|---|---:|']
    for arm in ('esm', 'mixture_50_50', 'residual', 'gated_esm_profile'):
        cs = chain_summary[arm]
        d = cs['chain_minus_oneshot']
        lines.append(f'| {arm} | {cs["oneshot_nll"]:.5f} | {cs["chain_joint_nll"]:.5f} | '
                     f'{d["mean"]:+.5f} [{d["ci95"][0]:+.5f}, {d["ci95"][1]:+.5f}] | '
                     f'{cs["components_improved"]} / {cs["total_components"]} |')
    lines.extend(['', '## 2. KVP40 NMNAT 二层壳层 12 位点重设计池（保留 H14/H17/T135/R138 不变）', '',
                  f'WT 口袋侧翼 20 位点基准 PLL = `{wt_flank:.4f}`', '',
                  '| 生成策略 | 唯一数 / 64 | 平均突变数 | ΔFlank PLL | 侧翼保持率 (Δ≥−0.05) | 平均位点熵 | 成对 AA 互信息 |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for pname, ps in pool_summaries.items():
        lines.append(f'| {pname} | {ps["unique_sequences"]} / {ps["draws"]} | {ps["mean_Hamming"]:.2f} | '
                     f'{ps["mean_delta_flank_pll"]:+.4f} | {100*ps["frac_flank_preserved_gt_minus0_05"]:.1f}% | '
                     f'{ps["mean_site_entropy"]:.3f} | {ps["mean_pair_aa_mi"]:.4f} |')
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'status': 'COMPLETED', 'output': str(output)}


def run_kvp40_boltz_pocket_yield(config_path, design_dir, output):
    """Run Boltz-2 ATP+NMN co-folding on deterministic candidate samples per pool and quantify structural pocket yield.

    Strictly measures in silico structural & active-site self-consistency yield (ATP+NMN placement in NMNAT,
    zero <2.0 A clashes, catalytic anchor H14/H17/T135/R138 proximity <=4.0 A, pTM >=0.90), NOT enzyme activity.
    """
    import os
    import gemmi
    from .design import _write_msa
    from .nmnat_binding import _stage_checkpoint

    config = load_yaml(config_path)
    design_dir = Path(design_dir)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Boltz pocket yield output already contains files: {output}')
    output.mkdir(parents=True, exist_ok=True)

    bcfg = config['boltz']
    target_data = PopulationData(config['sources'], config['study'], config['target']).target
    wt = target_data.sequence
    anchors = set(target_data.anchors['NMNAT'])

    # Read generated pools and pick deterministically first N unique candidates with Hamming >= 2 per pool
    by_pool = defaultdict(list)
    with (design_dir / 'kvp40_shell_candidates.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            by_pool[row['pool']].append(row)

    n_per_pool = int(bcfg.get('candidates_per_pool', 12))
    selected = []
    inputs_dir = output / 'inputs'
    msa_dir = output / 'msa'
    inputs_dir.mkdir()
    msa_dir.mkdir()
    msa_source = Path(bcfg['msa_source']).resolve()
    for pool_name in bcfg['pools_to_fold']:
        seen_sha = set()
        picked = 0
        for row in by_pool[pool_name]:
            if int(row['Hamming']) < 2 or row['sequence_sha256'] in seen_sha:
                continue
            seen_sha.add(row['sequence_sha256'])
            cid = f'{pool_name}_d{int(row["draw"]):02d}'
            msa_path = msa_dir / f'{cid}.a3m'
            _write_msa(msa_source, msa_path, cid, row['sequence'], 512, wt)
            yaml_path = inputs_dir / f'{cid}.yaml'
            yaml_path.write_text('\n'.join([
                'version: 1',
                'sequences:',
                '  - protein:',
                '      id: A',
                f'      sequence: {row["sequence"]}',
                f'      msa: {msa_path.resolve()}',
                '  - ligand:',
                '      id: B',
                '      ccd: ATP',
                '  - ligand:',
                '      id: C',
                '      ccd: NMN',
                '  - ligand:',
                '      id: D',
                '      ccd: MG',
            ]) + '\n')
            selected.append({'candidate_id': cid, 'pool': pool_name, 'draw': int(row['draw']),
                             'Hamming': int(row['Hamming']), 'delta_flank_pll': float(row['delta_flank_pll']),
                             'edits': row['edits'], 'sequence_sha256': row['sequence_sha256']})
            picked += 1
            if picked >= n_per_pool:
                break

    # Stage checkpoint off slow /mnt/e if configured, then run single batched boltz predict
    ckpt = bcfg['checkpoint']
    if bcfg.get('stage_dir') and bcfg.get('checkpoint_sha256'):
        ckpt = str(_stage_checkpoint(ckpt, bcfg['stage_dir'], bcfg['checkpoint_sha256']))
    env = dict(os.environ)
    env['BOLTZ_CACHE'] = bcfg.get('cache', '/mnt/e/models/boltz2')
    run_dir = output / 'boltz_runs'
    cmd = [
        bcfg['boltz_bin'], 'predict', str(inputs_dir), '--out_dir', str(run_dir),
        '--checkpoint', ckpt, '--accelerator', 'gpu', '--devices', '1',
        '--diffusion_samples', str(int(bcfg.get('diffusion_samples', 1))),
        '--sampling_steps', str(int(bcfg.get('sampling_steps', 200))),
        '--recycling_steps', str(int(bcfg.get('recycling_steps', 3))),
        '--seed', str(int(bcfg.get('seed', 20261126))),
        '--output_format', 'mmcif', '--num_workers', '2',
    ]
    started = time.monotonic()
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    (output / 'boltz.log').write_text(proc.stdout + '\n--- STDERR ---\n' + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f'Boltz pocket yield failed ({proc.returncode}): {proc.stderr[-1500:]}')

    # Analyze every predicted complex CIF + confidence JSON
    rows_out = []
    for item in selected:
        cid = item['candidate_id']
        cifs = sorted(run_dir.glob(f'boltz_results_*/predictions/{cid}/{cid}_model_0.cif'))
        confs = sorted(run_dir.glob(f'boltz_results_*/predictions/{cid}/confidence_{cid}_model_0.json'))
        _require(len(cifs) == 1, f'Missing Boltz CIF for {cid}')
        st = gemmi.make_structure_from_block(gemmi.cif.read_file(str(cifs[0])).sole_block())
        model = st[0]
        atp_pts, nmn_pts, nmnat_pts, nudix_pts = [], [], [], []
        anchor_pts = defaultdict(list)
        for ch in model:
            for res in ch:
                pts = [[a.pos.x, a.pos.y, a.pos.z] for a in res if a.element.name != 'H']
                if not pts:
                    continue
                if res.name == 'ATP':
                    atp_pts.extend(pts)
                elif res.name == 'NMN':
                    nmn_pts.extend(pts)
                elif ch.name == 'A':
                    num = res.seqid.num
                    if 4 <= num <= 181:
                        nmnat_pts.extend(pts)
                        if num in anchors:
                            anchor_pts[num].extend(pts)
                    elif 204 <= num <= 338:
                        nudix_pts.extend(pts)
        atp_a = np.asarray(atp_pts)
        nmn_a = np.asarray(nmn_pts)
        nmnat_a = np.asarray(nmnat_pts)
        nudix_a = np.asarray(nudix_pts)
        prot_a = np.concatenate([nmnat_a, nudix_a], axis=0)

        def _min_d(a, b):
            return float(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1).min())

        atp_in_nmnat = _min_d(atp_a, nmnat_a) < _min_d(atp_a, nudix_a)
        nmn_in_nmnat = _min_d(nmn_a, nmnat_a) < _min_d(nmn_a, nudix_a)
        min_atp_prot = _min_d(atp_a, prot_a)
        min_nmn_prot = _min_d(nmn_a, prot_a)
        min_inter_lig = _min_d(atp_a, nmn_a)
        anchor_max_d = max(_min_d(np.asarray(anchor_pts[a]), atp_a) for a in sorted(anchors))
        conf = json.loads(confs[0].read_text()) if confs else {}
        ptm = float(conf.get('ptm', float('nan')))
        iptm = float(conf.get('ligand_iptm', conf.get('iptm', float('nan'))))
        zero_clash = (min_atp_prot >= 2.0) and (min_nmn_prot >= 2.0) and (min_inter_lig >= 2.0)
        anchors_ok = anchor_max_d <= 4.0
        ptm_ok = (not math.isnan(ptm)) and (ptm >= 0.90)
        passed = bool(atp_in_nmnat and nmn_in_nmnat and zero_clash and anchors_ok and ptm_ok)
        rows_out.append({
            **item, 'atp_in_nmnat': atp_in_nmnat, 'nmn_in_nmnat': nmn_in_nmnat,
            'min_atp_prot_A': round(min_atp_prot, 3), 'min_nmn_prot_A': round(min_nmn_prot, 3),
            'min_inter_lig_A': round(min_inter_lig, 3), 'anchor_max_dist_A': round(anchor_max_d, 3),
            'ptm': round(ptm, 4), 'iptm': round(iptm, 4),
            'zero_clash': zero_clash, 'anchors_ok': anchors_ok, 'passed_all': passed,
        })

    with (output / 'boltz_pocket_yield.csv').open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)

    pool_yield = {}
    for pool_name in bcfg['pools_to_fold']:
        sub = [r for r in rows_out if r['pool'] == pool_name]
        pool_yield[pool_name] = {
            'n': len(sub),
            'mean_Hamming': float(np.mean([r['Hamming'] for r in sub])),
            'mean_ptm': float(np.mean([r['ptm'] for r in sub])),
            'mean_iptm': float(np.mean([r['iptm'] for r in sub])),
            'both_in_nmnat_rate': float(np.mean([r['atp_in_nmnat'] and r['nmn_in_nmnat'] for r in sub])),
            'zero_clash_rate': float(np.mean([r['zero_clash'] for r in sub])),
            'anchors_ok_rate': float(np.mean([r['anchors_ok'] for r in sub])),
            'passed_all_rate': float(np.mean([r['passed_all'] for r in sub])),
        }

    summary = {'status': 'COMPLETED', 'seconds': time.monotonic() - started,
               'n_total_folded': len(rows_out), 'pool_yield': pool_yield,
               'disclaimer': 'In silico Boltz-2 ATP+NMN structural pocket self-consistency yield only; does not measure catalytic activity or NAD+ accumulation.'}
    write_json(output / 'summary.json', summary)

    lines = ['# KVP40 活性口袋二层壳层重设计的 Boltz-2 ATP+NMN 结构自洽命中率报告', '',
             '仅衡量计算结构自洽筛选效率（ATP/NMN 共落 NMNAT、零 `<2.0 Å` 硬冲突、H14/H17/T135/R138 距 ATP ≤4.0 Å、pTM ≥0.90），不代表酶学活性。', '',
             '| 生成策略 | 折叠数 | 平均突变数 | 平均 pTM | 平均 ipTM | 双底物共落 | 零冲突 | 锚点保持 | 综合通过率 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for pname, py in pool_yield.items():
        lines.append(f'| {pname} | {py["n"]} | {py["mean_Hamming"]:.2f} | {py["mean_ptm"]:.4f} | '
                     f'{py["mean_iptm"]:.4f} | {100*py["both_in_nmnat_rate"]:.1f}% | '
                     f'{100*py["zero_clash_rate"]:.1f}% | {100*py["anchors_ok_rate"]:.1f}% | '
                     f'{100*py["passed_all_rate"]:.1f}% |')
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'status': 'COMPLETED', 'output': str(output), 'seconds': summary['seconds']}
