"""Leakage-free visible-context family profile baselines (static HMM & local retrieval PSSM)."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .data import AA, PopulationData, load_yaml, mask_panels, sha256_file, write_json
from .evaluate import _bootstrap
from .fragment_comparison import _require
from .head_mixture import REGIONS, _group_grid
from .test_data import load_recovered_test

AA_TO_IDX = {ch: i for i, ch in enumerate(AA)}
DEFAULT_KALIGN = '/home/yhshy/miniconda3/envs/nad_data/bin/kalign'
DEFAULT_HMMBUILD = '/home/yhshy/miniconda3/envs/alphafold3/bin/hmmbuild'
DEFAULT_HMMALIGN = '/home/yhshy/miniconda3/envs/alphafold3/bin/hmmalign'


def _write_fasta(path, items):
    with open(path, 'w', encoding='utf-8') as handle:
        for seq_id, seq in items:
            handle.write(f'>{seq_id}\n{seq}\n')


def _read_a2m(path):
    records = {}
    name = None
    chunks = []
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if name is not None:
                    records[name] = ''.join(chunks)
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
    if name is not None:
        records[name] = ''.join(chunks)
    return records


def _run_cmd(cmd):
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f'Command failed ({proc.returncode}): {" ".join(map(str, cmd))}\n'
                           f'{proc.stderr[-2000:]}\n{proc.stdout[-1000:]}')
    return proc


def mask_sequence_for_alignment(sequence, positions_0based):
    """Replace every target residue with neutral 'X' BEFORE any alignment or search."""
    chars = list(sequence)
    for pos in positions_0based:
        if not (0 <= pos < len(chars)):
            raise ValueError(f'Masked position {pos} out of range for length {len(chars)}')
        chars[pos] = 'X'
    return ''.join(chars)


def parse_a2m_match_row(aligned_seq, expected_length=None):
    """Parse one HMMER A2M sequence into match-column AA array and residue->match map.

    In HMMER A2M format:
      - Uppercase A-Z: HMM match state (standard AA -> 0..19, X/other -> -2 masked/unknown).
      - '-': HMM delete state (advances match column, not residue index -> -1).
      - Lowercase a-z: HMM insert state (advances residue index, not match column -> unmapped -1).
      - '.': insert padding (ignored).
    """
    match_cols = []
    res_to_col = []
    for ch in aligned_seq:
        if ch == '.':
            continue
        if ch == '-':
            match_cols.append(-1)
        elif ch.isupper():
            col_idx = len(match_cols)
            aa_idx = AA_TO_IDX.get(ch, -2)
            match_cols.append(aa_idx)
            res_to_col.append(col_idx)
        elif ch.islower():
            res_to_col.append(-1)
        else:
            raise ValueError(f'Unexpected A2M character: {ch!r}')
    if expected_length is not None and len(res_to_col) != expected_length:
        raise ValueError(f'A2M residue count {len(res_to_col)} != expected {expected_length}')
    return np.asarray(match_cols, dtype=np.int8), np.asarray(res_to_col, dtype=np.int32)


def build_region_hmm_profile(records, region_name, output_dir, kalign_bin=DEFAULT_KALIGN,
                             hmmbuild_bin=DEFAULT_HMMBUILD, hmmalign_bin=DEFAULT_HMMALIGN):
    """Build a training-only MSA + Profile HMM and component-weighted residue matrix.

    records: list of dicts with keys 'sequence_id', 'sequence' (already sliced to region), 'weight'.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _require(len(records) >= 2, f'Need >=2 training sequences for region {region_name}')
    fasta_path = output_dir / f'{region_name}_train.fasta'
    msa_path = output_dir / f'{region_name}_train.msa.fasta'
    hmm_path = output_dir / f'{region_name}.hmm'
    a2m_path = output_dir / f'{region_name}_train.a2m'

    ordered = sorted(records, key=lambda r: r['sequence_id'])
    _write_fasta(fasta_path, [(r['sequence_id'], r['sequence']) for r in ordered])
    _run_cmd([kalign_bin, str(fasta_path), str(msa_path), '-f', 'fasta', '-q'])
    _run_cmd([hmmbuild_bin, '--amino', '--informat', 'afa', '--symfrac', '0.5',
              '-n', region_name, str(hmm_path), str(msa_path)])
    _run_cmd([hmmalign_bin, '--amino', '--informat', 'fasta', '--outformat', 'A2M',
              '-o', str(a2m_path), str(hmm_path), str(fasta_path)])

    aligned = _read_a2m(a2m_path)
    _require(len(aligned) == len(ordered), f'Aligned count mismatch in {region_name}')
    rows = []
    n_cols = None
    for rec in ordered:
        row, _ = parse_a2m_match_row(aligned[rec['sequence_id']], len(rec['sequence']))
        if n_cols is None:
            n_cols = len(row)
        else:
            _require(len(row) == n_cols, f'Inconsistent match columns in {region_name}')
        rows.append(row)
    matrix = np.stack(rows, axis=0)  # (N_train, L_match), int8 in {-1, 0..19}
    weights = np.asarray([float(r['weight']) for r in ordered], dtype=np.float64)
    _require(np.isfinite(weights).all() and (weights > 0).all(), 'Training weights must be positive')
    weights = weights * (len(weights) / weights.sum())  # mean weight = 1.0

    # Component-weighted background AA distribution across training match residues
    bg = np.full(20, 1e-6, dtype=np.float64)
    for aa in range(20):
        bg[aa] += float(((matrix == aa).sum(axis=1) * weights).sum())
    bg /= bg.sum()

    # Precompute static weighted column counts (L_match, 20)
    col_counts = np.zeros((n_cols, 20), dtype=np.float64)
    for aa in range(20):
        col_counts[:, aa] = (matrix == aa).T @ weights

    np.savez_compressed(
        output_dir / f'{region_name}_profile.npz',
        train_matrix=matrix,
        train_weights=weights,
        col_counts=col_counts,
        bg_probs=bg,
        train_ids=np.asarray([r['sequence_id'] for r in ordered]),
    )
    meta = {
        'region': region_name,
        'n_train': len(ordered),
        'n_match_cols': int(n_cols),
        'hmm_sha256': sha256_file(hmm_path),
        'npz_sha256': sha256_file(output_dir / f'{region_name}_profile.npz'),
    }
    write_json(output_dir / f'{region_name}_meta.json', meta)
    return meta


def align_masked_queries_to_hmm(queries, hmm_path, n_match_cols, hmmalign_bin=DEFAULT_HMMALIGN,
                                return_res_to_col=False):
    """Align queries whose masked positions have ALREADY been replaced by 'X'.

    queries: list of dicts with 'query_id', 'sequence' (region-sliced), 'local_positions_0based'.
    Returns:
      query_match_aa: (N_q, L_match) int8 (-1 if gap or masked 'X'; 0..19 for visible AA)
      site_cols: list of 1D int32 arrays (match column index per masked site, or -1 if insert/unmapped)
      res_to_cols (optional): list of 1D int32 arrays mapping every residue 0..L-1 to HMM match col
    """
    if not queries:
        empty = (np.zeros((0, n_match_cols), dtype=np.int8), [])
        return (*empty, []) if return_res_to_col else empty
    with tempfile.TemporaryDirectory(prefix='natv_hmmalign_') as tmp:
        tmp = Path(tmp)
        q_fasta = tmp / 'masked_queries.fasta'
        out_a2m = tmp / 'aligned.a2m'
        fasta_items = []
        lengths = {}
        for idx, q in enumerate(queries):
            qid = f'q{idx}'
            masked_seq = mask_sequence_for_alignment(q['sequence'], q['local_positions_0based'])
            fasta_items.append((qid, masked_seq))
            lengths[qid] = len(masked_seq)
        _write_fasta(q_fasta, fasta_items)
        _run_cmd([hmmalign_bin, '--amino', '--informat', 'fasta', '--outformat', 'A2M',
                  '-o', str(out_a2m), str(hmm_path), str(q_fasta)])
        aligned = _read_a2m(out_a2m)
        _require(len(aligned) == len(queries), 'hmmalign returned unexpected query count')

    q_match = np.full((len(queries), n_match_cols), -1, dtype=np.int8)
    site_cols = []
    res_to_cols = []
    for idx, q in enumerate(queries):
        qid = f'q{idx}'
        row, res_to_col = parse_a2m_match_row(aligned[qid], lengths[qid])
        _require(len(row) == n_match_cols, f'Match column mismatch for {qid}')
        # Verify every masked residue appears as -2 (if match state) or unmapped (if insert), never a visible AA
        cols = res_to_col[np.asarray(q['local_positions_0based'], dtype=np.int32)]
        for c in cols:
            if c >= 0:
                _require(row[c] == -2, f'Masked site {c} leaked non-X character in {qid}')
        # Convert -2 (masked) to -1 so only true visible AAs (0..19) enter visible-identity calculation
        vis_row = np.where(row >= 0, row, -1).astype(np.int8)
        q_match[idx] = vis_row
        site_cols.append(cols)
        res_to_cols.append(res_to_col)
    if return_res_to_col:
        return q_match, site_cols, res_to_cols
    return q_match, site_cols


def compute_visible_identities(q_match, train_matrix, min_vis_cov=0.5, min_vis_cols=10, batch_size=256):
    """Compute strictly visible-only sequence identity matrix (N_q, N_train) and qualifying mask."""
    n_q, n_cols = q_match.shape
    n_train = train_matrix.shape[0]
    _require(train_matrix.shape[1] == n_cols, 'Match column mismatch between query and training matrix')

    t_valid = (train_matrix >= 0).astype(np.float32)  # (N_train, L)
    t_aa_masks = [(train_matrix == aa).astype(np.float32).T for aa in range(20)]  # list of (L, N_train)

    identities = np.zeros((n_q, n_train), dtype=np.float32)
    qualifying = np.zeros((n_q, n_train), dtype=bool)
    max_vis_id = np.zeros(n_q, dtype=np.float32)
    n_qualifying = np.zeros(n_q, dtype=np.int32)

    for start in range(0, n_q, batch_size):
        end = min(n_q, start + batch_size)
        qb = q_match[start:end]
        q_valid = (qb >= 0).astype(np.float32)
        q_total = q_valid.sum(axis=1, keepdims=True)  # (B, 1)
        aligned_vis = q_valid @ t_valid.T  # (B, N_train)
        matches = np.zeros_like(aligned_vis)
        for aa in range(20):
            qm = (qb == aa).astype(np.float32)
            if qm.any():
                matches += qm @ t_aa_masks[aa]
        cov = aligned_vis / np.maximum(1.0, q_total)
        qual = (aligned_vis >= min_vis_cols) & (cov >= min_vis_cov)
        sid = np.where(aligned_vis > 0, matches / np.maximum(1.0, aligned_vis), 0.0)
        identities[start:end] = sid
        qualifying[start:end] = qual
        n_qualifying[start:end] = qual.sum(axis=1)
        masked_sid = np.where(qual, sid, -1.0)
        mx = masked_sid.max(axis=1)
        max_vis_id[start:end] = np.where(mx >= 0, mx, 0.0)
    return identities, qualifying, max_vis_id, n_qualifying


def score_global_profile_sites(col_counts, bg_probs, site_cols, pseudocount):
    """Return (N_sites_total, 20) float32 log-probs for static family column profile."""
    lam = float(pseudocount)
    _require(lam > 0 and math.isfinite(lam), 'Pseudocount must be positive finite')
    totals = col_counts.sum(axis=1, keepdims=True)
    probs = (col_counts + lam * bg_probs[None, :]) / (totals + lam)
    col_logp = np.log(probs).astype(np.float32)
    bg_logp = np.log(bg_probs).astype(np.float32)
    out = []
    for cols in site_cols:
        arr = np.empty((len(cols), 20), dtype=np.float32)
        mapped = cols >= 0
        if mapped.any():
            arr[mapped] = col_logp[cols[mapped]]
        if (~mapped).any():
            arr[~mapped] = bg_logp
        out.append(arr)
    return np.concatenate(out, axis=0) if out else np.zeros((0, 20), dtype=np.float32)


def score_local_profile_sites(train_matrix, train_weights, col_counts, bg_probs,
                              site_cols, identities, qualifying, tau, pseudocount):
    """Return (N_sites_total, 20) float32 log-probs for visible-context similarity-weighted profile.

    Weights are scaled by Kish effective sample size N_eff = (sum w)^2 / sum(w^2) so the
    pseudocount lambda remains in invariant units of effective sequences across all tau values.
    Fallback: queries with 0 qualifying neighbors fall back to global profile; unmapped sites
    fall back to background AA distribution bg_probs.
    """
    tau = float(tau)
    lam = float(pseudocount)
    _require(tau >= 0 and lam > 0, 'Invalid tau or pseudocount')
    log_base_w = np.log(train_weights)
    global_totals = col_counts.sum(axis=1, keepdims=True)
    global_logp = np.log((col_counts + lam * bg_probs[None, :]) / (global_totals + lam)).astype(np.float32)
    bg_logp = np.log(bg_probs).astype(np.float32)

    out = []
    n_fallback_global = 0
    for q_idx, cols in enumerate(site_cols):
        m = len(cols)
        arr = np.empty((m, 20), dtype=np.float32)
        mapped = cols >= 0
        if (~mapped).any():
            arr[~mapped] = bg_logp
        if not mapped.any():
            out.append(arr)
            continue
        q_mask = qualifying[q_idx]
        if not q_mask.any():
            n_fallback_global += 1
            arr[mapped] = global_logp[cols[mapped]]
            out.append(arr)
            continue
        lw = log_base_w[q_mask] + tau * identities[q_idx, q_mask].astype(np.float64)
        lw -= lw.max()
        w = np.exp(lw)
        w_sum = w.sum()
        w_sq = np.square(w).sum()
        # Kish effective sample size scaling: sum(w_eff) == N_eff
        scale = w_sum / max(w_sq, 1e-30)
        w_eff = w * scale  # (N_qual,)
        sub_t = train_matrix[q_mask][:, cols[mapped]]  # (N_qual, m_mapped)
        counts = np.zeros((int(mapped.sum()), 20), dtype=np.float64)
        for aa in range(20):
            counts[:, aa] = (sub_t == aa).T @ w_eff
        totals = counts.sum(axis=1, keepdims=True)
        probs = (counts + lam * bg_probs[None, :]) / (totals + lam)
        arr[mapped] = np.log(probs).astype(np.float32)
        out.append(arr)
    return (np.concatenate(out, axis=0) if out else np.zeros((0, 20), dtype=np.float32)), n_fallback_global


def _natv_region_for_query(region):
    return region if region in ('NMNAT', 'Nudix') else 'full_length'


def _slice_record(record, profile_region):
    if profile_region == 'NMNAT':
        return record.nmnat_from - 1, record.nmnat_to
    if profile_region == 'Nudix':
        return record.nudix_from - 1, record.nudix_to
    return 0, len(record.sequence)


def build_natv_profiles(config_path, output):
    """Build training-only NMNAT, Nudix, and full_length HMM profiles on the 1,644 NatV training set."""
    config = load_yaml(config_path)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Profile output already contains files: {output}')
    data = PopulationData(config['sources'], config['study'], config['target'])
    tools = config.get('tools', {})
    kalign = tools.get('kalign', DEFAULT_KALIGN)
    hmmbuild = tools.get('hmmbuild', DEFAULT_HMMBUILD)
    hmmalign = tools.get('hmmalign', DEFAULT_HMMALIGN)

    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    regions_meta = {}
    for prof_region in ('NMNAT', 'Nudix', 'full_length'):
        recs = []
        for rec in data.train:
            lo, hi = _slice_record(rec, prof_region)
            recs.append({'sequence_id': rec.sequence_id, 'sequence': rec.sequence[lo:hi],
                         'weight': data.weights[rec.sequence_id]})
        regions_meta[prof_region] = build_region_hmm_profile(
            recs, prof_region, output, kalign_bin=kalign, hmmbuild_bin=hmmbuild, hmmalign_bin=hmmalign)

    inputs = [config_path, config['sources'], config['study'], config['target'],
              data.sources['population'], data.sources['splits']['training']]
    identity = {
        'status': 'COMPLETED',
        'train_sequences': len(data.train),
        'train_components': len({r.component for r in data.train}),
        'regions': regions_meta,
        'tools': {'kalign': kalign, 'hmmbuild': hmmbuild, 'hmmalign': hmmalign},
        'input_sha256': {str(p): sha256_file(p) for p in inputs},
        'code_sha256': sha256_file(Path(__file__)),
        'seconds': time.monotonic() - started,
    }
    write_json(output / 'identity.json', identity)
    return {'status': 'COMPLETED', 'output': str(output), 'seconds': identity['seconds']}


def _query_nll_from_site_logp(site_logp, labels, boundaries):
    target_lp = site_logp[np.arange(len(labels)), labels].astype(np.float64)
    return -np.add.reduceat(target_lp, boundaries[:-1]) / np.diff(boundaries)


def _mixture_site_logp(esm_logp, other_logp, alpha):
    if alpha <= 0.0:
        return esm_logp.astype(np.float64)
    if alpha >= 1.0:
        return other_logp.astype(np.float64)
    return np.logaddexp(math.log(1.0 - alpha) + esm_logp.astype(np.float64),
                        math.log(alpha) + other_logp.astype(np.float64))


def _fit_sigmoid_gate(vis_id_query, esm_targets, other_targets, boundaries, rows,
                      train_group_mask, groups, a_grid, b_grid, region_idx=None):
    """Fit 2-parameter leakage-free visible-identity gate alpha(q) = sigmoid(a * s_vis(q) + b)."""
    # Pre-index queries belonging to training groups (and optional region)
    group_to_idx = {g: i for i, g in enumerate(groups)}
    q_group = np.asarray([group_to_idx[r['component']] for r in rows])
    in_train = train_group_mask[q_group]
    if region_idx is not None:
        r_name = REGIONS[region_idx]
        if r_name != 'all_panels':
            in_train = in_train & np.asarray([r['region'] == r_name for r in rows])
    q_indices = np.flatnonzero(in_train)
    # Build per-group weights for exact equal-component objective
    g_present = sorted(set(q_group[q_indices].tolist()))
    q_weights = np.zeros(len(rows), dtype=np.float64)
    for g in g_present:
        idx = q_indices[q_group[q_indices] == g]
        if region_idx is not None and REGIONS[region_idx] != 'all_panels':
            w = np.ones(len(idx), dtype=np.float64)
        else:
            w = np.asarray([rows[i]['weight'] for i in idx], dtype=np.float64)
        q_weights[idx] = w / (w.sum() * len(g_present))

    # Pre-slice sites per query
    lengths = np.diff(boundaries)
    q_ids_for_sites = np.repeat(np.arange(len(rows)), lengths)
    active_sites = q_weights[q_ids_for_sites] > 0
    s_esm = esm_targets[active_sites]
    s_oth = other_targets[active_sites]
    s_vis = vis_id_query[q_ids_for_sites[active_sites]]
    site_w = (q_weights[q_ids_for_sites[active_sites]] / lengths[q_ids_for_sites[active_sites]])

    best_loss = float('inf')
    best_ab = (0.0, 0.0)
    for a in a_grid:
        for b in b_grid:
            z = np.clip(a * s_vis + b, -30.0, 30.0)
            alpha = 1.0 / (1.0 + np.exp(-z))
            with np.errstate(divide='ignore'):
                mixed = np.logaddexp(np.log(np.clip(1.0 - alpha, 1e-12, 1.0)) + s_esm,
                                     np.log(np.clip(alpha, 1e-12, 1.0)) + s_oth)
            loss = float(-(mixed * site_w).sum())
            if loss < best_loss:
                best_loss = loss
                best_ab = (float(a), float(b))
    return best_ab


def _apply_sigmoid_gate(vis_id_query, esm_targets, other_targets, boundaries, a, b):
    lengths = np.diff(boundaries)
    alpha_q = 1.0 / (1.0 + np.exp(-np.clip(a * vis_id_query + b, -30.0, 30.0)))
    alpha_s = np.repeat(alpha_q, lengths)
    mixed = np.logaddexp(np.log(np.clip(1.0 - alpha_s, 1e-12, 1.0)) + esm_targets,
                         np.log(np.clip(alpha_s, 1e-12, 1.0)) + other_targets)
    return -np.add.reduceat(mixed, boundaries[:-1]) / lengths


def _align_split_queries(records, rows, profile_dir, hmmalign_bin):
    """Align all queries of a split to their region HMM with masked sites replaced by 'X'."""
    by_id = {r.sequence_id: r for r in records}
    region_buckets = defaultdict(list)
    for q_idx, row in enumerate(rows):
        prof_region = _natv_region_for_query(row['region'])
        rec = by_id[row['sequence_id']]
        lo, hi = _slice_record(rec, prof_region)
        local_pos = [p - lo for p in row['positions_0based']]
        _require(all(0 <= p < hi - lo for p in local_pos),
                 f'Mask position outside region slice: {row["sequence_id"]}/{row["panel"]}')
        region_buckets[prof_region].append((q_idx, {
            'query_id': f'{row["sequence_id"]}:{row["panel"]}',
            'sequence': rec.sequence[lo:hi],
            'local_positions_0based': local_pos,
        }))

    aligned_by_region = {}
    coverage_stats = {}
    for prof_region, bucket in region_buckets.items():
        npz = np.load(Path(profile_dir) / f'{prof_region}_profile.npz', allow_pickle=False)
        n_cols = int(npz['train_matrix'].shape[1])
        hmm_path = Path(profile_dir) / f'{prof_region}.hmm'
        q_indices = [item[0] for item in bucket]
        q_specs = [item[1] for item in bucket]
        q_match, site_cols = align_masked_queries_to_hmm(q_specs, hmm_path, n_cols, hmmalign_bin=hmmalign_bin)
        identities, qualifying, max_vis_id, n_qual = compute_visible_identities(
            q_match, npz['train_matrix'])
        total_sites = sum(len(c) for c in site_cols)
        mapped_sites = sum(int((c >= 0).sum()) for c in site_cols)
        coverage_stats[prof_region] = {
            'queries': len(q_specs),
            'total_masked_sites': int(total_sites),
            'mapped_match_sites': int(mapped_sites),
            'mapped_fraction': float(mapped_sites / max(1, total_sites)),
            'queries_with_qualifying_local_neighbor': int((n_qual > 0).sum()),
            'median_max_visible_identity': float(np.median(max_vis_id)),
        }
        aligned_by_region[prof_region] = {
            'q_indices': q_indices,
            'site_cols': site_cols,
            'identities': identities,
            'qualifying': qualifying,
            'max_vis_id': max_vis_id,
            'train_matrix': npz['train_matrix'],
            'train_weights': npz['train_weights'],
            'col_counts': npz['col_counts'],
            'bg_probs': npz['bg_probs'],
        }
    return aligned_by_region, coverage_stats


def _assemble_split_profile_logp(rows, boundaries, aligned_by_region, mode, pseudocount, tau=0.0):
    """Assemble full (N_sites, 20) log-prob array in exact queries.json order."""
    n_sites = int(boundaries[-1])
    full = np.empty((n_sites, 20), dtype=np.float32)
    fallback_counts = {}
    for prof_region, bundle in aligned_by_region.items():
        if mode == 'global':
            reg_lp = score_global_profile_sites(bundle['col_counts'], bundle['bg_probs'],
                                                bundle['site_cols'], pseudocount)
            fb = 0
        else:
            reg_lp, fb = score_local_profile_sites(
                bundle['train_matrix'], bundle['train_weights'], bundle['col_counts'],
                bundle['bg_probs'], bundle['site_cols'], bundle['identities'],
                bundle['qualifying'], tau, pseudocount)
        fallback_counts[prof_region] = int(fb)
        offset = 0
        for q_idx, cols in zip(bundle['q_indices'], bundle['site_cols']):
            m = len(cols)
            s0, s1 = int(boundaries[q_idx]), int(boundaries[q_idx + 1])
            _require(s1 - s0 == m, 'Site boundary length mismatch')
            full[s0:s1] = reg_lp[offset:offset + m]
            offset += m
    return full, fallback_counts


def _weighted_top1_by_component(site_logp, labels, boundaries, rows, groups):
    """Compute equal-component weighted top-1 accuracy per region (matching head_complementarity)."""
    preds = np.argmax(site_logp, axis=-1)
    correct = (preds == labels).astype(np.float64)
    q_acc = np.add.reduceat(correct, boundaries[:-1]) / np.diff(boundaries)
    out = np.empty((len(groups), len(REGIONS)), dtype=np.float64)
    for g, grp in enumerate(groups):
        for r, reg in enumerate(REGIONS):
            idx = [i for i, row in enumerate(rows) if row['component'] == grp and
                   (reg == 'all_panels' or row['region'] == reg)]
            w = [rows[i]['weight'] for i in idx] if reg == 'all_panels' else None
            out[g, r] = float(np.average(q_acc[idx], weights=w))
    return out


def evaluate_natv_profiles(config_path, output):
    """Fit visible-context global/local profiles & mixtures via validation LOCO and evaluate on held-out test."""
    config = load_yaml(config_path)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Evaluation output already contains files: {output}')

    data = PopulationData(config['sources'], config['study'], config['target'])
    profile_dir = Path(config['profile_dir'])
    _require((profile_dir / 'identity.json').is_file(), f'Missing built profile directory: {profile_dir}')
    hmmalign = config.get('tools', {}).get('hmmalign', DEFAULT_HMMALIGN)

    lambda_grid = [float(x) for x in config['lambda_grid']]
    tau_grid = [float(x) for x in config['tau_grid']]
    alpha_grid = np.asarray(config['alpha_grid'], dtype=float)
    a_grid = [float(x) for x in config.get('gate_a_grid', [0.0, 2.0, 5.0, 8.0, 12.0, 18.0])]
    b_grid = [float(x) for x in config.get('gate_b_grid', [-8.0, -5.0, -3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0])]
    seeds = list(config['seeds'])
    boot_repeats = int(config.get('bootstrap_repeats', 2000))
    boot_seed = int(config.get('bootstrap_seed', 20261126))

    started = time.monotonic()
    split_bundles = {}
    for split in ('validation', 'test'):
        prob_dir = Path(config['probabilities'][split])
        rows = json.loads((prob_dir / 'queries.json').read_text())
        arch = np.load(prob_dir / 'site_log_probs.npz', allow_pickle=False)
        records = data.validation if split == 'validation' else load_recovered_test(data, config['test_data'])
        aligned_by_region, cov_stats = _align_split_queries(records, rows, profile_dir, hmmalign)
        # Reconstruct per-query max_vis_id in exact rows order
        max_vis_id = np.zeros(len(rows), dtype=np.float64)
        for bundle in aligned_by_region.values():
            for q_idx, val in zip(bundle['q_indices'], bundle['max_vis_id']):
                max_vis_id[q_idx] = float(val)
        split_bundles[split] = {
            'rows': rows,
            'labels': arch['labels'],
            'boundaries': arch['boundaries'],
            'esm': arch['esm'],
            'task': {str(s): arch[str(s)] for s in seeds},
            'aligned': aligned_by_region,
            'coverage': cov_stats,
            'max_vis_id': max_vis_id,
            'groups': sorted({r['component'] for r in rows}),
        }

    # --- Step 1: Validation LOCO fitting for profile_global, profile_local, mixtures, and visible-id gate ---
    val = split_bundles['validation']
    val_rows, val_labels, val_bounds, val_groups = val['rows'], val['labels'], val['boundaries'], val['groups']
    val_esm_t = val['esm'][np.arange(len(val_labels)), val_labels].astype(np.float64)
    val_task_t = np.stack([val['task'][str(s)][np.arange(len(val_labels)), val_labels].astype(np.float64)
                           for s in seeds])  # (S, N_sites)

    # Precompute validation global profile target logp for all lambdas
    global_val_lp = {}
    global_val_q = []
    for lam in lambda_grid:
        lp, _ = _assemble_split_profile_logp(val_rows, val_bounds, val['aligned'], 'global', lam)
        global_val_lp[lam] = lp
        global_val_q.append(_query_nll_from_site_logp(lp, val_labels, val_bounds))
    global_val_q = np.stack(global_val_q)[None, :, :]  # (1, n_lam, n_q)
    _, global_val_grid = _group_grid(global_val_q, val_rows)  # (1, n_lam, G, R)

    # Precompute validation local profile target logp for all (tau, lam)
    local_pairs = [(tau, lam) for tau in tau_grid for lam in lambda_grid]
    local_val_lp = {}
    local_val_q = []
    for tau, lam in local_pairs:
        lp, _ = _assemble_split_profile_logp(val_rows, val_bounds, val['aligned'], 'local', lam, tau)
        local_val_lp[(tau, lam)] = lp
        local_val_q.append(_query_nll_from_site_logp(lp, val_labels, val_bounds))
    local_val_q = np.stack(local_val_q)[None, :, :]
    _, local_val_grid = _group_grid(local_val_q, val_rows)  # (1, n_pairs, G, R)

    # Full-validation parameter selection (to be frozen for test) + LOCO validation predictions
    def _mix_grid(other_t_by_seed):
        # other_t_by_seed: (S, N_sites)
        scores = []
        for s_idx in range(len(other_t_by_seed)):
            t_arr = other_t_by_seed[s_idx]
            per_a = []
            for a in alpha_grid:
                m = _mixture_site_logp(val_esm_t, t_arr, a)
                per_a.append(-np.add.reduceat(m, val_bounds[:-1]) / np.diff(val_bounds))
            scores.append(np.stack(per_a))
        cube = np.stack(scores)  # (S, A, Q)
        return cube, _group_grid(cube, val_rows)[1]  # (S, A, G, R)

    task_mix_cube, task_mix_grid = _mix_grid(val_task_t)

    # Fit full-validation parameters for single (all_panels) and per-region objectives
    all_r = REGIONS.index('all_panels')
    full_fit = {'single': {}, 'region': {}}

    def _fit_params_on_mask(train_mask, r_idx):
        best_g_idx = int(global_val_grid[0, :, :, r_idx][:, train_mask].mean(axis=1).argmin())
        best_l_idx = int(local_val_grid[0, :, :, r_idx][:, train_mask].mean(axis=1).argmin())
        g_lam = lambda_grid[best_g_idx]
        l_tau, l_lam = local_pairs[best_l_idx]

        g_t = global_val_lp[g_lam][np.arange(len(val_labels)), val_labels].astype(np.float64)[None, :]
        l_t = local_val_lp[(l_tau, l_lam)][np.arange(len(val_labels)), val_labels].astype(np.float64)[None, :]
        _, gm_grid = _mix_grid(g_t)
        _, lm_grid = _mix_grid(l_t)
        a_g = int(gm_grid[0, :, :, r_idx][:, train_mask].mean(axis=1).argmin())
        a_l = int(lm_grid[0, :, :, r_idx][:, train_mask].mean(axis=1).argmin())
        a_t = int(task_mix_grid[:, :, :, r_idx][:, :, train_mask].mean(axis=(0, 2)).argmin())
        return {
            'profile_global_lambda': g_lam,
            'profile_local_tau': l_tau,
            'profile_local_lambda': l_lam,
            'alpha_esm_profile_global': float(alpha_grid[a_g]),
            'alpha_esm_profile_local': float(alpha_grid[a_l]),
            'alpha_esm_task': float(alpha_grid[a_t]),
        }

    all_true = np.ones(len(val_groups), dtype=bool)
    full_fit['single']['all_panels'] = _fit_params_on_mask(all_true, all_r)
    for r_idx in range(len(REGIONS) - 1):
        full_fit['region'][REGIONS[r_idx]] = _fit_params_on_mask(all_true, r_idx)

    # Fit 2-parameter visible-identity gate on full validation (for ESM+profile_local and ESM+task)
    best_l_single = (full_fit['single']['all_panels']['profile_local_tau'],
                     full_fit['single']['all_panels']['profile_local_lambda'])
    val_l_t_single = local_val_lp[best_l_single][np.arange(len(val_labels)), val_labels].astype(np.float64)
    gate_pl_ab = _fit_sigmoid_gate(val['max_vis_id'], val_esm_t, val_l_t_single, val_bounds,
                                   val_rows, all_true, val_groups, a_grid, b_grid, region_idx=all_r)
    # For task, average target probs across seeds? No: evaluate each seed independently, optimize seed-mean loss
    # Optimize gate (a, b) on seed-averaged query NLL
    best_gt_loss, gate_task_ab = float('inf'), (0.0, 0.0)
    val_q_group = np.asarray([val_groups.index(r['component']) for r in val_rows])
    q_weights_all = np.zeros(len(val_rows), dtype=np.float64)
    for g in range(len(val_groups)):
        idx = np.flatnonzero(val_q_group == g)
        w = np.asarray([val_rows[i]['weight'] for i in idx], dtype=np.float64)
        q_weights_all[idx] = w / (w.sum() * len(val_groups))
    for a in a_grid:
        for b in b_grid:
            seed_losses = []
            for s_idx in range(len(seeds)):
                qnll = _apply_sigmoid_gate(val['max_vis_id'], val_esm_t, val_task_t[s_idx], val_bounds, a, b)
                seed_losses.append(float((qnll * q_weights_all).sum()))
            ml = float(np.mean(seed_losses))
            if ml < best_gt_loss:
                best_gt_loss = ml
                gate_task_ab = (float(a), float(b))
    full_fit['single']['gate_esm_profile_local'] = {'a': gate_pl_ab[0], 'b': gate_pl_ab[1]}
    full_fit['single']['gate_esm_task'] = {'a': gate_task_ab[0], 'b': gate_task_ab[1]}

    # --- Step 2: Evaluate both validation (LOCO) and held-out test (frozen full-validation fit) ---
    results_by_split = {}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'fitted_profile.json', {
        'status': 'FITTED_ON_VALIDATION',
        'fit_split': 'validation',
        'lambda_grid': lambda_grid,
        'tau_grid': tau_grid,
        'alpha_grid': alpha_grid.tolist(),
        'full_fit': full_fit,
        'profile_dir': str(profile_dir),
    })

    for split in ('validation', 'test'):
        sb = split_bundles[split]
        rows, labels, bounds, groups = sb['rows'], sb['labels'], sb['boundaries'], sb['groups']
        esm_lp = sb['esm']
        esm_t = esm_lp[np.arange(len(labels)), labels].astype(np.float64)
        task_lps = [sb['task'][str(s)] for s in seeds]
        task_ts = [lp[np.arange(len(labels)), labels].astype(np.float64) for lp in task_lps]

        # Build site-level 20AA log-probs for all methods using frozen full-val params (test)
        # or LOCO-fitted params (validation)
        p_single = full_fit['single']['all_panels']
        if split == 'test':
            pg_lp, fb_g = _assemble_split_profile_logp(rows, bounds, sb['aligned'], 'global',
                                                       p_single['profile_global_lambda'])
            pl_lp, fb_l = _assemble_split_profile_logp(rows, bounds, sb['aligned'], 'local',
                                                       p_single['profile_local_lambda'],
                                                       p_single['profile_local_tau'])
            # Region-specific profile & alpha arrays
            pg_reg_lp = np.empty_like(pg_lp)
            pl_reg_lp = np.empty_like(pl_lp)
            cache_g, cache_l = {}, {}
            for r_name in REGIONS[:-1]:
                rp = full_fit['region'][r_name]
                gl = rp['profile_global_lambda']
                if gl not in cache_g:
                    cache_g[gl], _ = _assemble_split_profile_logp(rows, bounds, sb['aligned'], 'global', gl)
                lk = (rp['profile_local_tau'], rp['profile_local_lambda'])
                if lk not in cache_l:
                    cache_l[lk], _ = _assemble_split_profile_logp(rows, bounds, sb['aligned'], 'local', lk[1], lk[0])
                for q_idx, row in enumerate(rows):
                    if row['region'] == r_name:
                        s0, s1 = int(bounds[q_idx]), int(bounds[q_idx + 1])
                        pg_reg_lp[s0:s1] = cache_g[gl][s0:s1]
                        pl_reg_lp[s0:s1] = cache_l[lk][s0:s1]

            method_q = {
                'esm': np.repeat(_query_nll_from_site_logp(esm_lp, labels, bounds)[None, :], len(seeds), axis=0),
                'profile_global': np.repeat(_query_nll_from_site_logp(pg_lp, labels, bounds)[None, :], len(seeds), axis=0),
                'profile_local': np.repeat(_query_nll_from_site_logp(pl_lp, labels, bounds)[None, :], len(seeds), axis=0),
                'task': np.stack([_query_nll_from_site_logp(lp, labels, bounds) for lp in task_lps]),
            }
            # Single-alpha mixtures
            m_epg = _mixture_site_logp(esm_lp, pg_lp, p_single['alpha_esm_profile_global'])
            m_epl = _mixture_site_logp(esm_lp, pl_lp, p_single['alpha_esm_profile_local'])
            m_et = [_mixture_site_logp(esm_lp, lp, p_single['alpha_esm_task']) for lp in task_lps]
            method_q['esm_plus_profile_global'] = np.repeat(
                _query_nll_from_site_logp(m_epg, labels, bounds)[None, :], len(seeds), axis=0)
            method_q['esm_plus_profile_local'] = np.repeat(
                _query_nll_from_site_logp(m_epl, labels, bounds)[None, :], len(seeds), axis=0)
            method_q['esm_plus_task'] = np.stack([_query_nll_from_site_logp(lp, labels, bounds) for lp in m_et])

            # Region-alpha mixtures
            m_epg_r = np.empty_like(m_epg)
            m_epl_r = np.empty_like(m_epl)
            m_et_r = [np.empty_like(m_epg) for _ in seeds]
            for q_idx, row in enumerate(rows):
                rp = full_fit['region'][row['region']]
                s0, s1 = int(bounds[q_idx]), int(bounds[q_idx + 1])
                m_epg_r[s0:s1] = _mixture_site_logp(esm_lp[s0:s1], pg_reg_lp[s0:s1], rp['alpha_esm_profile_global'])
                m_epl_r[s0:s1] = _mixture_site_logp(esm_lp[s0:s1], pl_reg_lp[s0:s1], rp['alpha_esm_profile_local'])
                for si, lp in enumerate(task_lps):
                    m_et_r[si][s0:s1] = _mixture_site_logp(esm_lp[s0:s1], lp[s0:s1], rp['alpha_esm_task'])
            method_q['region_esm_plus_profile_global'] = np.repeat(
                _query_nll_from_site_logp(m_epg_r, labels, bounds)[None, :], len(seeds), axis=0)
            method_q['region_esm_plus_profile_local'] = np.repeat(
                _query_nll_from_site_logp(m_epl_r, labels, bounds)[None, :], len(seeds), axis=0)
            method_q['region_esm_plus_task'] = np.stack([_query_nll_from_site_logp(lp, labels, bounds) for lp in m_et_r])

            # Visible-identity gated mixtures
            pl_t = pl_lp[np.arange(len(labels)), labels].astype(np.float64)
            g_pl_q = _apply_sigmoid_gate(sb['max_vis_id'], esm_t, pl_t, bounds,
                                         gate_pl_ab[0], gate_pl_ab[1])
            g_task_q = np.stack([_apply_sigmoid_gate(sb['max_vis_id'], esm_t, tt, bounds,
                                                     gate_task_ab[0], gate_task_ab[1]) for tt in task_ts])
            method_q['gated_esm_plus_profile_local'] = np.repeat(g_pl_q[None, :], len(seeds), axis=0)
            method_q['gated_esm_plus_task'] = g_task_q

            # Top-1 accuracies on test
            top1_by_method = {
                'esm': _weighted_top1_by_component(esm_lp, labels, bounds, rows, groups),
                'profile_global': _weighted_top1_by_component(pg_lp, labels, bounds, rows, groups),
                'profile_local': _weighted_top1_by_component(pl_lp, labels, bounds, rows, groups),
                'task': np.mean([_weighted_top1_by_component(lp, labels, bounds, rows, groups)
                                 for lp in task_lps], axis=0),
                'esm_plus_profile_global': _weighted_top1_by_component(m_epg, labels, bounds, rows, groups),
                'esm_plus_profile_local': _weighted_top1_by_component(m_epl, labels, bounds, rows, groups),
                'esm_plus_task': np.mean([_weighted_top1_by_component(lp, labels, bounds, rows, groups)
                                          for lp in m_et], axis=0),
            }
            # Save exported test profile 20AA log-probs for downstream analysis (Phase 4 & figures)
            np.savez_compressed(output / 'test_profile_log_probs.npz',
                                profile_global=pg_lp, profile_local=pl_lp,
                                max_vis_id=sb['max_vis_id'].astype(np.float32))
        else:
            # Validation: strict LOCO by component for single & region params
            fb_g, fb_l = {}, {}
            n_q = len(rows)
            method_q = {
                'esm': np.repeat(_query_nll_from_site_logp(esm_lp, labels, bounds)[None, :], len(seeds), axis=0),
                'task': np.stack([_query_nll_from_site_logp(lp, labels, bounds) for lp in task_lps]),
                'profile_global': np.full((len(seeds), n_q), np.nan),
                'profile_local': np.full((len(seeds), n_q), np.nan),
                'esm_plus_profile_global': np.full((len(seeds), n_q), np.nan),
                'esm_plus_profile_local': np.full((len(seeds), n_q), np.nan),
                'esm_plus_task': np.full((len(seeds), n_q), np.nan),
                'region_esm_plus_profile_global': np.full((len(seeds), n_q), np.nan),
                'region_esm_plus_profile_local': np.full((len(seeds), n_q), np.nan),
                'region_esm_plus_task': np.full((len(seeds), n_q), np.nan),
                'gated_esm_plus_profile_local': np.full((len(seeds), n_q), np.nan),
                'gated_esm_plus_task': np.full((len(seeds), n_q), np.nan),
            }
            for g_idx, grp in enumerate(groups):
                tr_mask = np.arange(len(groups)) != g_idx
                ps = _fit_params_on_mask(tr_mask, all_r)
                q_sel = [i for i, r in enumerate(rows) if r['component'] == grp]
                glp = global_val_lp[ps['profile_global_lambda']]
                llp = local_val_lp[(ps['profile_local_tau'], ps['profile_local_lambda'])]
                m_epg = _mixture_site_logp(esm_lp, glp, ps['alpha_esm_profile_global'])
                m_epl = _mixture_site_logp(esm_lp, llp, ps['alpha_esm_profile_local'])
                m_et = [_mixture_site_logp(esm_lp, lp, ps['alpha_esm_task']) for lp in task_lps]
                method_q['profile_global'][:, q_sel] = _query_nll_from_site_logp(glp, labels, bounds)[q_sel]
                method_q['profile_local'][:, q_sel] = _query_nll_from_site_logp(llp, labels, bounds)[q_sel]
                method_q['esm_plus_profile_global'][:, q_sel] = _query_nll_from_site_logp(m_epg, labels, bounds)[q_sel]
                method_q['esm_plus_profile_local'][:, q_sel] = _query_nll_from_site_logp(m_epl, labels, bounds)[q_sel]
                for si in range(len(seeds)):
                    method_q['esm_plus_task'][si, q_sel] = _query_nll_from_site_logp(m_et[si], labels, bounds)[q_sel]

                # Region LOCO
                for r_idx in range(len(REGIONS) - 1):
                    r_name = REGIONS[r_idx]
                    rp = _fit_params_on_mask(tr_mask, r_idx)
                    rq_sel = [i for i in q_sel if rows[i]['region'] == r_name]
                    if not rq_sel:
                        continue
                    r_glp = global_val_lp[rp['profile_global_lambda']]
                    r_llp = local_val_lp[(rp['profile_local_tau'], rp['profile_local_lambda'])]
                    rm_epg = _mixture_site_logp(esm_lp, r_glp, rp['alpha_esm_profile_global'])
                    rm_epl = _mixture_site_logp(esm_lp, r_llp, rp['alpha_esm_profile_local'])
                    rm_et = [_mixture_site_logp(esm_lp, lp, rp['alpha_esm_task']) for lp in task_lps]
                    method_q['region_esm_plus_profile_global'][:, rq_sel] = _query_nll_from_site_logp(rm_epg, labels, bounds)[rq_sel]
                    method_q['region_esm_plus_profile_local'][:, rq_sel] = _query_nll_from_site_logp(rm_epl, labels, bounds)[rq_sel]
                    for si in range(len(seeds)):
                        method_q['region_esm_plus_task'][si, rq_sel] = _query_nll_from_site_logp(rm_et[si], labels, bounds)[rq_sel]

                # Gate LOCO (using fold's selected local profile)
                lt = llp[np.arange(len(labels)), labels].astype(np.float64)
                ab_pl = _fit_sigmoid_gate(sb['max_vis_id'], esm_t, lt, bounds, rows, tr_mask,
                                          groups, a_grid, b_grid, region_idx=all_r)
                method_q['gated_esm_plus_profile_local'][:, q_sel] = _apply_sigmoid_gate(
                    sb['max_vis_id'], esm_t, lt, bounds, ab_pl[0], ab_pl[1])[q_sel]
                # Gate for task (fit on mean of seeds on tr_mask)
                ab_t = _fit_sigmoid_gate(sb['max_vis_id'], esm_t,
                                         np.log(np.mean([np.exp(tt) for tt in task_ts], axis=0)),
                                         bounds, rows, tr_mask, groups, a_grid, b_grid, region_idx=all_r)
                for si, tt in enumerate(task_ts):
                    method_q['gated_esm_plus_task'][si, q_sel] = _apply_sigmoid_gate(
                        sb['max_vis_id'], esm_t, tt, bounds, ab_t[0], ab_t[1])[q_sel]
            top1_by_method = None

        # Aggregate equal-component scores & paired contrasts
        aggregates = {m: _group_grid(v[:, None, :], rows)[1][:, 0] for m, v in method_q.items()}
        means = {m: {r: float(aggregates[m][:, :, ri].mean()) for ri, r in enumerate(REGIONS)}
                 for m in aggregates}
        contrasts = [
            ('profile_global', 'esm'),
            ('profile_local', 'esm'),
            ('profile_local', 'profile_global'),
            ('task', 'esm'),
            ('task', 'profile_global'),
            ('task', 'profile_local'),
            ('esm_plus_profile_global', 'esm'),
            ('esm_plus_profile_local', 'esm'),
            ('esm_plus_task', 'esm'),
            ('esm_plus_task', 'esm_plus_profile_global'),
            ('esm_plus_task', 'esm_plus_profile_local'),
            ('region_esm_plus_task', 'region_esm_plus_profile_global'),
            ('region_esm_plus_task', 'region_esm_plus_profile_local'),
            ('gated_esm_plus_profile_local', 'esm_plus_profile_local'),
            ('gated_esm_plus_task', 'esm_plus_task'),
            ('gated_esm_plus_task', 'gated_esm_plus_profile_local'),
        ]
        effects = {}
        for m, ref in contrasts:
            delta = aggregates[m] - aggregates[ref]  # (S, G, R)
            effects[f'{m}_minus_{ref}'] = {
                r: {**_bootstrap(delta[:, :, ri].mean(0), boot_repeats, boot_seed),
                    'method_mean': float(aggregates[m][:, :, ri].mean()),
                    'reference_mean': float(aggregates[ref][:, :, ri].mean()),
                    'per_seed': delta[:, :, ri].mean(1).tolist()}
                for ri, r in enumerate(REGIONS)
            }

        top1_summary = None
        if top1_by_method is not None:
            top1_summary = {
                'means': {m: {r: float(arr[:, ri].mean()) for ri, r in enumerate(REGIONS)}
                          for m, arr in top1_by_method.items()},
                'contrasts': {
                    f'{m}_minus_{ref}': {
                        r: _bootstrap(top1_by_method[m][:, ri] - top1_by_method[ref][:, ri],
                                      boot_repeats, boot_seed)
                        for ri, r in enumerate(REGIONS)
                    }
                    for m, ref in [('esm_plus_profile_global', 'esm'),
                                   ('esm_plus_profile_local', 'esm'),
                                   ('esm_plus_task', 'esm'),
                                   ('esm_plus_task', 'esm_plus_profile_global'),
                                   ('esm_plus_task', 'esm_plus_profile_local')]
                },
            }

        # Write per-split group_scores.csv
        with (output / f'{split}_group_scores.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['method', 'seed', 'component', 'region', 'nll'])
            writer.writeheader()
            for m, arr in aggregates.items():
                for si, seed in enumerate(seeds):
                    for gi, grp in enumerate(groups):
                        for ri, reg in enumerate(REGIONS):
                            writer.writerow({'method': m, 'seed': seed, 'component': grp,
                                             'region': reg, 'nll': float(arr[si, gi, ri])})

        results_by_split[split] = {
            'coverage': sb['coverage'],
            'fallback_queries_to_global': {'global': fb_g, 'local': fb_l},
            'means': means,
            'effects': effects,
            'top1': top1_summary,
        }

    summary = {
        'status': 'COMPLETED',
        'protocol': 'Training-only kalign+HMMER3 profiles; masked residues replaced by X BEFORE hmmalign (zero target leakage); validation LOCO selection frozen for held-out test.',
        'profile_dir': str(profile_dir),
        'full_fit': full_fit,
        'splits': results_by_split,
        'seconds': time.monotonic() - started,
        'code_sha256': sha256_file(Path(__file__)),
    }
    write_json(output / 'summary.json', summary)

    # Write concise human-readable REPORT.md
    lines = ['# NatV 可见上下文家族同源谱对照报告', '',
             '严格零泄漏协议：训练集 1,644 条序列单独建 MSA 与 HMM；查询序列在进入 `hmmalign` 前先将所有遮蔽位点替换为中性通配符 `X`，未对齐至 match column 的位点回退至训练集组分加权背景分布，并完整报告覆盖率。', '']
    lines.append('## 遮蔽位点匹配覆盖率（match column coverage）')
    lines.append('| 划分 | 区域 | 查询数 | 遮蔽位点数 | 映射至 match 列 | 覆盖率 | 有合格局部近邻查询 | 可见近邻一致率中位数 |')
    lines.append('|---|---|---:|---:|---:|---:|---:|---:|')
    for split in ('validation', 'test'):
        for reg, st in results_by_split[split]['coverage'].items():
            lines.append(f'| {split} | {reg} | {st["queries"]} | {st["total_masked_sites"]} | '
                         f'{st["mapped_match_sites"]} | {st["mapped_fraction"]:.4f} | '
                         f'{st["queries_with_qualifying_local_neighbor"]} | {st["median_max_visible_identity"]:.4f} |')
    lines.extend(['', '## 验证集拟合冻结参数（用于保留集）',
                  f'```json\n{json.dumps(full_fit, indent=2)}\n```', ''])
    for split in ('validation', 'test'):
        lines.append(f'## {split} 绝对 NLL（nats/目标残基，44 组等权）')
        lines.append('| 方法 | NMNAT | Nudix | all_panels |')
        lines.append('|---|---:|---:|---:|')
        for m in ('esm', 'profile_global', 'profile_local', 'task',
                  'esm_plus_profile_global', 'esm_plus_profile_local', 'esm_plus_task',
                  'region_esm_plus_profile_global', 'region_esm_plus_profile_local', 'region_esm_plus_task',
                  'gated_esm_plus_profile_local', 'gated_esm_plus_task'):
            mv = results_by_split[split]['means'][m]
            lines.append(f'| {m} | {mv["NMNAT"]:.5f} | {mv["Nudix"]:.5f} | {mv["all_panels"]:.5f} |')
        lines.append('')
        lines.append(f'## {split} 关键配对差值（负值表示前者更优，95% 组 bootstrap 区间）')
        lines.append('| 对比 | NMNAT | Nudix | all_panels |')
        lines.append('|---|---|---|---:|')
        for key in ('profile_global_minus_esm', 'profile_local_minus_esm', 'task_minus_profile_local',
                    'esm_plus_profile_global_minus_esm', 'esm_plus_profile_local_minus_esm',
                    'esm_plus_task_minus_esm', 'esm_plus_task_minus_esm_plus_profile_global',
                    'esm_plus_task_minus_esm_plus_profile_local',
                    'region_esm_plus_task_minus_region_esm_plus_profile_local',
                    'gated_esm_plus_profile_local_minus_esm_plus_profile_local',
                    'gated_esm_plus_task_minus_esm_plus_task',
                    'gated_esm_plus_task_minus_gated_esm_plus_profile_local'):
            ev = results_by_split[split]['effects'][key]
            def _fmt(d):
                return f'{d["mean"]:+.5f} [{d["ci95"][0]:+.5f}, {d["ci95"][1]:+.5f}]'
            lines.append(f'| {key} | {_fmt(ev["NMNAT"])} | {_fmt(ev["Nudix"])} | {_fmt(ev["all_panels"])} |')
        lines.append('')
    if results_by_split['test']['top1'] is not None:
        lines.append('## test 加权 Top-1 准确率')
        lines.append('| 方法 | NMNAT | Nudix | all_panels |')
        lines.append('|---|---:|---:|---:|')
        for m, mv in results_by_split['test']['top1']['means'].items():
            lines.append(f'| {m} | {100*mv["NMNAT"]:.2f}% | {100*mv["Nudix"]:.2f}% | {100*mv["all_panels"]:.2f}% |')
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'status': 'COMPLETED', 'output': str(output), 'seconds': summary['seconds']}


def evaluate_profiles_on_queries(train_recs, val_recs, test_recs, val_queries, test_queries,
                                 esm_val_lp, esm_test_lp, val_labels, test_labels, val_bounds, test_bounds,
                                 region_slicer, region_key_fn, weights_by_id, profile_dir,
                                 tools_cfg, lambda_grid, tau_grid, alpha_grid,
                                 gate_a_grid=(0.0, 2.0, 5.0, 8.0, 12.0),
                                 gate_b_grid=(-8.0, -5.0, -3.0, -1.5, 0.0, 1.5)):
    """Shared zero-leakage profile builder, validation fitter, and test scorer for multi-domain studies."""
    profile_dir = Path(profile_dir)
    profile_dir.mkdir(parents=True, exist_ok=True)
    kalign = tools_cfg.get('kalign', DEFAULT_KALIGN)
    hmmbuild = tools_cfg.get('hmmbuild', DEFAULT_HMMBUILD)
    hmmalign = tools_cfg.get('hmmalign', DEFAULT_HMMALIGN)

    region_keys = sorted({region_key_fn(q['panel']['region']) for q in val_queries + test_queries})
    for rkey in region_keys:
        if not (profile_dir / f'{rkey}_profile.npz').is_file():
            recs = [{'sequence_id': r.sequence_id, 'sequence': r.sequence[lo:hi], 'weight': weights_by_id[r.sequence_id]}
                    for r in train_recs for lo, hi in [region_slicer(r, rkey)]]
            build_region_hmm_profile(recs, rkey, profile_dir, kalign, hmmbuild, hmmalign)

    def _align(records, queries):
        by_id = {r.sequence_id: r for r in records}
        buckets = defaultdict(list)
        for qi, q in enumerate(queries):
            rkey = region_key_fn(q['panel']['region'])
            rec = by_id[q['record'].sequence_id]
            lo, hi = region_slicer(rec, rkey)
            buckets[rkey].append((qi, {'query_id': f'q{qi}', 'sequence': rec.sequence[lo:hi],
                                       'local_positions_0based': [p - lo for p in q['panel']['positions']]}))
        out, cov = {}, {}
        max_vid_q = np.zeros(len(queries), dtype=np.float64)
        for rkey, bucket in buckets.items():
            npz = np.load(profile_dir / f'{rkey}_profile.npz', allow_pickle=False)
            n_cols = int(npz['train_matrix'].shape[1])
            qm, sc = align_masked_queries_to_hmm([b[1] for b in bucket], profile_dir / f'{rkey}.hmm', n_cols, hmmalign)
            ids, qual, mvid, _ = compute_visible_identities(qm, npz['train_matrix'])
            for (qi, _), mv in zip(bucket, mvid):
                max_vid_q[qi] = float(mv)
            cov[rkey] = float(sum(int((c >= 0).sum()) for c in sc) / max(1, sum(len(c) for c in sc)))
            out[rkey] = {'q_indices': [b[0] for b in bucket], 'site_cols': sc, 'identities': ids,
                         'qualifying': qual, 'train_matrix': npz['train_matrix'],
                         'train_weights': npz['train_weights'], 'col_counts': npz['col_counts'],
                         'bg_probs': npz['bg_probs']}
        return out, cov, max_vid_q

    def _assemble(aligned, bounds, mode, lam, tau=0.0):
        full = np.empty((int(bounds[-1]), 20), dtype=np.float32)
        for b in aligned.values():
            arr = (score_global_profile_sites(b['col_counts'], b['bg_probs'], b['site_cols'], lam)
                   if mode == 'global' else
                   score_local_profile_sites(b['train_matrix'], b['train_weights'], b['col_counts'],
                                             b['bg_probs'], b['site_cols'], b['identities'],
                                             b['qualifying'], tau, lam)[0])
            off = 0
            for qi, cols in zip(b['q_indices'], b['site_cols']):
                m = len(cols)
                full[int(bounds[qi]):int(bounds[qi + 1])] = arr[off:off + m]
                off += m
        return full

    val_aligned, val_cov, val_mvid = _align(val_recs, val_queries)
    test_aligned, test_cov, test_mvid = _align(test_recs, test_queries)

    val_groups = sorted({q['record'].component for q in val_queries})
    g_q_idx = [[i for i, q in enumerate(val_queries) if q['record'].component == g] for g in val_groups]
    g_q_w = [np.asarray([val_queries[i]['panel']['weight'] for i in idx], dtype=np.float64) for idx in g_q_idx]

    def _val_loss(qnll):
        return float(np.mean([np.average(qnll[idx], weights=w) for idx, w in zip(g_q_idx, g_q_w)]))

    def _site_qnll(site_lp, labels, bounds):
        t = site_lp[np.arange(len(labels)), labels].astype(np.float64)
        return -np.add.reduceat(t, bounds[:-1]) / np.diff(bounds)

    best_glam = min(lambda_grid, key=lambda l: _val_loss(_site_qnll(_assemble(val_aligned, val_bounds, 'global', l), val_labels, val_bounds)))
    best_ltau, best_llam = min(
        [(t, l) for t in tau_grid for l in lambda_grid],
        key=lambda tl: _val_loss(_site_qnll(_assemble(val_aligned, val_bounds, 'local', tl[1], tl[0]), val_labels, val_bounds)),
    )
    val_pg = _assemble(val_aligned, val_bounds, 'global', best_glam)
    val_pl = _assemble(val_aligned, val_bounds, 'local', best_llam, best_ltau)

    def _fit_alpha(other_lp):
        return min(alpha_grid, key=lambda a: _val_loss(_site_qnll(_mixture_site_logp(esm_val_lp, other_lp, a), val_labels, val_bounds)))

    alpha_g = float(_fit_alpha(val_pg))
    alpha_l = float(_fit_alpha(val_pl))

    # Fit 2-parameter visible-identity gate alpha(q) = sigmoid(a * max_vis_id(q) + b) on validation
    val_esm_t = esm_val_lp[np.arange(len(val_labels)), val_labels].astype(np.float64)
    val_pl_t = val_pl[np.arange(len(val_labels)), val_labels].astype(np.float64)
    best_ab = min(
        [(a, b) for a in gate_a_grid for b in gate_b_grid],
        key=lambda ab: _val_loss(_apply_sigmoid_gate(val_mvid, val_esm_t, val_pl_t, val_bounds, ab[0], ab[1])),
    )

    test_pg = _assemble(test_aligned, test_bounds, 'global', best_glam)
    test_pl = _assemble(test_aligned, test_bounds, 'local', best_llam, best_ltau)
    test_esm_t = esm_test_lp[np.arange(len(test_labels)), test_labels].astype(np.float64)
    test_pl_t = test_pl[np.arange(len(test_labels)), test_labels].astype(np.float64)

    return {
        'fitted': {'global_lambda': float(best_glam), 'local_tau': float(best_ltau), 'local_lambda': float(best_llam),
                   'alpha_global': alpha_g, 'alpha_local': alpha_l,
                   'gate_a': float(best_ab[0]), 'gate_b': float(best_ab[1])},
        'coverage': {'validation': val_cov, 'test': test_cov},
        'val_site_log_probs': {'profile_global': val_pg, 'profile_local': val_pl},
        'test_site_log_probs': {'profile_global': test_pg, 'profile_local': test_pl},
        'test_max_vis_id': test_mvid,
        'test_query_nll': {
            'profile_global': _site_qnll(test_pg, test_labels, test_bounds),
            'profile_local': _site_qnll(test_pl, test_labels, test_bounds),
            'esm_plus_profile_global': _site_qnll(_mixture_site_logp(esm_test_lp, test_pg, alpha_g), test_labels, test_bounds),
            'esm_plus_profile_local': _site_qnll(_mixture_site_logp(esm_test_lp, test_pl, alpha_l), test_labels, test_bounds),
            'gated_esm_plus_profile_local': _apply_sigmoid_gate(test_mvid, test_esm_t, test_pl_t, test_bounds, best_ab[0], best_ab[1]),
        },
    }
