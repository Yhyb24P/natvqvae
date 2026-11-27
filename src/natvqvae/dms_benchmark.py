"""Experimental DMS variant-effect benchmarks: two-domain human MTHFR and Nudix hydrolase NUDT15."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import time
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .data import AA, load_fasta, load_yaml, sha256_file, stable_seed, write_json
from .evaluate import _bootstrap
from .family_profile import (
    DEFAULT_HMMALIGN,
    DEFAULT_HMMBUILD,
    DEFAULT_KALIGN,
    align_masked_queries_to_hmm,
    build_region_hmm_profile,
    compute_visible_identities,
    score_global_profile_sites,
    score_local_profile_sites,
)
from .fragment_comparison import _require
from .model import FrozenEncoder
from .multidomain_corpus import (
    _read_fasta_dedup,
    _read_mmseqs_tsv,
    _run_mmseqs_cluster70_80,
    _run_mmseqs_query_vs_target,
    download_uniprot_fasta,
)
from .residual_adapter import load_head_checkpoint, score_head_queries, train_generic_head
from .split_relations import reconstruct_components

AA_TO_IDX = {ch: i for i, ch in enumerate(AA)}
AA3_TO_1 = {
    'Ala': 'A', 'Cys': 'C', 'Asp': 'D', 'Glu': 'E', 'Phe': 'F',
    'Gly': 'G', 'His': 'H', 'Ile': 'I', 'Lys': 'K', 'Leu': 'L',
    'Met': 'M', 'Asn': 'N', 'Pro': 'P', 'Gln': 'Q', 'Arg': 'R',
    'Ser': 'S', 'Thr': 'T', 'Val': 'V', 'Trp': 'W', 'Tyr': 'Y',
}
HGVS_SINGLE_RE = re.compile(r'^p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})$')


@dataclass(frozen=True)
class SimpleRecord:
    sequence_id: str
    sequence: str
    component: str
    length: int


def parse_hgvs_single_missense(hgvs_pro):
    """Parse p.Arg123Gln -> (wt_1letter, pos_1based, mut_1letter), or None if not single missense."""
    if not hgvs_pro:
        return None
    m = HGVS_SINGLE_RE.match(hgvs_pro.strip())
    if not m:
        return None
    wt3, pos_s, mut3 = m.groups()
    if wt3 not in AA3_TO_1 or mut3 not in AA3_TO_1:
        return None
    wt, mut = AA3_TO_1[wt3], AA3_TO_1[mut3]
    if wt == mut:
        return None
    return wt, int(pos_s), mut


def download_mavedb_scores(urn, out_csv):
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if not out_csv.is_file():
        url = f'https://api.mavedb.org/api/v1/score-sets/{urn}/scores'
        req = urllib.request.Request(url, headers={'User-Agent': 'natvqvae-research/0.1'})
        with urllib.request.urlopen(req, timeout=60) as resp:
            out_csv.write_bytes(resp.read())
    return sha256_file(out_csv)


def download_uniprot_entry_sequence(accession, out_fasta):
    out_fasta = Path(out_fasta)
    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    if not out_fasta.is_file():
        url = f'https://rest.uniprot.org/uniprotkb/{accession}.fasta'
        req = urllib.request.Request(url, headers={'User-Agent': 'natvqvae-research/0.1'})
        with urllib.request.urlopen(req, timeout=30) as resp:
            out_fasta.write_bytes(resp.read())
    recs = load_fasta(out_fasta)
    return next(iter(recs.values())), sha256_file(out_fasta)


def load_experimental_dms_variants(csv_path, wt_sequence, score_column):
    """Load strictly experimentally measured single missense variants (never imputed NA rows)."""
    variants = []
    skipped_na = 0
    skipped_non_missense = 0
    mismatched_wt = 0
    with open(csv_path, newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            parsed = parse_hgvs_single_missense(row.get('hgvs_pro', ''))
            if parsed is None:
                skipped_non_missense += 1
                continue
            raw_val = (row.get(score_column) or '').strip()
            if not raw_val or raw_val.upper() == 'NA':
                skipped_na += 1
                continue
            try:
                val = float(raw_val)
            except ValueError:
                skipped_na += 1
                continue
            if not math.isfinite(val):
                skipped_na += 1
                continue
            wt, pos_1, mut = parsed
            if not (1 <= pos_1 <= len(wt_sequence)) or wt_sequence[pos_1 - 1] != wt:
                mismatched_wt += 1
                continue
            variants.append({'position_1based': pos_1, 'position_0based': pos_1 - 1,
                             'wt': wt, 'mut': mut, 'exp_score': val})
    return variants, {'loaded': len(variants), 'skipped_na_or_imputed': skipped_na,
                      'skipped_non_missense': skipped_non_missense, 'mismatched_wt': mismatched_wt}


def _spearman(x, y):
    from scipy.stats import rankdata
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float('nan')
    rx = rankdata(x, method='average')
    ry = rankdata(y, method='average')
    rx -= rx.mean()
    ry -= ry.mean()
    return float((rx * ry).sum() / math.sqrt(float((rx * rx).sum() * (ry * ry).sum())))


def position_bootstrap_spearman(variants, pred_scores, n_repeats=2000, seed=20261126):
    """Position-level cluster bootstrap for Spearman rho (accounts for within-site correlation)."""
    by_pos = defaultdict(list)
    for v, p in zip(variants, pred_scores):
        by_pos[v['position_0based']].append((v['exp_score'], float(p)))
    positions = sorted(by_pos)
    exp_all = [v['exp_score'] for v in variants]
    pred_all = [float(p) for p in pred_scores]
    point = _spearman(exp_all, pred_all)
    rng = np.random.default_rng(seed)
    pos_arrays = [np.asarray(by_pos[p], dtype=np.float64) for p in positions]
    boots = []
    for _ in range(n_repeats):
        draw = rng.integers(0, len(positions), size=len(positions))
        mat = np.concatenate([pos_arrays[i] for i in draw], axis=0)
        r = _spearman(mat[:, 0], mat[:, 1])
        if math.isfinite(r):
            boots.append(r)
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (float('nan'), float('nan'))
    return {'spearman': point, 'ci95': [float(lo), float(hi)],
            'n_variants': len(variants), 'n_positions': len(positions)}


def position_bootstrap_spearman_diff(variants, pred_a, pred_b, n_repeats=2000, seed=20261126):
    """Paired position-level bootstrap for Spearman(a) - Spearman(b)."""
    by_pos = defaultdict(list)
    for v, pa, pb in zip(variants, pred_a, pred_b):
        by_pos[v['position_0based']].append((v['exp_score'], float(pa), float(pb)))
    positions = sorted(by_pos)
    exp_all = [v['exp_score'] for v in variants]
    point = _spearman(exp_all, pred_a) - _spearman(exp_all, pred_b)
    rng = np.random.default_rng(seed)
    pos_arrays = [np.asarray(by_pos[p], dtype=np.float64) for p in positions]
    boots = []
    for _ in range(n_repeats):
        draw = rng.integers(0, len(positions), size=len(positions))
        mat = np.concatenate([pos_arrays[i] for i in draw], axis=0)
        d = _spearman(mat[:, 0], mat[:, 1]) - _spearman(mat[:, 0], mat[:, 2])
        if math.isfinite(d):
            boots.append(d)
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (float('nan'), float('nan'))
    return {'diff': float(point), 'ci95': [float(lo), float(hi)]}


def _curate_dms_family(target_name, wt_seq, fam_cfg, raw_dir, work_dir, mmseqs_bin, threads=8):
    """Download natural homologs, exclude WT near-duplicates >= max_wt_identity, cluster 70/80, split train/val."""
    raw_dir = Path(raw_dir)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_fasta = raw_dir / f'{target_name}_homologs.fasta'
    download_uniprot_fasta(fam_cfg['uniprot_query'], raw_fasta)
    seqs, _, fcounts = _read_fasta_dedup(raw_fasta, int(fam_cfg['min_length']), int(fam_cfg['max_length']))

    # Fast 2-step MMseqs2: (1) WT vs all homologs (takes ~1s), (2) 70/80 clustering on eligible homologs (~3s)
    wt_id = f'WT_{target_name}'
    wt_fasta = work_dir / 'wt_query.fasta'
    wt_fasta.write_text(f'>{wt_id}\n{wt_seq}\n')
    hom_fasta = work_dir / 'homologs_all.fasta'
    with hom_fasta.open('w') as handle:
        for uid in sorted(seqs):
            if seqs[uid] != wt_seq:
                handle.write(f'>{uid}\n{seqs[uid]}\n')
    wt_tsv = _run_mmseqs_query_vs_target(mmseqs_bin, wt_fasta, hom_fasta, work_dir / 'mmseqs_wt', 'wt_hits', threads=threads)
    wt_hits = _read_mmseqs_tsv(wt_tsv)

    max_wt_id = float(fam_cfg.get('max_wt_identity', 0.90))
    wt_near = set()
    wt_ident_map = {}
    for row in wt_hits:
        fid = float(row['fident'])
        tid = row['target']
        if tid not in wt_ident_map or fid > wt_ident_map[tid]:
            wt_ident_map[tid] = fid
        if fid >= max_wt_id:
            wt_near.add(tid)

    # Keep only sequences with recognizable homology to WT (>= 0.25 id) and < max_wt_id
    eligible_ids = sorted(uid for uid in seqs if seqs[uid] != wt_seq and uid not in wt_near and wt_ident_map.get(uid, 0.0) >= 0.25)
    elig_fasta = work_dir / 'eligible_homologs.fasta'
    with elig_fasta.open('w') as handle:
        for uid in eligible_ids:
            handle.write(f'>{uid}\n{seqs[uid]}\n')
    comp_map = _run_mmseqs_cluster70_80(mmseqs_bin, elig_fasta, work_dir / 'mmseqs_70_80', 'clust', threads=threads)
    for uid in eligible_ids:
        comp_map.setdefault(uid, uid)
    by_comp = defaultdict(list)
    for uid, comp in comp_map.items():
        by_comp[comp].append(uid)

    # Deterministic balanced subsample up to max_total_sequences
    max_per_comp = int(fam_cfg.get('max_per_component', 20))
    max_total = int(fam_cfg.get('max_total_sequences', 1600))
    selected = []
    for comp in sorted(by_comp):
        members = sorted(by_comp[comp])[:max_per_comp]
        if len(selected) + len(members) <= max_total or len(by_comp) <= 100:
            selected.extend(members)
        if len(selected) >= max_total:
            break
    # 90% train / 10% validation by component (for selecting checkpoint & profile hyperparams cleanly)
    sel_comps = sorted({comp_map[u] for u in selected})
    rng = np.random.default_rng(stable_seed(20261126, target_name, 'val_split'))
    perm = list(rng.permutation(sel_comps))
    n_val_c = max(5, round(0.10 * len(sel_comps)))
    val_comps = set(perm[:n_val_c])
    train_recs = [SimpleRecord(u, seqs[u], comp_map[u], len(seqs[u])) for u in selected if comp_map[u] not in val_comps]
    val_recs = [SimpleRecord(u, seqs[u], comp_map[u], len(seqs[u])) for u in selected if comp_map[u] in val_comps]

    # Measure domain-specific nearest-training-neighbor identity to WT (if domains specified)
    wt_nearest = {'full_length': max((wt_ident_map.get(r.sequence_id, 0.0) for r in train_recs), default=0.0)}
    train_fa = work_dir / 'train_seqs.fasta'
    with train_fa.open('w') as handle:
        for r in train_recs:
            handle.write(f'>{r.sequence_id}\n{r.sequence}\n')
    for dom_name, (lo1, hi1) in fam_cfg.get('domains_1based', {}).items():
        dom_q = work_dir / f'wt_{dom_name}.fasta'
        dom_q.write_text(f'>WT_DOM\n{wt_seq[lo1 - 1:hi1]}\n')
        dtsv = _run_mmseqs_query_vs_target(mmseqs_bin, dom_q, train_fa, work_dir / f'mmseqs_{dom_name}', dom_name, threads=threads)
        dhits = _read_mmseqs_tsv(dtsv)
        best_d = 0.0
        for row in dhits:
            if float(row['qcov']) >= 0.80:
                best_d = max(best_d, float(row['fident']))
        wt_nearest[dom_name] = float(best_d)

    return train_recs, val_recs, {
        'raw_counts': fcounts, 'excluded_wt_near': len(wt_near), 'max_wt_identity': max_wt_id,
        'train_sequences': len(train_recs), 'train_components': len({r.component for r in train_recs}),
        'val_sequences': len(val_recs), 'val_components': len({r.component for r in val_recs}),
        'wt_nearest_training_identity': wt_nearest,
    }


def _single_site_mask_panels(rec, seed):
    panels = []
    for frac in (0.08, 0.15, 0.25):
        name = f'random_{frac:.2f}'
        rng = np.random.default_rng(stable_seed(seed, rec.sequence_id, name))
        k = max(1, round(rec.length * frac))
        sites = sorted(map(int, rng.choice(rec.length, k, replace=False)))
        panels.append({'panel': name, 'region': 'random', 'positions': sites, 'weight': 1.0 / 3.0})
    return panels


def run_dms_benchmark(config_path, output, device=None):
    """Run MTHFR (catalytic vs regulatory) and NUDT15 (activity & stability) experimental DMS benchmarks."""
    config = load_yaml(config_path)
    output = Path(output)
    if (output / 'summary.json').exists():
        raise FileExistsError(f'DMS benchmark already completed in: {output}')
    output.mkdir(parents=True, exist_ok=True)

    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    encoder = FrozenEncoder(config['esm_model'], device=device)
    tools = config.get('tools', {})
    mmseqs = tools.get('mmseqs', '/home/yhshy/miniconda3/envs/nad_data/bin/mmseqs')
    kalign = tools.get('kalign', DEFAULT_KALIGN)
    hmmbuild = tools.get('hmmbuild', DEFAULT_HMMBUILD)
    hmmalign = tools.get('hmmalign', DEFAULT_HMMALIGN)
    threads = int(tools.get('threads', 8))
    seeds = [int(s) for s in config['seeds']]
    model_cfg = dict(config['model'])
    train_base = dict(config['training'])
    weight_root = Path(config['weight_root'])
    raw_root = Path(config['raw_root'])
    boot_repeats = int(config.get('bootstrap_repeats', 2000))
    boot_seed = int(config.get('bootstrap_seed', 20261126))
    # Use the NatV validation-frozen 2-parameter visible-identity gate (a=5.0, b=-3.0) as zero-refit transfer test
    # AND also fit family validation alpha cleanly!
    transfer_gate_a = float(config.get('transfer_gate_a', 5.0))
    transfer_gate_b = float(config.get('transfer_gate_b', -3.0))

    started = time.monotonic()
    benchmark_results = {}

    for target_name, tcfg in config['targets'].items():
        t_out = output / target_name
        t_out.mkdir(parents=True, exist_ok=True)
        t_raw = raw_root / target_name
        print(json.dumps({'dms_target': target_name, 'stage': 'download_and_curate'}), flush=True)
        wt_seq, wt_sha = download_uniprot_entry_sequence(tcfg['uniprot_accession'], t_raw / f'{target_name}_wt.fasta')
        train_recs, val_recs, fam_meta = _curate_dms_family(
            target_name, wt_seq, tcfg, t_raw, t_out / 'family_data', mmseqs, threads=threads)
        print(json.dumps({'dms_target': target_name, 'stage': 'build_profile',
                          'train_seqs': len(train_recs), 'val_seqs': len(val_recs),
                          'wt_nearest': fam_meta['wt_nearest_training_identity']}), flush=True)

        # Component weights for training
        cc = Counter(r.component for r in train_recs)
        w_map = {r.sequence_id: (len(train_recs) / len(cc)) / cc[r.component] for r in train_recs}

        # 1) Build training-only full-length HMM profile (reuse if already built on resume)
        prof_dir = t_out / 'profile'
        if not ((prof_dir / 'full_length_profile.npz').is_file() and (prof_dir / 'full_length.hmm').is_file()):
            prof_recs = [{'sequence_id': r.sequence_id, 'sequence': r.sequence, 'weight': w_map[r.sequence_id]}
                         for r in train_recs]
            build_region_hmm_profile(prof_recs, 'full_length', prof_dir, kalign, hmmbuild, hmmalign)
        npz = np.load(prof_dir / 'full_length_profile.npz', allow_pickle=False)
        n_cols = int(npz['train_matrix'].shape[1])

        # 2) Train Scratch Deterministic & ResidualConditionalModel on natural homologs (no DMS labels ever seen!)
        mask_seed = int(config.get('mask_seed', 7401))
        val_queries = [{'record': r, 'panel': p, 'weight': 1.0} for r in val_recs for p in _single_site_mask_panels(r, mask_seed)]
        tr_panels = {r.sequence_id: _single_site_mask_panels(r, mask_seed) for r in train_recs}

        def _tr_fn(epoch, s_val):
            rng = np.random.default_rng(stable_seed(s_val, target_name, 'order', epoch))
            qs = []
            for r in train_recs:
                ps = tr_panels[r.sequence_id]
                qs.append({'record': r, 'panel': ps[int(rng.integers(0, len(ps)))]})
            return [qs[i] for i in rng.permutation(len(qs))]

        trained_models = {'deterministic': [], 'residual': []}
        for arm in ('deterministic', 'residual'):
            for seed in seeds:
                run_id = f'{target_name}_{arm}_seed{seed}'
                run_out = t_out / 'training' / run_id
                sum_file = run_out / 'training_summary.json'
                if sum_file.is_file():
                    ts = json.loads(sum_file.read_text())
                    best = ts['checkpoints']['best']
                    _require(sha256_file(best['path']) == best['sha256'], f'DMS checkpoint changed: {run_id}')
                    print(json.dumps({'dms_target': target_name, 'reused_checkpoint': run_id}), flush=True)
                else:
                    tc = {**train_base, 'seed': seed}
                    if arm == 'deterministic':
                        tc['delta_l2_weight'] = 0.0
                    ts = train_generic_head(
                        arm, train_recs, val_queries, _tr_fn, w_map, model_cfg, tc, encoder,
                        weight_root / target_name / run_id, run_out, device)
                mdl, _ = load_head_checkpoint(ts['checkpoints']['best']['path'], device)
                trained_models[arm].append(mdl)

        # 3) Compute single-site masked 20AA log-probs for EVERY position 0..L-1 of WT sequence ONCE!
        # (Exact single-site marginal scoring: mask ONLY position i -> zero leakage, fast: L forward passes!)
        L = len(wt_seq)
        wt_rec = SimpleRecord(f'WT_{target_name}', wt_seq, 'WT', L)
        pos_queries = [{'record': wt_rec, 'panel': {'panel': f'pos_{i}', 'region': 'single', 'positions': [i], 'weight': 1.0}}
                       for i in range(L)]

        # ESM-2 + neural models single-site 20AA log-probs (L, 20) via ONE shared ESM-2 forward pass
        from .residual_adapter import _encode_batch_generic, forward_head_target_logits
        esm_chunks = []
        det_chunks = [[] for _ in trained_models['deterministic']]
        res_chunks = [[] for _ in trained_models['residual']]
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                                    enabled=device.type == 'cuda'):
            for start in range(0, len(pos_queries), 16):
                batch = pos_queries[start:start + 16]
                context, esm_logp, valid, mask, t_labels = _encode_batch_generic(batch, encoder, device)
                for mi, m in enumerate(trained_models['deterministic']):
                    logits, _, use, indices = forward_head_target_logits(m, context, esm_logp, valid, mask, t_labels)
                    det_chunks[mi].append(logits.float().log_softmax(-1)[use].cpu().numpy())
                    if mi == 0:
                        esm_t = esm_logp.float().gather(1, indices[..., None].expand(-1, -1, 20))
                        esm_chunks.append(esm_t[use].float().cpu().numpy())
                for mi, m in enumerate(trained_models['residual']):
                    logits, _, use, _ = forward_head_target_logits(m, context, esm_logp, valid, mask, t_labels)
                    res_chunks[mi].append(logits.float().log_softmax(-1)[use].cpu().numpy())
        esm_lp = np.concatenate(esm_chunks, axis=0)
        det_lps = [np.concatenate(c, axis=0) for c in det_chunks]
        res_lps = [np.concatenate(c, axis=0) for c in res_chunks]

        # Profile single-site 20AA log-probs (strictly masking site i to 'X' before hmmalign!)
        prof_q_specs = [{'query_id': f'p{i}', 'sequence': wt_seq, 'local_positions_0based': [i]} for i in range(L)]
        qm, sc = align_masked_queries_to_hmm(prof_q_specs, prof_dir / 'full_length.hmm', n_cols, hmmalign)

        # Fit (lambda, tau) on natural validation sequences (NOT on DMS labels!)
        val_prof_specs = [{'query_id': f'v{qi}', 'sequence': q['record'].sequence,
                           'local_positions_0based': q['panel']['positions']}
                          for qi, q in enumerate(val_queries)]
        v_qm, v_sc = align_masked_queries_to_hmm(val_prof_specs, prof_dir / 'full_length.hmm', n_cols, hmmalign)
        v_ids, v_qual, _, _ = compute_visible_identities(v_qm, npz['train_matrix'])
        v_lbls = np.asarray([AA_TO_IDX[q['record'].sequence[p]] for q in val_queries for p in q['panel']['positions']])
        v_bounds = np.cumsum([0, *[len(q['panel']['positions']) for q in val_queries]])

        def _val_nll(lp):
            t = lp[np.arange(len(v_lbls)), v_lbls].astype(np.float64)
            return float((-np.add.reduceat(t, v_bounds[:-1]) / np.diff(v_bounds)).mean())

        lam_grid = [0.5, 2.0, 5.0, 15.0, 50.0]
        tau_grid = [5.0, 10.0, 20.0, 35.0, 50.0]
        best_glam = min(lam_grid, key=lambda l: _val_nll(score_global_profile_sites(npz['col_counts'], npz['bg_probs'], v_sc, l)))
        best_ltau, best_llam = min(
            [(t, l) for t in tau_grid for l in lam_grid],
            key=lambda tl: _val_nll(score_local_profile_sites(npz['train_matrix'], npz['train_weights'],
                                                              npz['col_counts'], npz['bg_probs'],
                                                              v_sc, v_ids, v_qual, tl[0], tl[1])[0]),
        )

        pg_wt_lp = score_global_profile_sites(npz['col_counts'], npz['bg_probs'], sc, best_glam)
        # Compute domain-local visible identities & local PSSM when multiple domains are defined (e.g. MTHFR)
        domains = tcfg.get('domains_1based', {'full': [1, L]})
        pl_wt_lp = np.zeros_like(pg_wt_lp)
        max_vid = np.zeros(L, dtype=np.float64)
        dom_vis_medians = {}
        if len(domains) > 1:
            for dom_name, (lo1, hi1) in domains.items():
                pos_idx = list(range(lo1 - 1, hi1))
                dom_cols = sorted({int(sc[p][0]) for p in pos_idx if sc[p][0] >= 0})
                if dom_cols:
                    d_ids, d_qual, d_max_vid, _ = compute_visible_identities(
                        qm[pos_idx][:, dom_cols], npz['train_matrix'][:, dom_cols])
                else:
                    d_ids, d_qual, d_max_vid, _ = compute_visible_identities(qm[pos_idx], npz['train_matrix'])
                d_pl, _ = score_local_profile_sites(
                    npz['train_matrix'], npz['train_weights'], npz['col_counts'], npz['bg_probs'],
                    [sc[p] for p in pos_idx], d_ids, d_qual, best_ltau, best_llam)
                pl_wt_lp[pos_idx] = d_pl
                max_vid[pos_idx] = d_max_vid
                dom_vis_medians[dom_name] = float(np.median(d_max_vid))
        else:
            ids_mat, qual_mat, max_vid, _ = compute_visible_identities(qm, npz['train_matrix'])
            pl_wt_lp, _ = score_local_profile_sites(npz['train_matrix'], npz['train_weights'],
                                                    npz['col_counts'], npz['bg_probs'],
                                                    sc, ids_mat, qual_mat, best_ltau, best_llam)
            for dom_name in domains:
                dom_vis_medians[dom_name] = float(np.median(max_vid))
        mapped_frac = float(np.mean([c[0] >= 0 for c in sc]))

        # Assemble 20AA log-prob tables (L, 20) for all scoring methods
        def _mix(a, b, alpha=0.5):
            return np.logaddexp(math.log(1.0 - alpha) + a.astype(np.float64),
                                math.log(alpha) + b.astype(np.float64))

        # Average log-probs across seeds (or evaluate per-seed delta_logp and average scores — we average delta_logp across seeds!)
        # For visibility-gated mixture, compute per-position gate from max_vid[i] (or domain-specific if domains defined)
        gate_alpha = 1.0 / (1.0 + np.exp(-np.clip(transfer_gate_a * max_vid + transfer_gate_b, -30.0, 30.0)))
        gated_pl_lp = np.logaddexp(np.log(1.0 - gate_alpha)[:, None] + esm_lp.astype(np.float64),
                                   np.log(gate_alpha)[:, None] + pl_wt_lp.astype(np.float64))

        method_tables = {
            'esm': [esm_lp.astype(np.float64)],
            'profile_global': [pg_wt_lp.astype(np.float64)],
            'profile_local': [pl_wt_lp.astype(np.float64)],
            'esm_plus_profile_global': [_mix(esm_lp, pg_wt_lp, 0.5)],
            'esm_plus_profile_local': [_mix(esm_lp, pl_wt_lp, 0.5)],
            'gated_esm_plus_profile_local': [gated_pl_lp],
            'deterministic': [lp.astype(np.float64) for lp in det_lps],
            'esm_plus_deterministic': [_mix(esm_lp, lp, 0.5) for lp in det_lps],
            'residual': [lp.astype(np.float64) for lp in res_lps],
        }
        np.savez_compressed(t_out / 'wt_single_site_log_probs.npz',
                            esm=esm_lp, profile_global=pg_wt_lp, profile_local=pl_wt_lp,
                            gated_esm_plus_profile_local=gated_pl_lp.astype(np.float32),
                            max_vis_id=max_vid.astype(np.float32))

        # 4) Download and evaluate all configured experimental MaveDB score sets
        assay_results = {}
        domains = tcfg.get('domains_1based', {'full': [1, L]})
        for assay in tcfg['assays']:
            a_name = assay['name']
            urn = assay['urn']
            col = assay['score_column']
            csv_path = t_raw / f'{a_name}_{urn.replace(":", "_")}.csv'
            csv_sha = download_mavedb_scores(urn, csv_path)
            variants, load_stats = load_experimental_dms_variants(csv_path, wt_seq, col)
            _require(len(variants) >= 100, f'Too few experimentally measured variants in {a_name}: {load_stats}')

            # Precompute delta_logp for every method (averaged across seeds if multi-seed)
            method_preds = {}
            for m, tables in method_tables.items():
                seed_preds = []
                for tbl in tables:
                    vals = [float(tbl[v['position_0based'], AA_TO_IDX[v['mut']]] -
                                  tbl[v['position_0based'], AA_TO_IDX[v['wt']]]) for v in variants]
                    seed_preds.append(vals)
                method_preds[m] = np.mean(seed_preds, axis=0)

            dom_evals = {}
            for dom_name, (lo1, hi1) in domains.items():
                idx = [i for i, v in enumerate(variants) if lo1 <= v['position_1based'] <= hi1]
                sub_v = [variants[i] for i in idx]
                sub_res = {'methods': {}, 'contrasts': {}}
                for m, preds in method_preds.items():
                    sub_res['methods'][m] = position_bootstrap_spearman(
                        sub_v, preds[idx], n_repeats=boot_repeats, seed=boot_seed)
                for left, right in (
                    ('esm_plus_profile_local', 'esm'),
                    ('gated_esm_plus_profile_local', 'esm'),
                    ('esm_plus_deterministic', 'esm'),
                    ('residual', 'esm'),
                    ('residual', 'esm_plus_profile_local'),
                    ('esm_plus_deterministic', 'esm_plus_profile_local'),
                    ('residual', 'esm_plus_deterministic'),
                ):
                    sub_res['contrasts'][f'{left}_minus_{right}'] = position_bootstrap_spearman_diff(
                        sub_v, method_preds[left][idx], method_preds[right][idx],
                        n_repeats=boot_repeats, seed=boot_seed)
                dom_evals[dom_name] = sub_res

            assay_results[a_name] = {
                'urn': urn, 'primary': bool(assay.get('primary', False)),
                'score_column': col, 'csv_sha256': csv_sha,
                'load_stats': load_stats, 'domains': dom_evals,
            }

        benchmark_results[target_name] = {
            'uniprot_accession': tcfg['uniprot_accession'], 'wt_length': L, 'wt_sha256': wt_sha,
            'family': fam_meta,
            'profile_hyperparams': {'global_lambda': best_glam, 'local_tau': best_ltau,
                                    'local_lambda': best_llam, 'wt_mapped_fraction': mapped_frac,
                                    'wt_median_max_visible_identity': float(np.median(max_vid)),
                                    'domain_median_max_visible_identity': dom_vis_medians},
            'assays': assay_results,
        }
        write_json(t_out / 'summary.json', benchmark_results[target_name])

    full_summary = {'status': 'COMPLETED', 'targets': benchmark_results,
                    'seconds': time.monotonic() - started, 'code_sha256': sha256_file(Path(__file__))}
    write_json(output / 'summary.json', full_summary)

    # Render concise REPORT.md
    lines = ['# 公开实测深度突变扫描（MTHFR + NUDT15）验证报告', '',
             '严格仅保留实际实验测定错义变异（MTHFR 使用 `exp.score` 并排除所有 `NA`/插补行），MTHFR 按催化域与调控域分域报告、采用残基位点级 bootstrap 95% 区间。', '']
    for tname, tres in benchmark_results.items():
        lines.append(f'## {tname}（UniProt `{tres["uniprot_accession"]}`，{tres["wt_length"]} aa）')
        fm = tres['family']
        lines.append(f'- 天然家族训练集：{fm["train_sequences"]} 条 / {fm["train_components"]} 组（排除与 WT ≥{int(100*fm["max_wt_identity"])}% 序列 {fm["excluded_wt_near"]} 条）')
        lines.append(f'- WT 各域到训练集最近邻一致率：`{json.dumps(fm["wt_nearest_training_identity"])}`；HMM match 列映射率 `{tres["profile_hyperparams"]["wt_mapped_fraction"]:.4f}`\n')
        for aname, ares in tres['assays'].items():
            tag = '【主终点】' if ares['primary'] else '【补充条件】'
            lines.append(f'### {aname} {tag}（`{ares["urn"]}`，有效实测单突变 {ares["load_stats"]["loaded"]} 条，剔除 NA/插补 {ares["load_stats"]["skipped_na_or_imputed"]} 条）')
            for dname, dres in ares['domains'].items():
                lines.append(f'\n**区域：{dname}**（{dres["methods"]["esm"]["n_variants"]} 变异 / {dres["methods"]["esm"]["n_positions"]} 位点）')
                lines.append('| 方法 | Spearman ρ | 95% 位点 bootstrap 区间 |')
                lines.append('|---|---:|---|')
                for m in ('esm', 'profile_global', 'profile_local', 'esm_plus_profile_global',
                          'esm_plus_profile_local', 'gated_esm_plus_profile_local',
                          'deterministic', 'esm_plus_deterministic', 'residual'):
                    mv = dres['methods'][m]
                    lines.append(f'| {m} | {mv["spearman"]:+.4f} | [{mv["ci95"][0]:+.4f}, {mv["ci95"][1]:+.4f}] |')
                lines.append('')
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'status': 'COMPLETED', 'output': str(output), 'seconds': full_summary['seconds']}


def _within_and_between_position_metrics(variants, preds, wt_nll_by_pos, min_within_n=5,
                                         n_repeats=2000, seed=20261126):
    """Decompose DMS correlation into between-position sensitivity and within-position AA ranking.

    Also computes WT single-site masked recovery NLL on the exact same measured positions,
    with position-cluster bootstrap 95% CIs across all four metrics.
    """
    by_pos = defaultdict(list)
    for v, p in zip(variants, preds):
        by_pos[int(v['position_0based'])].append((float(p), float(v['exp_score'])))
    pos_list = sorted(by_pos.keys())
    pos_mean_pred = np.asarray([np.mean([a for a, _ in by_pos[p]]) for p in pos_list], dtype=np.float64)
    pos_mean_exp = np.asarray([np.mean([b for _, b in by_pos[p]]) for p in pos_list], dtype=np.float64)
    pos_wt_nll = np.asarray([float(wt_nll_by_pos[p]) for p in pos_list], dtype=np.float64)

    within_vals = []
    within_pos = []
    for p in pos_list:
        vals = by_pos[p]
        if len(vals) >= min_within_n:
            a = np.asarray([x[0] for x in vals], dtype=np.float64)
            b = np.asarray([x[1] for x in vals], dtype=np.float64)
            if np.std(a) > 1e-12 and np.std(b) > 1e-12:
                within_vals.append(_spearman(a, b))
                within_pos.append(p)
    within_arr = np.asarray(within_vals, dtype=np.float64)

    overall = position_bootstrap_spearman(variants, preds, n_repeats=n_repeats, seed=seed)
    rng = np.random.default_rng(seed)
    n_p = len(pos_list)
    idx_p = rng.integers(0, n_p, size=(n_repeats, n_p))
    wt_boot = pos_wt_nll[idx_p].mean(axis=1)
    between_boot = np.asarray([_spearman(pos_mean_pred[row], pos_mean_exp[row]) for row in idx_p], dtype=np.float64)

    n_w = len(within_arr)
    if n_w > 0:
        idx_w = rng.integers(0, n_w, size=(n_repeats, n_w))
        within_boot = within_arr[idx_w].mean(axis=1)
        w_mean = float(within_arr.mean())
        w_med = float(np.median(within_arr))
        w_ci = [float(np.percentile(within_boot, 2.5)), float(np.percentile(within_boot, 97.5))]
    else:
        w_mean, w_med, w_ci = float('nan'), float('nan'), [float('nan'), float('nan')]

    return {
        'n_variants': overall['n_variants'],
        'n_positions': n_p,
        'n_within_positions': n_w,
        'wt_recovery_nll': float(pos_wt_nll.mean()),
        'wt_recovery_nll_ci95': [float(np.percentile(wt_boot, 2.5)), float(np.percentile(wt_boot, 97.5))],
        'overall_spearman': overall['spearman'],
        'overall_ci95': overall['ci95'],
        'between_position_spearman': float(_spearman(pos_mean_pred, pos_mean_exp)),
        'between_position_ci95': [float(np.percentile(between_boot, 2.5)), float(np.percentile(between_boot, 97.5))],
        'within_position_spearman_mean': w_mean,
        'within_position_spearman_median': w_med,
        'within_position_ci95': w_ci,
        'per_position': {
            p: {
                'wt_nll': float(wt_nll_by_pos[p]),
                'mean_pred': float(pos_mean_pred[i]),
                'mean_exp': float(pos_mean_exp[i]),
                'n_variants': len(by_pos[p]),
                'within_spearman': (float(within_arr[within_pos.index(p)]) if p in within_pos else None),
            }
            for i, p in enumerate(pos_list)
        },
    }


def _paired_within_position_diff(variants, preds_a, preds_b, wt_nll_a, wt_nll_b, min_within_n=5,
                                 n_repeats=2000, seed=20261126):
    """Paired position-bootstrap diffs for WT NLL, overall rho, between-pos rho, and within-pos rho."""
    by_p = defaultdict(list)
    for v, pa, pb in zip(variants, preds_a, preds_b):
        by_p[int(v['position_0based'])].append((float(pa), float(pb), float(v['exp_score'])))
    pos_list = sorted(by_p.keys())
    wt_d = np.asarray([float(wt_nll_a[p] - wt_nll_b[p]) for p in pos_list], dtype=np.float64)
    pm_a = np.asarray([np.mean([x[0] for x in by_p[p]]) for p in pos_list], dtype=np.float64)
    pm_b = np.asarray([np.mean([x[1] for x in by_p[p]]) for p in pos_list], dtype=np.float64)
    pm_e = np.asarray([np.mean([x[2] for x in by_p[p]]) for p in pos_list], dtype=np.float64)
    w_diffs = []
    for p in pos_list:
        vals = by_p[p]
        if len(vals) >= min_within_n:
            a = np.asarray([x[0] for x in vals], dtype=np.float64)
            b = np.asarray([x[1] for x in vals], dtype=np.float64)
            e = np.asarray([x[2] for x in vals], dtype=np.float64)
            if np.std(a) > 1e-12 and np.std(b) > 1e-12 and np.std(e) > 1e-12:
                w_diffs.append(_spearman(a, e) - _spearman(b, e))
    w_arr = np.asarray(w_diffs, dtype=np.float64)

    ov_diff = position_bootstrap_spearman_diff(variants, preds_a, preds_b, n_repeats=n_repeats, seed=seed)
    rng = np.random.default_rng(seed)
    idx_p = rng.integers(0, len(pos_list), size=(n_repeats, len(pos_list)))
    wt_b = wt_d[idx_p].mean(axis=1)
    bet_b = np.asarray([_spearman(pm_a[r], pm_e[r]) - _spearman(pm_b[r], pm_e[r]) for r in idx_p], dtype=np.float64)
    w_boot = _bootstrap(w_arr, n_repeats, seed) if len(w_arr) > 0 else {'mean': float('nan'), 'ci95': [float('nan'), float('nan')]}
    return {
        'wt_nll_diff': float(wt_d.mean()),
        'wt_nll_ci95': [float(np.percentile(wt_b, 2.5)), float(np.percentile(wt_b, 97.5))],
        'overall_diff': ov_diff['diff'],
        'overall_ci95': ov_diff['ci95'],
        'between_pos_diff': float(_spearman(pm_a, pm_e) - _spearman(pm_b, pm_e)),
        'between_pos_ci95': [float(np.percentile(bet_b, 2.5)), float(np.percentile(bet_b, 97.5))],
        'within_pos_diff': w_boot['mean'],
        'within_pos_ci95': w_boot['ci95'],
    }


def run_dms_dissociation_and_models(config_path, output, dms_dir='data/results/evaluation/dms_benchmarks',
                                    backbone_config_path='config/backbone_and_structure_checks.yaml', device=None):
    """Same-protein WT recovery vs DMS dissociation + between/within-position decomposition + ESMC-6B & MSA-Pairformer."""
    from .backbone_and_structure_checks import score_esmc6b_queries, score_msa_pairformer_queries

    cfg = load_yaml(config_path)
    bb_cfg = load_yaml(backbone_config_path)
    dms_dir = Path(dms_dir)
    out = Path(output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'DMS dissociation output already contains files: {out}')
    out.mkdir(parents=True, exist_ok=True)

    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    raw_root = Path(cfg['raw_root'])
    weight_root = Path(cfg['weight_root'])
    seeds = [int(s) for s in cfg['seeds']]
    boot_repeats = int(cfg.get('bootstrap_repeats', 2000))
    boot_seed = int(cfg.get('bootstrap_seed', 20261126))
    tools_cfg = cfg.get('tools', {})
    hmmalign_bin = tools_cfg.get('hmmalign', DEFAULT_HMMALIGN)
    k_homologs = int(bb_cfg.get('msa_pairformer_k', 64))

    started = time.monotonic()
    assay_display = {
        'WT_25ug_folate': 'MTHFR yeast complementation (25 ug/ml folate, primary)',
        'WT_100ug_folate': 'MTHFR yeast complementation (100 ug/ml folate)',
        'WT_12ug_folate': 'MTHFR yeast complementation (12 ug/ml folate)',
        'NUDT15_activity': 'NUDT15 thiopurine cytotoxicity screen (00000055-b-1)',
        'NUDT15_stability': 'NUDT15 VAMP-seq protein abundance (00000055-a-1)',
    }

    target_results = {}
    all_distinct_variants = set()
    variant_assay_records = 0

    for tname, tcfg in cfg['targets'].items():
        t_out = out / tname
        t_out.mkdir(parents=True, exist_ok=True)
        t_raw = raw_root / tname
        wt_seq = next(iter(load_fasta(t_raw / f'{tname}_wt.fasta').values()))
        L = len(wt_seq)
        saved = np.load(dms_dir / tname / 'wt_single_site_log_probs.npz', allow_pickle=False)
        esm_lp = saved['esm'].astype(np.float64)
        pg_lp = saved['profile_global'].astype(np.float64)
        pl_lp = saved['profile_local'].astype(np.float64)
        gated_lp = saved['gated_esm_plus_profile_local'].astype(np.float64)

        # Reload exact trained deterministic & residual 2-seed checkpoints (zero retraining)
        encoder = FrozenEncoder(cfg['esm_model'], device=device)
        wt_rec = SimpleRecord(f'{tname}_WT', wt_seq, 'WT', L)
        single_qs = [{'record': wt_rec, 'panel': {'panel': f'site_{p}', 'region': 'single', 'positions': [p], 'weight': 1.0}}
                     for p in range(L)]
        det_models = [load_head_checkpoint(weight_root / tname / f'{tname}_deterministic_seed{s}' / 'best.pt', device)[0]
                      for s in seeds]
        res_models = [load_head_checkpoint(weight_root / tname / f'{tname}_residual_seed{s}' / 'best.pt', device)[0]
                      for s in seeds]
        det_lps, res_lps = [], []
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            from .residual_adapter import _encode_batch_generic, forward_head_target_logits
            det_chunks = [[] for _ in det_models]
            res_chunks = [[] for _ in res_models]
            for start in range(0, L, 16):
                batch = single_qs[start:start + 16]
                ctx, elp, val_m, msk, lbl = _encode_batch_generic(batch, encoder, device)
                for mi, m in enumerate(det_models):
                    lg, _, use, _ = forward_head_target_logits(m, ctx, elp, val_m, msk, lbl)
                    det_chunks[mi].append(lg.float().log_softmax(-1)[use].cpu().numpy())
                for mi, m in enumerate(res_models):
                    lg, _, use, _ = forward_head_target_logits(m, ctx, elp, val_m, msk, lbl)
                    res_chunks[mi].append(lg.float().log_softmax(-1)[use].cpu().numpy())
            det_lps = [np.concatenate(c, axis=0).astype(np.float64) for c in det_chunks]
            res_lps = [np.concatenate(c, axis=0).astype(np.float64) for c in res_chunks]
        del encoder, det_models, res_models
        if device.type == 'cuda':
            torch.cuda.empty_cache()

        # Score MSA-Pairformer (exact single-site masked marginal using same <90% training HMM)
        prof_npz = np.load(dms_dir / tname / 'profile' / 'full_length_profile.npz', allow_pickle=False)
        train_mat = prof_npz['train_matrix']
        train_ids_p = [str(x) for x in prof_npz['train_ids'].tolist()]
        fam_comps = {u: u for u in train_ids_p}
        single_payload = [{'sequence': wt_seq, 'positions': [p]} for p in range(L)]
        pf_batch = 2 if L > 400 else 8
        pf_lp = score_msa_pairformer_queries(
            single_payload, train_mat, [fam_comps[u] for u in train_ids_p],
            dms_dir / tname / 'profile' / 'full_length.hmm', int(train_mat.shape[1]),
            hmmalign_bin, device, k_homologs=k_homologs, batch_size=pf_batch,
        ).astype(np.float64)

        # Score frozen biohub/ESMC-6B on the exact same single-site WT queries
        esmc_lp = score_esmc6b_queries(single_payload, bb_cfg, t_out / 'esmc6b_wt', tag=f'esmc6b_{tname}').astype(np.float64)

        def _mix(a, b, alpha=0.5):
            return np.logaddexp(math.log(1.0 - alpha) + a, math.log(alpha) + b)

        method_tables = {
            'esm': [esm_lp],
            'profile_global': [pg_lp],
            'profile_local': [pl_lp],
            'esm_plus_profile_global': [_mix(esm_lp, pg_lp, 0.5)],
            'esm_plus_profile_local': [_mix(esm_lp, pl_lp, 0.5)],
            'gated_esm_plus_profile_local': [gated_lp],
            'deterministic': det_lps,
            'esm_plus_deterministic': [_mix(esm_lp, lp, 0.5) for lp in det_lps],
            'residual': res_lps,
            'msa_pairformer': [pf_lp],
            'esm_plus_msa_pairformer': [_mix(esm_lp, pf_lp, 0.5)],
            'esmc6b': [esmc_lp],
        }
        np.savez_compressed(
            t_out / 'all_methods_wt_log_probs.npz',
            esm=esm_lp.astype(np.float32), profile_global=pg_lp.astype(np.float32),
            profile_local=pl_lp.astype(np.float32), gated_esm_plus_profile_local=gated_lp.astype(np.float32),
            deterministic_mean=np.mean(det_lps, axis=0).astype(np.float32),
            residual_mean=np.mean(res_lps, axis=0).astype(np.float32),
            msa_pairformer=pf_lp.astype(np.float32), esmc6b=esmc_lp.astype(np.float32),
        )

        # Compute per-position WT NLL for every method (averaged over seeds)
        wt_nll_by_method = {}
        for m, tbls in method_tables.items():
            seed_nlls = [np.asarray([-tbl[p, AA_TO_IDX[wt_seq[p]]] for p in range(L)], dtype=np.float64) for tbl in tbls]
            wt_nll_by_method[m] = np.mean(seed_nlls, axis=0)

        t_distinct = set()
        assay_out = {}
        pos_csv_rows = []
        domains = tcfg.get('domains_1based', {'full': [1, L]})
        for assay in tcfg['assays']:
            aname = assay['name']
            urn = assay['urn']
            col = assay['score_column']
            csv_path = t_raw / f'{aname}_{urn.replace(":", "_")}.csv'
            variants, load_stats = load_experimental_dms_variants(csv_path, wt_seq, col)
            vset = {(v['position_1based'], v['wt'], v['mut']) for v in variants}
            if assay.get('primary', False) or tname == 'NUDT15':
                t_distinct |= vset
                all_distinct_variants |= {(tname, *x) for x in vset}
                variant_assay_records += len(variants)

            method_preds = {}
            for m, tbls in method_tables.items():
                sp = [[float(tbl[v['position_0based'], AA_TO_IDX[v['mut']]] - tbl[v['position_0based'], AA_TO_IDX[v['wt']]])
                       for v in variants] for tbl in tbls]
                method_preds[m] = np.mean(sp, axis=0)

            dom_res = {}
            for dname, (lo1, hi1) in domains.items():
                idx = [i for i, v in enumerate(variants) if lo1 <= v['position_1based'] <= hi1]
                sub_v = [variants[i] for i in idx]
                m_metrics = {}
                for m, preds in method_preds.items():
                    mm = _within_and_between_position_metrics(
                        sub_v, preds[idx], wt_nll_by_method[m], min_within_n=5,
                        n_repeats=boot_repeats, seed=boot_seed)
                    # Record compact per-position CSV for primary assays + NUDT15 abundance
                    if assay.get('primary', False) or aname == 'NUDT15_stability':
                        for p0, pm in mm['per_position'].items():
                            pos_csv_rows.append({
                                'target': tname, 'assay': aname, 'domain': dname, 'method': m,
                                'position_1based': p0 + 1, 'wt_aa': wt_seq[p0],
                                'n_variants': pm['n_variants'], 'wt_recovery_nll': pm['wt_nll'],
                                'mean_pred_llr': pm['mean_pred'], 'mean_exp_score': pm['mean_exp'],
                                'within_pos_spearman': '' if pm['within_spearman'] is None else pm['within_spearman'],
                            })
                    m_metrics[m] = {k: v for k, v in mm.items() if k != 'per_position'}

                contrasts = {}
                for left, right in (
                    ('profile_local', 'esm'),
                    ('gated_esm_plus_profile_local', 'esm'),
                    ('profile_global', 'esm'),
                    ('residual', 'esm'),
                    ('esm_plus_deterministic', 'esm'),
                    ('msa_pairformer', 'esm'),
                    ('esm_plus_msa_pairformer', 'esm'),
                    ('esmc6b', 'esm'),
                    ('msa_pairformer', 'gated_esm_plus_profile_local'),
                    ('esmc6b', 'msa_pairformer'),
                ):
                    contrasts[f'{left}_minus_{right}'] = _paired_within_position_diff(
                        sub_v, method_preds[left][idx], method_preds[right][idx],
                        wt_nll_by_method[left], wt_nll_by_method[right],
                        min_within_n=5, n_repeats=boot_repeats, seed=boot_seed)
                dom_res[dname] = {'methods': m_metrics, 'contrasts': contrasts}

            assay_out[aname] = {
                'display_name': assay_display.get(aname, aname),
                'urn': urn, 'primary': bool(assay.get('primary', False)),
                'score_column': col, 'n_loaded': load_stats['loaded'],
                'n_skipped_na_or_imputed': load_stats['skipped_na_or_imputed'],
                'domains': dom_res,
            }

        with (t_out / f'{tname.lower()}_position_metrics.csv').open('w', newline='') as handle:
            w = csv.DictWriter(handle, fieldnames=[
                'target', 'assay', 'domain', 'method', 'position_1based', 'wt_aa',
                'n_variants', 'wt_recovery_nll', 'mean_pred_llr', 'mean_exp_score', 'within_pos_spearman'])
            w.writeheader()
            w.writerows(pos_csv_rows)

        target_results[tname] = {
            'uniprot_accession': tcfg['uniprot_accession'], 'wt_length': L,
            'n_distinct_primary_or_nudt15_variants': len(t_distinct),
            'assays': assay_out,
        }
        write_json(t_out / 'summary.json', target_results[tname])

    summary = {
        'status': 'COMPLETED', 'seconds': time.monotonic() - started,
        'variant_accounting': {
            'distinct_missense_variants_mthfr_primary_plus_nudt15_union': len(all_distinct_variants),
            'variant_assay_records_mthfr_primary_plus_both_nudt15': variant_assay_records,
            'mthfr_primary_distinct': target_results['MTHFR']['n_distinct_primary_or_nudt15_variants'],
            'nudt15_union_distinct': target_results['NUDT15']['n_distinct_primary_or_nudt15_variants'],
            'nudt15_cytotoxicity_count': target_results['NUDT15']['assays']['NUDT15_activity']['n_loaded'],
            'nudt15_abundance_count': target_results['NUDT15']['assays']['NUDT15_stability']['n_loaded'],
            'nudt15_shared_between_two_assays': (
                target_results['NUDT15']['assays']['NUDT15_activity']['n_loaded']
                + target_results['NUDT15']['assays']['NUDT15_stability']['n_loaded']
                - target_results['NUDT15']['n_distinct_primary_or_nudt15_variants']
            ),
        },
        'targets': target_results,
        'code_sha256': sha256_file(Path(__file__)),
    }
    write_json(out / 'summary.json', summary)

    va = summary['variant_accounting']
    lines = [
        '# 同蛋白野生型恢复与实测 DMS 功能排序解耦及位点间/位点内分解报告', '',
        f'- 精确变异口径：**{va["distinct_missense_variants_mthfr_primary_plus_nudt15_union"]:,}** 个不重复实测错义替换'
        f'（MTHFR 主条件 `25 ug/ml` `{va["mthfr_primary_distinct"]:,}` + NUDT15 两实验并集 `{va["nudt15_union_distinct"]:,}`，其中 NUDT15 硫嘌呤细胞毒性筛选 `{va["nudt15_cytotoxicity_count"]:,}`、VAMP-seq 蛋白丰度 `{va["nudt15_abundance_count"]:,}`、重叠 `{va["nudt15_shared_between_two_assays"]:,}`；对应变异-测定记录总数 `{va["variant_assay_records_mthfr_primary_plus_both_nudt15"]:,}`）。', '',
    ]
    for tname, tres in target_results.items():
        for aname, ares in tres['assays'].items():
            if not (ares['primary'] or aname == 'NUDT15_stability'):
                continue
            lines.append(f'## {tname} — {ares["display_name"]}')
            for dname, dres in ares['domains'].items():
                lines.append(f'\n### 区域：{dname}（{dres["methods"]["esm"]["n_variants"]} 变异 / {dres["methods"]["esm"]["n_positions"]} 位点）')
                lines.append('| 方法 | 同位点 WT 恢复 NLL | 总体 DMS ρ | 位点间敏感度 ρ | 位点内替代排序均值 ρ [95% CI] |')
                lines.append('|---|---:|---:|---:|---|')
                for m in ('esm', 'profile_global', 'esm_plus_profile_global', 'profile_local',
                          'esm_plus_profile_local', 'gated_esm_plus_profile_local', 'deterministic',
                          'esm_plus_deterministic', 'residual', 'msa_pairformer',
                          'esm_plus_msa_pairformer', 'esmc6b'):
                    mv = dres['methods'][m]
                    lines.append(
                        f'| {m} | {mv["wt_recovery_nll"]:.4f} | {mv["overall_spearman"]:+.4f} | '
                        f'{mv["between_position_spearman"]:+.4f} | {mv["within_position_spearman_mean"]:+.4f} '
                        f'[{mv["within_position_ci95"][0]:+.4f}, {mv["within_position_ci95"][1]:+.4f}] |')
                lines.append('')
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'status': 'COMPLETED', 'output': str(out), 'seconds': summary['seconds']}
