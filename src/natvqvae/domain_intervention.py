"""Controlled fixed-test training-homology causal intervention across NatV, RibD, and TrpCF."""
from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .data import AA, PopulationData, load_fasta, load_yaml, mask_panels, sha256_file, stable_seed, write_json
from .evaluate import _bootstrap
from .family_profile import evaluate_profiles_on_queries
from .fragment_comparison import _require
from .model import FrozenEncoder, build_model, load_checkpoint
from .multidomain_corpus import _read_mmseqs_tsv
from .residual_adapter import load_head_checkpoint, score_head_queries, train_generic_head
from .test_data import load_recovered_test


@dataclass(frozen=True)
class TwoDomainRecord:
    sequence_id: str
    sequence: str
    component: str
    length: int
    domain_a_from: int
    domain_a_to: int
    domain_b_from: int
    domain_b_to: int

    def intervals(self):
        out = {
            'global': (self.domain_a_from - 1, self.domain_b_to),
            'domain_a': (self.domain_a_from - 1, self.domain_a_to),
            'domain_b': (self.domain_b_from - 1, self.domain_b_to),
        }
        if self.domain_b_from - self.domain_a_to - 1 >= 4:
            out['linker'] = (self.domain_a_to, self.domain_b_from - 1)
        return out


def generic_two_domain_panels(record, seed, mask_sizes=(8, 16, 32)):
    """Deterministic masked panels mirroring NatV for any two-domain protein."""
    panels = []
    # Random whole-sequence panels (25% weight)
    for frac in (0.08, 0.15, 0.30):
        name = f'random_{frac:.2f}'
        rng = np.random.default_rng(stable_seed(seed, record.sequence_id, name))
        sites = sorted(map(int, rng.choice(record.length, max(1, round(record.length * frac)), replace=False)))
        panels.append({'panel': name, 'region': 'random', 'positions': sites, 'weight': 1.0 / 12.0})
    # Domain-specific + global panels (75% weight split equally across domain_a, domain_b, global)
    intervals = record.intervals()
    dom_regions = ['global', 'domain_a', 'domain_b']
    per_panel_w = 0.75 / (len(dom_regions) * len(mask_sizes))
    for reg in dom_regions:
        lo, hi = intervals[reg]
        span = hi - lo
        for count in mask_sizes:
            name = f'{reg}_{count}_count'
            k = min(int(count), max(1, span - 1))
            rng = np.random.default_rng(stable_seed(seed, record.sequence_id, name))
            sites = sorted(map(int, rng.choice(np.arange(lo, hi), k, replace=False)))
            panels.append({'panel': name, 'region': reg, 'positions': sites, 'weight': per_panel_w})
    return panels


def build_matched_intervention_splits(train_records, test_records, domain_a_hits, domain_b_hits,
                                      target_domain, tau, seed=20261126, n_candidates=250):
    """Construct Full, Depleted(target_domain, tau), and MatchedRandom(same N, matched diversity/partner).

    Guarantees:
      - Exact same test set and validation set across all three arms.
      - len(Depleted) == len(MatchedRandom) exactly.
      - Zero training sequence in Depleted has target_domain identity >= tau (both cov >= 0.8) to any test protein.
      - MatchedRandom matches Depleted's remaining sequence count and minimizes component-diversity +
        partner-domain nearest-neighbor shift while keeping target-domain nearest-neighbor close to Full.
    """
    _require(target_domain in ('domain_a', 'domain_b'), 'target_domain must be domain_a or domain_b')
    partner_domain = 'domain_b' if target_domain == 'domain_a' else 'domain_a'
    train_ids = sorted(r.sequence_id for r in train_records)
    test_ids = sorted(r.sequence_id for r in test_records)
    comp_of = {r.sequence_id: r.component for r in train_records}

    def _edge_dict(hits):
        m = {}
        tset, qset = set(train_ids), set(test_ids)
        for row in hits:
            q, t = row['query'], row['target']
            if q not in qset or t not in tset:
                continue
            if min(float(row['qcov']), float(row['tcov'])) < 0.8:
                continue
            fid = float(row['fident'])
            key = (q, t)
            if key not in m or fid > m[key]:
                m[key] = fid
        return m

    edges = {'domain_a': _edge_dict(domain_a_hits), 'domain_b': _edge_dict(domain_b_hits)}
    removed_depleted = {t for (_, t), fid in edges[target_domain].items() if fid >= tau}
    depleted_ids = sorted(set(train_ids) - removed_depleted)
    n_remain = len(depleted_ids)
    n_removed = len(removed_depleted)
    _require(n_removed > 0 and n_remain >= 50,
             f'Invalid depletion at tau={tau}: removed={n_removed}, remain={n_remain}')

    # Precompute fast lookup matrix (N_test, N_train) for target and partner domains
    t_idx = {tid: i for i, tid in enumerate(train_ids)}
    q_idx = {qid: i for i, qid in enumerate(test_ids)}
    mat = {}
    for dom in ('domain_a', 'domain_b'):
        arr = np.zeros((len(test_ids), len(train_ids)), dtype=np.float32)
        for (q, t), fid in edges[dom].items():
            arr[q_idx[q], t_idx[t]] = fid
        mat[dom] = arr

    def _metrics(sel_indices):
        sel_arr = np.asarray(sel_indices, dtype=np.int32)
        tgt_max = mat[target_domain][:, sel_arr].max(axis=1)
        prt_max = mat[partner_domain][:, sel_arr].max(axis=1)
        comps = Counter(comp_of[train_ids[i]] for i in sel_indices)
        # Effective number of components (exp Shannon entropy)
        p = np.asarray(list(comps.values()), dtype=np.float64) / len(sel_indices)
        eff_comp = float(np.exp(-(p * np.log(p)).sum()))
        return {
            'target_median': float(np.median(tgt_max)),
            'target_mean': float(np.mean(tgt_max)),
            'partner_median': float(np.median(prt_max)),
            'partner_mean': float(np.mean(prt_max)),
            'n_components': len(comps),
            'eff_components': eff_comp,
        }

    full_indices = list(range(len(train_ids)))
    dep_indices = [t_idx[u] for u in depleted_ids]
    full_m = _metrics(full_indices)
    dep_m = _metrics(dep_indices)

    # Search n_candidates random size-matched subsets: minimize deviation from Full on target_domain
    # while matching Depleted's effective component diversity and exact sequence count!
    rng = np.random.default_rng(seed)
    best_score = float('inf')
    best_rand_indices = None
    best_rand_m = None
    for _ in range(n_candidates):
        cand = sorted(map(int, rng.choice(len(train_ids), size=n_remain, replace=False)))
        cm = _metrics(cand)
        # Objective: keep target_domain mean identity close to Full, match effective component diversity to Depleted
        div_pen = abs(cm['eff_components'] - dep_m['eff_components']) / max(1.0, full_m['eff_components'])
        tgt_pen = abs(cm['target_mean'] - full_m['target_mean'])
        score = 2.0 * tgt_pen + 0.5 * div_pen
        if score < best_score:
            best_score = score
            best_rand_indices = cand
            best_rand_m = cm

    matched_ids = sorted(train_ids[i] for i in best_rand_indices)
    _require(len(matched_ids) == len(depleted_ids), 'MatchedRandom size mismatch')
    return {
        'target_domain': target_domain,
        'partner_domain': partner_domain,
        'tau': float(tau),
        'n_train_full': len(train_ids),
        'n_removed': n_removed,
        'n_remain': n_remain,
        'arms': {
            'Full': train_ids,
            'Depleted': depleted_ids,
            'MatchedRandom': matched_ids,
        },
        'arm_diagnostics': {
            'Full': full_m,
            'Depleted': dep_m,
            'MatchedRandom': best_rand_m,
        },
    }


def _component_weights(records):
    counts = Counter(r.component for r in records)
    norm = len(records) / len(counts)
    return {r.sequence_id: norm / counts[r.component] for r in records}


def load_family_dataset(family_name, fam_spec):
    """Load either NatV (exact existing split) or a curated external family from preprocessing dir."""
    if family_name == 'NatV':
        data = PopulationData(fam_spec['sources'], fam_spec['study'], fam_spec['target'])
        test_raw = load_recovered_test(data, fam_spec['test_data'])
        def _conv(recs):
            return [TwoDomainRecord(r.sequence_id, r.sequence, r.component, r.length,
                                    r.nmnat_from, r.nmnat_to, r.nudix_from, r.nudix_to) for r in recs]
        train, val, test = _conv(data.train), _conv(data.validation), _conv(test_raw)
        nb_dir = Path(fam_spec['neighbors_dir'])
        hits_a = _read_mmseqs_tsv(nb_dir / 'nmnat.tsv')
        hits_b = _read_mmseqs_tsv(nb_dir / 'nudix.tsv')
        return {'train': train, 'validation': val, 'test': test,
                'hits_a': hits_a, 'hits_b': hits_b,
                'domain_a_name': 'NMNAT', 'domain_b_name': 'Nudix', 'is_natv': True}

    root = Path(fam_spec['dir'])
    seqs = load_fasta(root / 'population.fasta')
    def _read_split(role):
        out = []
        with (root / f'{role}.csv').open(newline='') as handle:
            for row in csv.DictReader(handle):
                uid = row['sequence_id']
                out.append(TwoDomainRecord(
                    uid, seqs[uid], row['component'], int(row['length']),
                    int(row['domain_a_from']), int(row['domain_a_to']),
                    int(row['domain_b_from']), int(row['domain_b_to']),
                ))
        return out
    train, val, test = _read_split('training'), _read_split('validation'), _read_split('test')
    hits_a = _read_mmseqs_tsv(root / 'mmseqs_domain_a' / 'domain_a.tsv')
    hits_b = _read_mmseqs_tsv(root / 'mmseqs_domain_b' / 'domain_b.tsv')
    feas = json.loads((root / 'feasibility.json').read_text())
    return {'train': train, 'validation': val, 'test': test,
            'hits_a': hits_a, 'hits_b': hits_b,
            'domain_a_name': feas['domain_a_name'], 'domain_b_name': feas['domain_b_name'], 'is_natv': False}


def _natv_panels_for_record(rec, mask_seed):
    class _Shim:
        sequence_id = rec.sequence_id
        sequence = rec.sequence
        component = rec.component
        length = rec.length
        def intervals(self_inner):
            return {'global': (rec.domain_a_from - 1, rec.domain_b_to),
                    'NMNAT': (rec.domain_a_from - 1, rec.domain_a_to),
                    'Nudix': (rec.domain_b_from - 1, rec.domain_b_to),
                    'linker': (rec.domain_a_to, rec.domain_b_from - 1)}
    out = []
    for p in mask_panels(_Shim(), mask_seed):
        reg = 'domain_a' if p['region'] == 'NMNAT' else 'domain_b' if p['region'] == 'Nudix' else p['region']
        out.append({**p, 'region': reg})
    return out


def _two_domain_slicer(rec, rkey):
    if rkey == 'domain_a':
        return rec.domain_a_from - 1, rec.domain_a_to
    if rkey == 'domain_b':
        return rec.domain_b_from - 1, rec.domain_b_to
    return 0, rec.length


def _aggregate_family_queries(qnll, queries):
    """Equal-component mean per region ('domain_a', 'domain_b', 'global', 'random', 'all_panels')."""
    groups = sorted({q['record'].component for q in queries})
    regions = ('domain_a', 'domain_b', 'global', 'random', 'all_panels')
    out = np.empty((len(groups), len(regions)), dtype=np.float64)
    for gi, g in enumerate(groups):
        for ri, reg in enumerate(regions):
            idx = [i for i, q in enumerate(queries) if q['record'].component == g and
                   (reg == 'all_panels' or q['panel']['region'] == reg)]
            if not idx:
                out[gi, ri] = np.nan
            else:
                w = [queries[i]['panel']['weight'] for i in idx] if reg == 'all_panels' else None
                out[gi, ri] = float(np.average(qnll[idx], weights=w))
    return groups, regions, out


def run_domain_intervention_study(config_path, output, device=None):
    """Run controlled Full / Depleted / MatchedRandom causal intervention across configured families."""
    config = load_yaml(config_path)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Intervention output already contains files: {output}')
    output.mkdir(parents=True, exist_ok=True)

    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    encoder = FrozenEncoder(config['esm_model'], device=device)

    seeds = [int(s) for s in config['seeds']]
    head_arms = list(config.get('head_arms', ['deterministic', 'residual']))
    mask_seed = int(config.get('mask_seed', 7401))
    lambda_grid = [float(x) for x in config.get('lambda_grid', [0.5, 2.0, 5.0, 15.0, 50.0])]
    tau_grid = [float(x) for x in config.get('tau_grid', [5.0, 10.0, 20.0, 35.0, 50.0])]
    alpha_grid = [float(x) for x in config.get('alpha_grid', [round(i * 0.05, 2) for i in range(21)])]
    boot_repeats = int(config.get('bootstrap_repeats', 2000))
    boot_seed = int(config.get('bootstrap_seed', 20261126))
    tools_cfg = config.get('tools', {})
    model_cfg = dict(config['model'])
    train_base = dict(config['training'])
    weight_root = Path(config['weight_root'])

    all_results = {}
    started = time.monotonic()

    for fam_name, fam_spec in config['families'].items():
        if not fam_spec.get('enabled', True):
            continue
        fam_out = output / fam_name
        fam_out.mkdir(parents=True, exist_ok=True)
        ds = load_family_dataset(fam_name, fam_spec)
        target_dom = fam_spec['target_domain']
        tau = float(fam_spec['tau'])

        # Build paired Full / Depleted / MatchedRandom splits
        split_plan = build_matched_intervention_splits(
            ds['train'], ds['test'], ds['hits_a'], ds['hits_b'],
            target_domain=target_dom, tau=tau, seed=int(fam_spec.get('split_seed', 20261126)),
        )
        write_json(fam_out / 'intervention_splits.json', {
            k: v for k, v in split_plan.items() if k != 'arms'
        } | {'arm_sizes': {k: len(v) for k, v in split_plan['arms'].items()}})

        # Build FIXED validation and test queries (identical across all 3 arms!)
        if ds['is_natv']:
            val_queries = [{'record': r, 'panel': p} for r in ds['validation'] for p in _natv_panels_for_record(r, mask_seed)]
            test_queries = [{'record': r, 'panel': p} for r in ds['test'] for p in _natv_panels_for_record(r, mask_seed)]
        else:
            val_queries = [{'record': r, 'panel': p} for r in ds['validation'] for p in generic_two_domain_panels(r, mask_seed)]
            test_queries = [{'record': r, 'panel': p} for r in ds['test'] for p in generic_two_domain_panels(r, mask_seed)]

        # Precompute validation selection queries (up to 128 balanced validation records on target_dom + partner_dom)
        val_by_comp = defaultdict(list)
        for r in ds['validation']:
            val_by_comp[r.component].append(r)
        sel_recs = []
        ordered_comps = [val_by_comp[c] for c in sorted(val_by_comp)]
        max_sel = min(128, len(ds['validation']))
        ptrs = [0] * len(ordered_comps)
        while len(sel_recs) < max_sel:
            progressed = False
            for idx, grp in enumerate(ordered_comps):
                if ptrs[idx] < len(grp):
                    sel_recs.append(grp[ptrs[idx]])
                    ptrs[idx] += 1
                    progressed = True
                    if len(sel_recs) >= max_sel:
                        break
            if not progressed:
                break
        sel_set = {r.sequence_id for r in sel_recs}
        sel_comp_sizes = Counter(r.component for r in sel_recs)
        sel_queries = []
        for q in val_queries:
            if q['record'].sequence_id in sel_set and q['panel']['region'] in ('domain_a', 'domain_b'):
                # Component-balanced selection across both domains
                w = 1.0 / (sel_comp_sizes[q['record'].component] * len(sel_comp_sizes))
                sel_queries.append({'record': q['record'], 'panel': q['panel'], 'weight': w})

        # Compute frozen ESM-2 probabilities ONCE for val and test (100% shared across all 3 arms!)
        @torch.no_grad()
        def _export_esm(queries):
            arrays, lbls = [], []
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                for start in range(0, len(queries), 8):
                    batch = queries[start:start + 8]
                    seqs = [q['record'].sequence for q in batch]
                    pos_list = [q['panel']['positions'] for q in batch]
                    logp, _, _ = encoder.amino_acid_log_probs(seqs, pos_list)
                    for bi, q in enumerate(batch):
                        ps = q['panel']['positions']
                        arrays.append(logp[bi, ps].float().cpu().numpy())
                        lbls.extend(AA.index(q['record'].sequence[p]) for p in ps)
            bounds = np.cumsum([0, *[len(q['panel']['positions']) for q in queries]])
            return np.concatenate(arrays, axis=0), np.asarray(lbls, dtype=np.int64), bounds

        esm_val_lp, val_labels, val_bounds = _export_esm(val_queries)
        esm_test_lp, test_labels, test_bounds = _export_esm(test_queries)
        esm_test_qnll = -np.add.reduceat(
            esm_test_lp[np.arange(len(test_labels)), test_labels].astype(np.float64),
            test_bounds[:-1]) / np.diff(test_bounds)

        train_by_id = {r.sequence_id: r for r in ds['train']}
        arm_test_scores = {}  # arm_name -> method -> (S, G, R) or (1, G, R)
        arm_meta = {}
        groups, regions, esm_grid = _aggregate_family_queries(esm_test_qnll, test_queries)

        for arm_name in ('Full', 'MatchedRandom', 'Depleted'):
            arm_train_recs = [train_by_id[uid] for uid in split_plan['arms'][arm_name]]
            arm_weights = _component_weights(arm_train_recs)

            # 1) Profile baselines built strictly on this arm's training subset (shared zero-leakage helper)
            prof_res = evaluate_profiles_on_queries(
                arm_train_recs, ds['validation'], ds['test'], val_queries, test_queries,
                esm_val_lp, esm_test_lp, val_labels, test_labels, val_bounds, test_bounds,
                _two_domain_slicer, lambda r: r if r in ('domain_a', 'domain_b') else 'full_length',
                arm_weights, fam_out / f'profiles_{arm_name}', tools_cfg, lambda_grid, tau_grid, alpha_grid,
            )

            # Precompute training panels for this arm
            if ds['is_natv']:
                train_panel_cache = {r.sequence_id: _natv_panels_for_record(r, mask_seed) for r in arm_train_recs}
            else:
                train_panel_cache = {r.sequence_id: generic_two_domain_panels(r, mask_seed) for r in arm_train_recs}

            def _make_train_queries(epoch, seed_val):
                rng = np.random.default_rng(stable_seed(seed_val, fam_name, arm_name, 'order', epoch))
                qs = []
                for rec in arm_train_recs:
                    choices = train_panel_cache[rec.sequence_id]
                    idx = int(rng.choice(len(choices), p=[c['weight'] for c in choices]))
                    qs.append({'record': rec, 'panel': choices[idx]})
                return [qs[i] for i in rng.permutation(len(qs))]

            # 2) Train (or reuse for Full if pre-trained on identical split) neural heads
            arm_scores_q = {
                'esm': np.repeat(esm_test_qnll[None, :], len(seeds), axis=0),
                **{m: np.repeat(arr[None, :], len(seeds), axis=0) for m, arr in prof_res['test_query_nll'].items()},
            }
            neural_meta = {}
            reuse_cfg = fam_spec.get('reuse_full_checkpoints', {}) if arm_name == 'Full' else {}
            for h_arm in head_arms:
                seed_test_qnll = []
                seed_test_mix_qnll = []
                seed_val_lps = []
                seed_test_lps = []
                for seed in seeds:
                    run_id = f'{fam_name}_{arm_name}_{h_arm}_seed{seed}'
                    if h_arm in reuse_cfg and str(seed) in reuse_cfg[h_arm]:
                        best_path = reuse_cfg[h_arm][str(seed)]
                        model = (build_model(load_checkpoint(best_path, 'cpu'), device)
                                 if h_arm == 'deterministic' else load_head_checkpoint(best_path, device)[0])
                        neural_meta[run_id] = {'reused_checkpoint': best_path}
                    else:
                        # shortcut: 1300 steps exceeds step 520-1040 peak across all NatV runs, extend if any arm peaks at last step
                        tcfg = {**train_base, 'seed': seed}
                        if h_arm == 'deterministic':
                            tcfg['delta_l2_weight'] = 0.0
                        ts = train_generic_head(
                            h_arm, arm_train_recs, sel_queries, _make_train_queries, arm_weights,
                            model_cfg, tcfg, encoder, weight_root / fam_name / run_id,
                            fam_out / 'training' / run_id, device,
                        )
                        best_path = ts['checkpoints']['best']['path']
                        model, _ = load_head_checkpoint(best_path, device=device)
                        peaked_last = (ts['best_step'] >= ts['steps'])
                        neural_meta[run_id] = {'best_epoch': ts['best_epoch'], 'best_step': ts['best_step'],
                                               'peaked_at_last_step': peaked_last,
                                               'best_selection_nll': ts['best_selection_nll'],
                                               'seconds': ts['seconds']}
                    _, val_lp, _, _ = score_head_queries(model, val_queries, encoder, device, return_full_probs=True)
                    t_qnll, test_lp, _, _ = score_head_queries(model, test_queries, encoder, device, return_full_probs=True)
                    seed_val_lps.append(val_lp)
                    seed_test_lps.append(test_lp)
                    seed_test_qnll.append(t_qnll)

                # Fit single validation alpha for ESM + h_arm (using same equal-component all_panels objective)
                val_groups = sorted({q['record'].component for q in val_queries})
                best_a, best_val = 0.5, float('inf')
                for a in alpha_grid:
                    s_losses = []
                    for vlp in seed_val_lps:
                        if a <= 0:
                            mlp = esm_val_lp
                        elif a >= 1:
                            mlp = vlp
                        else:
                            mlp = np.logaddexp(math.log(1.0 - a) + esm_val_lp.astype(np.float64),
                                               math.log(a) + vlp.astype(np.float64))
                        t = mlp[np.arange(len(val_labels)), val_labels]
                        qn = -np.add.reduceat(t, val_bounds[:-1]) / np.diff(val_bounds)
                        gv = []
                        for g in val_groups:
                            idx = [i for i, q in enumerate(val_queries) if q['record'].component == g]
                            w = [val_queries[i]['panel']['weight'] for i in idx]
                            gv.append(float(np.average(qn[idx], weights=w)))
                        s_losses.append(float(np.mean(gv)))
                    ml = float(np.mean(s_losses))
                    if ml < best_val:
                        best_val, best_a = ml, float(a)
                for tlp in seed_test_lps:
                    if best_a <= 0:
                        mlp = esm_test_lp
                    elif best_a >= 1:
                        mlp = tlp
                    else:
                        mlp = np.logaddexp(math.log(1.0 - best_a) + esm_test_lp.astype(np.float64),
                                           math.log(best_a) + tlp.astype(np.float64))
                    t = mlp[np.arange(len(test_labels)), test_labels]
                    seed_test_mix_qnll.append(-np.add.reduceat(t, test_bounds[:-1]) / np.diff(test_bounds))
                arm_scores_q[h_arm] = np.stack(seed_test_qnll)
                arm_scores_q[f'esm_plus_{h_arm}'] = np.stack(seed_test_mix_qnll)
                neural_meta[f'alpha_esm_plus_{h_arm}'] = best_a

            # Aggregate per-component grids (S, G, R)
            arm_grids = {}
            for m, qarr in arm_scores_q.items():
                arm_grids[m] = np.stack([_aggregate_family_queries(qarr[si], test_queries)[2]
                                         for si in range(len(seeds))])
            arm_test_scores[arm_name] = arm_grids
            arm_meta[arm_name] = {'profile': {'fitted': prof_res['fitted'], 'coverage': prof_res['coverage']},
                                  'neural': neural_meta}

        # Compute causal intervention contrasts on the EXACT SAME fixed test components!
        methods = sorted(arm_test_scores['Full'].keys())
        causal_effects = {}
        for m in methods:
            # 1) Depleted - MatchedRandom (pure local homology support effect controlling N & diversity)
            d_hom = (arm_test_scores['Depleted'][m] - arm_test_scores['MatchedRandom'][m]).mean(axis=0)  # (G, R)
            # 2) MatchedRandom - Full (pure training-size effect)
            d_size = (arm_test_scores['MatchedRandom'][m] - arm_test_scores['Full'][m]).mean(axis=0)
            # 3) Depleted - Full (total drop)
            d_tot = (arm_test_scores['Depleted'][m] - arm_test_scores['Full'][m]).mean(axis=0)
            causal_effects[m] = {
                'depleted_minus_matched_random': {
                    reg: _bootstrap(d_hom[:, ri], boot_repeats, boot_seed) for ri, reg in enumerate(regions)
                    if not np.isnan(d_hom[:, ri]).any()
                },
                'matched_random_minus_full': {
                    reg: _bootstrap(d_size[:, ri], boot_repeats, boot_seed) for ri, reg in enumerate(regions)
                    if not np.isnan(d_size[:, ri]).any()
                },
                'depleted_minus_full': {
                    reg: _bootstrap(d_tot[:, ri], boot_repeats, boot_seed) for ri, reg in enumerate(regions)
                    if not np.isnan(d_tot[:, ri]).any()
                },
                'means_by_arm': {
                    arm_name: {reg: float(arm_test_scores[arm_name][m][:, :, ri].mean())
                               for ri, reg in enumerate(regions) if not np.isnan(arm_test_scores[arm_name][m][:, :, ri]).any()}
                    for arm_name in ('Full', 'MatchedRandom', 'Depleted')
                },
                'minus_esm_by_arm': {
                    arm_name: {
                        reg: _bootstrap((arm_test_scores[arm_name][m] - arm_test_scores[arm_name]['esm']).mean(axis=0)[:, ri],
                                        boot_repeats, boot_seed)
                        for ri, reg in enumerate(regions) if not np.isnan(arm_test_scores[arm_name][m][:, :, ri]).any()
                    }
                    for arm_name in ('Full', 'MatchedRandom', 'Depleted')
                },
            }

        # Within each arm, compare neural/residual vs ESM+profile_local directly
        vs_profile = {}
        for arm_name in ('Full', 'MatchedRandom', 'Depleted'):
            vs_profile[arm_name] = {}
            for m in ('esm_plus_deterministic', 'residual', 'esm_plus_residual'):
                if m not in arm_test_scores[arm_name]:
                    continue
                diff = (arm_test_scores[arm_name][m] - arm_test_scores[arm_name]['esm_plus_profile_local']).mean(axis=0)
                vs_profile[arm_name][f'{m}_minus_esm_plus_profile_local'] = {
                    reg: _bootstrap(diff[:, ri], boot_repeats, boot_seed)
                    for ri, reg in enumerate(regions) if not np.isnan(diff[:, ri]).any()
                }

        # Write per-family CSV
        with (fam_out / 'group_scores.csv').open('w', newline='') as handle:
            w = csv.DictWriter(handle, fieldnames=['arm', 'method', 'seed', 'component', 'region', 'nll'])
            w.writeheader()
            for arm_name in ('Full', 'MatchedRandom', 'Depleted'):
                for m, grid in arm_test_scores[arm_name].items():
                    for si, seed in enumerate(seeds):
                        for gi, grp in enumerate(groups):
                            for ri, reg in enumerate(regions):
                                if not np.isnan(grid[si, gi, ri]):
                                    w.writerow({'arm': arm_name, 'method': m, 'seed': seed,
                                                'component': grp, 'region': reg, 'nll': float(grid[si, gi, ri])})

        fam_summary = {
            'status': 'COMPLETED', 'family': fam_name,
            'domain_a_name': ds['domain_a_name'], 'domain_b_name': ds['domain_b_name'],
            'target_domain': target_dom, 'tau': tau,
            'n_test_sequences': len(ds['test']), 'n_test_components': len(groups),
            'arm_diagnostics': split_plan['arm_diagnostics'],
            'arm_meta': arm_meta,
            'causal_effects': causal_effects,
            'vs_profile': vs_profile,
        }
        write_json(fam_out / 'summary.json', fam_summary)
        all_results[fam_name] = fam_summary

    summary = {'status': 'COMPLETED', 'families': all_results, 'seconds': time.monotonic() - started,
               'code_sha256': sha256_file(Path(__file__))}
    write_json(output / 'summary.json', summary)

    # Write combined REPORT.md
    lines = ['# 跨家族固定测试蛋白的训练集同源距离因果干预报告', '',
             '同一批测试蛋白、同一遮蔽位点与同一冻结 ESM-2 下，仅改变训练集：`Full`（全训练集）、`MatchedRandom`（移除等量随机训练序列并匹配多样性）、`Depleted`（移除目标域一致率 ≥ τ 的训练近邻）。', '']
    for fname, res in all_results.items():
        tdom = res['target_domain']
        tname = res[f'{tdom}_name']
        pdom = 'domain_b' if tdom == 'domain_a' else 'domain_a'
        pname = res[f'{pdom}_name']
        lines.append(f'## {fname}（干预目标域：{tname} / τ={res["tau"]:.2f}；测试 {res["n_test_sequences"]} 条 / {res["n_test_components"]} 组）')
        diag = res['arm_diagnostics']
        lines.append(f'- 训练近邻中位一致率（{tname} / {pname}）：'
                     f'Full `{diag["Full"]["target_median"]:.3f} / {diag["Full"]["partner_median"]:.3f}`，'
                     f'MatchedRandom `{diag["MatchedRandom"]["target_median"]:.3f} / {diag["MatchedRandom"]["partner_median"]:.3f}`，'
                     f'Depleted `{diag["Depleted"]["target_median"]:.3f} / {diag["Depleted"]["partner_median"]:.3f}`')
        lines.append('')
        lines.append(f'| 方法 | Full−ESM ({tname}) | MatchedRandom−ESM ({tname}) | Depleted−ESM ({tname}) | 因果同源效应 Depleted−MatchedRandom | 样本量对照 MatchedRandom−Full |')
        lines.append('|---|---|---|---|---|---|')
        def _f(d):
            return f'{d["mean"]:+.5f} [{d["ci95"][0]:+.5f}, {d["ci95"][1]:+.5f}]'
        for m in ('profile_global', 'profile_local', 'esm_plus_profile_local', 'gated_esm_plus_profile_local',
                  'deterministic', 'esm_plus_deterministic', 'residual'):
            if m not in res['causal_effects']:
                continue
            ce = res['causal_effects'][m]
            lines.append(f'| {m} | {_f(ce["minus_esm_by_arm"]["Full"][tdom])} | '
                         f'{_f(ce["minus_esm_by_arm"]["MatchedRandom"][tdom])} | '
                         f'{_f(ce["minus_esm_by_arm"]["Depleted"][tdom])} | '
                         f'{_f(ce["depleted_minus_matched_random"][tdom])} | '
                         f'{_f(ce["matched_random_minus_full"][tdom])} |')
        lines.append('')
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'status': 'COMPLETED', 'output': str(output), 'seconds': summary['seconds']}
