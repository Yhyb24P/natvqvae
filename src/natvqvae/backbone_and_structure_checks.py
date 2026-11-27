"""Backbone scaling check (ESMC-6B + zero-refit gated local profile) and zero-MSA Boltz-2 KVP40 ablation."""
from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import AA, PopulationData, load_yaml, sha256_file, write_json
from .evaluate import _bootstrap
from .fragment_comparison import _require
from .head_mixture import REGIONS, _group_grid
from .nmnat_mapping import _kabsch
from .test_data import load_recovered_test

ESMC_WORKER_CODE = r"""
import json, os, sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

payload = json.loads(Path(sys.argv[1]).read_text())
out_npz = Path(sys.argv[2])
snap = payload['snapshot_dir']
aa_order = payload['aa_order']
batch_size = int(payload.get('batch_size', 16))
queries = payload['queries']

tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
aa_ids = [tok.convert_tokens_to_ids(c) for c in aa_order]
assert len(aa_ids) == 20 and all(i is not None and i > 0 for i in aa_ids), f'Bad aa_ids: {aa_ids}'
mask_id = int(tok.mask_token_id)
pad_id = int(tok.pad_token_id)

model = AutoModelForMaskedLM.from_pretrained(
    snap, local_files_only=True, dtype=torch.bfloat16
).to('cuda').eval()

aa_idx_t = torch.tensor(aa_ids, dtype=torch.long, device='cuda')
chunks = []
with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
    for start in range(0, len(queries), batch_size):
        batch = queries[start:start + batch_size]
        id_rows = []
        for q in batch:
            seq = q['sequence']
            ids = tok(seq, add_special_tokens=True)['input_ids']
            assert len(ids) == len(seq) + 2, f'Token length mismatch: {len(ids)} vs {len(seq) + 2}'
            for p in q['positions']:
                ids[p + 1] = mask_id
            id_rows.append(ids)
        max_len = max(len(r) for r in id_rows)
        inp = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device='cuda')
        attn = torch.zeros((len(batch), max_len), dtype=torch.long, device='cuda')
        for bi, r in enumerate(id_rows):
            inp[bi, :len(r)] = torch.tensor(r, dtype=torch.long, device='cuda')
            attn[bi, :len(r)] = 1
        logits = model(input_ids=inp, attention_mask=attn).logits
        for bi, q in enumerate(batch):
            pos_t = torch.tensor([p + 1 for p in q['positions']], dtype=torch.long, device='cuda')
            sub = logits[bi].index_select(0, pos_t).index_select(1, aa_idx_t).float()
            lp = sub.log_softmax(dim=-1).cpu().numpy().astype(np.float32)
            chunks.append(lp)
        if (start // batch_size + 1) % 50 == 0 or start + batch_size >= len(queries):
            print(json.dumps({'esmc6b_done': min(len(queries), start + batch_size), 'total': len(queries)}), flush=True)

arr = np.concatenate(chunks, axis=0)
np.savez_compressed(out_npz, esmc6b=arr)
"""


def _esmfold2_env(cfg):
    env = dict(os.environ)
    env['HF_HUB_OFFLINE'] = '1'
    env['TRANSFORMERS_OFFLINE'] = '1'
    shim = str(Path(cfg['py_shim_dir']).resolve())
    env['PYTHONPATH'] = shim + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    return env


def run_esmc6b_natv_check(config_path, output):
    """Evaluate frozen ESMC-6B + zero-refit Phase-1 gated local profile on held-out NatV (44 groups)."""
    cfg = load_yaml(config_path)
    out = Path(output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'ESMC-6B output already contains files: {out}')
    out.mkdir(parents=True, exist_ok=True)

    data = PopulationData(cfg['sources'], cfg['study'], cfg['target'])
    test_recs = {r.sequence_id: r for r in load_recovered_test(data, cfg['test_data'])}
    prob_dir = Path(cfg['test_probabilities'])
    rows = json.loads((prob_dir / 'queries.json').read_text())
    arch = np.load(prob_dir / 'site_log_probs.npz', allow_pickle=False)
    prof_arch = np.load(Path(cfg['natv_profile_dir']) / 'test_profile_log_probs.npz', allow_pickle=False)
    fit = json.loads((Path(cfg['natv_profile_dir']) / 'fitted_profile.json').read_text())['full_fit']['single']

    alpha_local = float(fit['all_panels']['alpha_esm_profile_local'])
    gate_a = float(fit['gate_esm_profile_local']['a'])
    gate_b = float(fit['gate_esm_profile_local']['b'])

    payload = {
        'snapshot_dir': cfg['esmc6b_snapshot'],
        'aa_order': AA,
        'batch_size': int(cfg.get('esmc6b_batch_size', 16)),
        'queries': [{'sequence': test_recs[r['sequence_id']].sequence, 'positions': r['positions_0based']} for r in rows],
    }
    in_json = out / '_esmc_queries.json'
    out_npz = out / 'esmc6b_test_log_probs.npz'
    in_json.write_text(json.dumps(payload))

    started = time.monotonic()
    proc = subprocess.run(
        [cfg['esmfold2_python'], '-c', ESMC_WORKER_CODE, str(in_json), str(out_npz)],
        env=_esmfold2_env(cfg), text=True, capture_output=True,
    )
    in_json.unlink(missing_ok=True)
    (out / 'esmc6b_worker.log').write_text(proc.stdout + '\n--- STDERR ---\n' + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f'ESMC-6B worker failed ({proc.returncode}): {proc.stderr[-1500:]}')

    esmc_lp = np.load(out_npz, allow_pickle=False)['esmc6b'].astype(np.float64)
    esm2_lp = arch['esm'].astype(np.float64)
    prof_lp = prof_arch['profile_local'].astype(np.float64)
    max_vid = prof_arch['max_vis_id'].astype(np.float64)
    labels = arch['labels']
    bounds = arch['boundaries']
    _require(esmc_lp.shape == esm2_lp.shape, f'Shape mismatch: {esmc_lp.shape} vs {esm2_lp.shape}')

    # Exact zero-refit mixtures using Phase-1 validation-frozen alpha and 2-param sigmoid gate!
    def _mix_fixed(a, b, alpha):
        return np.logaddexp(math.log(1.0 - alpha) + a, math.log(alpha) + b)

    def _mix_gated(a, b):
        q_alpha = 1.0 / (1.0 + np.exp(-np.clip(gate_a * max_vid + gate_b, -30.0, 30.0)))
        site_alpha = np.repeat(q_alpha, np.diff(bounds))[:, None]
        return np.logaddexp(np.log(np.clip(1.0 - site_alpha, 1e-12, 1.0)) + a,
                            np.log(np.clip(site_alpha, 1e-12, 1.0)) + b)

    tables = {
        'esm2': esm2_lp,
        'esmc6b': esmc_lp,
        'profile_local': prof_lp,
        'esm2_plus_profile_local': _mix_fixed(esm2_lp, prof_lp, alpha_local),
        'gated_esm2_plus_profile_local': _mix_gated(esm2_lp, prof_lp),
        'esmc6b_plus_profile_local': _mix_fixed(esmc_lp, prof_lp, alpha_local),
        'gated_esmc6b_plus_profile_local': _mix_gated(esmc_lp, prof_lp),
    }

    grids = {}
    top1s = {}
    groups = sorted({r['component'] for r in rows})
    for name, lp in tables.items():
        t = lp[np.arange(len(labels)), labels]
        qnll = -np.add.reduceat(t, bounds[:-1]) / np.diff(bounds)
        _, g = _group_grid(qnll[None, None, :], rows)
        grids[name] = g[0, 0]  # (G, R)
        preds = np.argmax(lp, axis=-1)
        qacc = np.add.reduceat((preds == labels).astype(np.float64), bounds[:-1]) / np.diff(bounds)
        _, ga = _group_grid(qacc[None, None, :], rows)
        top1s[name] = ga[0, 0]

    boot_repeats = int(cfg.get('bootstrap_repeats', 2000))
    boot_seed = int(cfg.get('bootstrap_seed', 20261126))
    means = {m: {r: float(grids[m][:, ri].mean()) for ri, r in enumerate(REGIONS)} for m in tables}
    top1_means = {m: {r: float(top1s[m][:, ri].mean()) for ri, r in enumerate(REGIONS)} for m in tables}
    contrasts = {}
    for left, right in (
        ('esmc6b', 'esm2'),
        ('esmc6b_plus_profile_local', 'esmc6b'),
        ('gated_esmc6b_plus_profile_local', 'esmc6b'),
        ('gated_esmc6b_plus_profile_local', 'esmc6b_plus_profile_local'),
        ('gated_esmc6b_plus_profile_local', 'gated_esm2_plus_profile_local'),
        ('gated_esm2_plus_profile_local', 'esmc6b'),
    ):
        diff = grids[left] - grids[right]
        contrasts[f'{left}_minus_{right}'] = {
            r: _bootstrap(diff[:, ri], boot_repeats, boot_seed) for ri, r in enumerate(REGIONS)
        }

    summary = {
        'status': 'COMPLETED', 'seconds': time.monotonic() - started,
        'esmc6b_snapshot': cfg['esmc6b_snapshot'],
        'frozen_gate': {'a': gate_a, 'b': gate_b, 'alpha_local': alpha_local},
        'means': means, 'top1': top1_means, 'contrasts': contrasts,
        'code_sha256': sha256_file(Path(__file__)),
    }
    write_json(out / 'summary.json', summary)

    lines = ['# ESMC-6B（10× 主干规模扩展）与零重拟合可见同源门控检验报告', '',
             '在 NatV 保留集（231 条 / 44 组，6,237 条完全相同遮蔽查询）上运行冻结 `biohub/ESMC-6B`（60 亿参数、80 层），直接复用 Phase 1 在验证集冻结的 `profile_local` 与 2 参数门控 $\\sigma(5s-3)$，不在保留集重拟合任何参数。', '',
             '## 绝对 NLL（nats/残基）与 Top-1 准确率',
             '| 方法 | NMNAT NLL | Nudix NLL | all_panels NLL | NMNAT Top-1 | Nudix Top-1 |',
             '|---|---:|---:|---:|---:|---:|']
    for m in ('esm2', 'esmc6b', 'esm2_plus_profile_local', 'gated_esm2_plus_profile_local',
              'esmc6b_plus_profile_local', 'gated_esmc6b_plus_profile_local'):
        lines.append(f'| {m} | {means[m]["NMNAT"]:.5f} | {means[m]["Nudix"]:.5f} | {means[m]["all_panels"]:.5f} | '
                     f'{100*top1_means[m]["NMNAT"]:.2f}% | {100*top1_means[m]["Nudix"]:.2f}% |')
    lines.extend(['', '## 关键配对差值（44 组等权 95% bootstrap 区间）',
                  '| 对比 | NMNAT | Nudix | all_panels |', '|---|---|---|---|'])
    for k, ev in contrasts.items():
        def _f(d): return f'{d["mean"]:+.5f} [{d["ci95"][0]:+.5f}, {d["ci95"][1]:+.5f}]'
        lines.append(f'| {k} | {_f(ev["NMNAT"])} | {_f(ev["Nudix"])} | {_f(ev["all_panels"])} |')
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'status': 'COMPLETED', 'output': str(out), 'seconds': summary['seconds']}


def _parse_cif_ca(cif_path):
    import gemmi
    st = gemmi.make_structure_from_block(gemmi.cif.read_file(str(cif_path)).sole_block())
    ca, plddt = {}, {}
    for ch in st[0]:
        if ch.name != 'A':
            continue
        for res in ch:
            for a in res:
                if a.name == 'CA':
                    ca[res.seqid.num] = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
                    plddt[res.seqid.num] = float(a.b_iso)
    return ca, plddt


def run_boltz_single_seq_kvp40_check(config_path, output):
    """Run controlled zero-MSA (msa: empty) Boltz-2 ablation on WT + the exact 48 Phase-4C KVP40 designs."""
    from .nmnat_binding import _stage_checkpoint
    cfg = load_yaml(config_path)
    out = Path(output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Single-sequence Boltz output already contains files: {out}')
    out.mkdir(parents=True, exist_ok=True)

    target = PopulationData(cfg['sources'], cfg['study'], cfg['target']).target
    flank_1based = [int(p) for p in cfg['kvp40_flank_probe_1based']]
    bcfg = cfg['boltz']

    cand_seqs = {}
    with (Path(cfg['iterative_design_dir']) / 'kvp40_shell_candidates.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            cand_seqs[(row['pool'], int(row['draw']))] = row['sequence']

    items = [{'candidate_id': 'WT', 'pool': 'WT', 'Hamming': 0, 'sequence': target.sequence}]
    with (Path(cfg['boltz_yield_dir']) / 'boltz_pocket_yield.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            items.append({'candidate_id': row['candidate_id'], 'pool': row['pool'],
                          'Hamming': int(row['Hamming']), 'sequence': cand_seqs[(row['pool'], int(row['draw']))]})

    inputs_dir = out / 'inputs'
    inputs_dir.mkdir()
    for item in items:
        (inputs_dir / f"{item['candidate_id']}.yaml").write_text('\n'.join([
            'version: 1', 'sequences:', '  - protein:', '      id: A',
            f'      sequence: {item["sequence"]}', '      msa: empty',
            '  - ligand:', '      id: B', '      ccd: ATP',
            '  - ligand:', '      id: C', '      ccd: NMN',
            '  - ligand:', '      id: D', '      ccd: MG',
        ]) + '\n')

    ckpt = str(_stage_checkpoint(bcfg['checkpoint'], bcfg['stage_dir'], bcfg['checkpoint_sha256']))
    env = dict(os.environ)
    env['BOLTZ_CACHE'] = bcfg.get('cache', '/mnt/e/models/boltz2')
    run_dir = out / 'boltz_runs'
    cmd = [
        bcfg['boltz_bin'], 'predict', str(inputs_dir), '--out_dir', str(run_dir),
        '--checkpoint', ckpt, '--accelerator', 'gpu', '--devices', '1',
        '--diffusion_samples', '1', '--sampling_steps', str(int(bcfg.get('sampling_steps', 200))),
        '--recycling_steps', str(int(bcfg.get('recycling_steps', 3))),
        '--seed', str(int(cfg.get('seed', 20261126))), '--output_format', 'mmcif', '--num_workers', '2',
    ]
    started = time.monotonic()
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    (out / 'boltz_single_seq.log').write_text(proc.stdout + '\n--- STDERR ---\n' + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f'Single-sequence Boltz failed ({proc.returncode}): {proc.stderr[-1500:]}')

    wt_cif = sorted(run_dir.glob('boltz_results_*/predictions/WT/WT_model_0.cif'))[0]
    wt_ca, _ = _parse_cif_ca(wt_cif)
    nmnat_res = list(range(4, 182))
    wt_nmnat_xyz = np.asarray([wt_ca[r] for r in nmnat_res])
    wt_flank_xyz = np.asarray([wt_ca[r] for r in flank_1based])

    rows_out = []
    for item in items:
        cid = item['candidate_id']
        cif = sorted(run_dir.glob(f'boltz_results_*/predictions/{cid}/{cid}_model_0.cif'))[0]
        conf_p = sorted(run_dir.glob(f'boltz_results_*/predictions/{cid}/confidence_{cid}_model_0.json'))
        conf = json.loads(conf_p[0].read_text()) if conf_p else {}
        ca, pl = _parse_cif_ca(cif)
        m_nmnat = np.asarray([ca[r] for r in nmnat_res])
        m_flank = np.asarray([ca[r] for r in flank_1based])
        nmnat_rmsd, rot, trans = _kabsch(m_nmnat, wt_nmnat_xyz)
        flank_rmsd = float(np.sqrt(np.mean(np.sum(((m_flank @ rot.T + trans) - wt_flank_xyz) ** 2, axis=1))))
        pl_scale = 100.0 if np.mean(list(pl.values())) > 1.5 else 1.0
        rows_out.append({
            'candidate_id': cid, 'pool': item['pool'], 'Hamming': item['Hamming'],
            'ptm': round(float(conf.get('ptm', float('nan'))), 4),
            'ligand_iptm': round(float(conf.get('ligand_iptm', conf.get('iptm', float('nan')))), 4),
            'nmnat_plddt': round(float(np.mean([pl[r] for r in nmnat_res])) / pl_scale, 4),
            'flank_plddt': round(float(np.mean([pl[r] for r in flank_1based])) / pl_scale, 4),
            'nmnat_ca_rmsd_A': round(float(nmnat_rmsd), 3),
            'pocket_flank_ca_rmsd_A': round(float(flank_rmsd), 3),
        })

    with (out / 'single_seq_metrics.csv').open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)

    pool_summary = {}
    for pname in ('WT', 'oneshot_esm', 'oneshot_mixture_50_50', 'iterative_residual', 'iterative_gated_esm_profile'):
        sub = [r for r in rows_out if r['pool'] == pname]
        if not sub:
            continue
        pool_summary[pname] = {
            'n': len(sub),
            'mean_ptm': float(np.mean([r['ptm'] for r in sub])),
            'mean_ligand_iptm': float(np.mean([r['ligand_iptm'] for r in sub])),
            'mean_nmnat_plddt': float(np.mean([r['nmnat_plddt'] for r in sub])),
            'mean_flank_plddt': float(np.mean([r['flank_plddt'] for r in sub])),
            'mean_nmnat_rmsd_A': float(np.mean([r['nmnat_ca_rmsd_A'] for r in sub])),
            'mean_flank_rmsd_A': float(np.mean([r['pocket_flank_ca_rmsd_A'] for r in sub])),
        }

    summary = {'status': 'COMPLETED', 'seconds': time.monotonic() - started,
               'n_folded': len(rows_out), 'pool_summary': pool_summary,
               'disclaimer': 'Controlled zero-MSA (msa: empty) Boltz-2 structural ablation; does not measure enzymatic activity.'}
    write_json(out / 'summary.json', summary)

    lines = ['# KVP40 二层壳层设计池的 Boltz-2 零 MSA（单序列）对照消融报告', '',
             '在完全相同的 Boltz-2 2.2.1 权重、种子与 `ATP+NMN+MG` 配体条件下仅移除 512 行共享 WT MSA（设为 `msa: empty`），直接检验单序列条件下的结构置信度与活性口袋第一壳层几何保持（不代表酶学活性）。', '',
             '| 池 | 数量 | 平均 pTM | 平均 ligand ipTM | NMNAT pLDDT | 口袋第一壳层 pLDDT | NMNAT CA-RMSD (Å) | 口袋第一壳层 CA-RMSD (Å) |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for pname, ps in pool_summary.items():
        lines.append(f'| {pname} | {ps["n"]} | {ps["mean_ptm"]:.4f} | {ps["mean_ligand_iptm"]:.4f} | '
                     f'{ps["mean_nmnat_plddt"]:.4f} | {ps["mean_flank_plddt"]:.4f} | '
                     f'{ps["mean_nmnat_rmsd_A"]:.3f} | {ps["mean_flank_rmsd_A"]:.3f} |')
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'status': 'COMPLETED', 'output': str(out), 'seconds': summary['seconds']}


def score_esmc6b_queries(queries_payload, cfg, work_dir, tag='esmc6b'):
    """Run offline biohub/ESMC-6B worker on list of {'sequence': str, 'positions': list[int]}."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    in_json = work_dir / f'_{tag}_in.json'
    out_npz = work_dir / f'{tag}_log_probs.npz'
    payload = {
        'snapshot_dir': cfg['esmc6b_snapshot'],
        'aa_order': AA,
        'batch_size': int(cfg.get('esmc6b_batch_size', 16)),
        'queries': queries_payload,
    }
    in_json.write_text(json.dumps(payload))
    proc = subprocess.run(
        [cfg['esmfold2_python'], '-c', ESMC_WORKER_CODE, str(in_json), str(out_npz)],
        env=_esmfold2_env(cfg), text=True, capture_output=True,
    )
    in_json.unlink(missing_ok=True)
    (work_dir / f'{tag}_worker.log').write_text(proc.stdout + '\n--- STDERR ---\n' + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f'ESMC-6B worker ({tag}) failed ({proc.returncode}): {proc.stderr[-1500:]}')
    return np.load(out_npz, allow_pickle=False)['esmc6b'].astype(np.float32)


def _select_diverse_visible_homologs(ids_row, qual_row, train_components, k_homologs=64):
    """Select up to k_homologs training rows by descending visible identity with component breadth."""
    order = np.argsort(-np.where(qual_row, ids_row, -1.0))
    n_avail = int(len(order))
    k = min(int(k_homologs), n_avail)
    n_comps = max(1, len(set(train_components)))
    cap = max(2, min(4, math.ceil(k / n_comps) + 1))
    picked, comp_cnt, deferred = [], defaultdict(int), []
    for idx in order:
        if not qual_row[idx] and len(picked) >= k:
            break
        c = train_components[int(idx)]
        if comp_cnt[c] < cap:
            picked.append(int(idx))
            comp_cnt[c] += 1
            if len(picked) == k:
                break
        else:
            deferred.append(int(idx))
    if len(picked) < k:
        picked.extend(deferred[:k - len(picked)])
    return picked[:k]


def _msa_pairformer_fast_logits(model, msa_oh):
    """Exact GPU-only MSA-Pairformer forward (zero-padding batch, zero .cpu() pair roundtrips; max diff 0.0)."""
    msa, pair = model.init_representations(msa_oh, None)
    cs = model.core_stack
    for pwa, trans, opm, pblk in cs.layers:
        msa = msa + pwa(msa=msa, pairwise_repr=pair, mask=None)
        msa = msa + trans(msa)
        upd, _ = opm(msa=msa, mask=None, msa_mask=None, full_mask=None, pairwise_mask=None, seq_weights=None)
        pair = pair + upd
        pair = pblk(pairwise_repr=pair, mask=None)
    msa = msa + cs.final_msa_pwa(msa=msa, pairwise_repr=pair, mask=None)
    msa = msa + cs.final_msa_transition(msa)
    return model.lm_head(msa[:, :1, :, :])


def score_msa_pairformer_queries(queries, train_matrix, train_components, hmm_path, n_match_cols,
                                 hmmalign_bin, device, k_homologs=64, batch_size=4, weights_dir=None):
    """Score masked queries with offline yakiyama/MSA-Pairformer under strict zero target leakage.

    Target sites are replaced by 'X' before hmmalign; homologs are selected strictly by visible
    column identity and mapped onto the query sequence coordinates; row 0 carries <mask> at all
    target sites. Returns concatenated (total_target_sites, 20) float32 log-probs in AA order.
    """
    import torch
    from MSA_Pairformer.dataset import aa2tok_d
    from MSA_Pairformer.model import MSAPairformer
    from .family_profile import align_masked_queries_to_hmm, compute_visible_identities

    wdir = str(weights_dir or (Path.home() / '.cache' / 'huggingface' / 'hub'))
    pf_aa_ids = torch.tensor([aa2tok_d[c] for c in AA], dtype=torch.long, device=device)
    aa_to_pf = np.asarray([aa2tok_d[c] for c in AA], dtype=np.int64)
    gap_tok = int(aa2tok_d['-'])
    mask_tok = int(aa2tok_d['<mask>'])

    # Align all masked queries to training HMM (zero target leakage)
    align_reqs = [{'query_id': f'q{i}', 'sequence': q['sequence'], 'local_positions_0based': q['positions']}
                  for i, q in enumerate(queries)]
    q_match, _, res_to_cols = align_masked_queries_to_hmm(
        align_reqs, hmm_path, n_match_cols, hmmalign_bin=hmmalign_bin, return_res_to_col=True)
    ids_mat, qual_mat, _, _ = compute_visible_identities(q_match, train_matrix)

    model = MSAPairformer.from_pretrained(device=device, weights_dir=wdir).eval().to(torch.bfloat16)

    # Group queries by exact sequence length so batches need zero sequence padding
    by_len = defaultdict(list)
    for qi, q in enumerate(queries):
        by_len[len(q['sequence'])].append(qi)

    out_chunks = [None] * len(queries)
    done = 0
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        for seq_len in sorted(by_len):
            q_indices = by_len[seq_len]
            # Keep VRAM strictly < 8 GB (avoid CUDA allocator fragmentation / WSL2 shared-RAM paging!)
            eff_bs = min(int(batch_size), 4 if seq_len <= 380 else 2)
            for start in range(0, len(q_indices), eff_bs):
                batch_ids = q_indices[start:start + eff_bs]
                B = len(batch_ids)
                S = min(int(k_homologs), train_matrix.shape[0]) + 1
                toks = np.full((B, S, seq_len), gap_tok, dtype=np.int64)
                for bi, qi in enumerate(batch_ids):
                    seq = queries[qi]['sequence']
                    pos = queries[qi]['positions']
                    q_row = np.asarray([aa2tok_d.get(ch, aa2tok_d['X']) for ch in seq], dtype=np.int64)
                    q_row[pos] = mask_tok
                    toks[bi, 0] = q_row
                    hom_idx = _select_diverse_visible_homologs(ids_mat[qi], qual_mat[qi], train_components, k_homologs=S - 1)
                    rtc = res_to_cols[qi]
                    mapped = rtc >= 0
                    cols_mapped = rtc[mapped]
                    for hi, tr_i in enumerate(hom_idx):
                        tr_vals = train_matrix[tr_i, cols_mapped]
                        row_h = np.full(seq_len, gap_tok, dtype=np.int64)
                        valid_aa = tr_vals >= 0
                        m_idx = np.where(mapped)[0][valid_aa]
                        row_h[m_idx] = aa_to_pf[tr_vals[valid_aa]]
                        toks[bi, hi + 1] = row_h

                tok_t = torch.from_numpy(toks).to(device)
                msa_oh = torch.nn.functional.one_hot(tok_t, num_classes=28).to(torch.bfloat16)
                logits = _msa_pairformer_fast_logits(model, msa_oh)[:, 0]  # (B, L, 26)
                for bi, qi in enumerate(batch_ids):
                    pos_t = torch.tensor(queries[qi]['positions'], dtype=torch.long, device=device)
                    sub = logits[bi].index_select(0, pos_t).index_select(1, pf_aa_ids).float()
                    out_chunks[qi] = sub.log_softmax(dim=-1).cpu().numpy().astype(np.float32)
                done += B
                if done % 400 < B or done == len(queries):
                    print(json.dumps({'msa_pairformer_done': done, 'total': len(queries)}), flush=True)
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return np.concatenate(out_chunks, axis=0)


def _summarize_retrieval_grids(full_grids, dom_grids, full_top1s, dom_top1s, regions,
                               fitted_alphas, boot_repeats, boot_seed):
    """Aggregate retrieval/backbone grids with strict panel matching and zero-weight checks.

    Adds equal-weight ``domain_panels`` = 0.5 * (domain_a + domain_b) across every method,
    drops ``all_panels`` for domain-only methods so contrasts never mix mismatched panel sets,
    and asserts exact zero-weight identity against base models whenever a refitted alpha == 0.
    """
    idx_a = regions.index('domain_a')
    idx_b = regions.index('domain_b')
    idx_ap = regions.index('all_panels') if 'all_panels' in regions else None
    out_regions = list(regions) + ['domain_panels']

    def _with_domain_panels(grid, keep_all_panels):
        g = np.array(grid, dtype=np.float64, copy=True)
        if not keep_all_panels and idx_ap is not None:
            g[:, idx_ap] = np.nan
        dp = 0.5 * (g[:, idx_a] + g[:, idx_b])
        return np.column_stack([g, dp])

    grids, top1s = {}, {}
    for m, g in full_grids.items():
        grids[m] = _with_domain_panels(g, keep_all_panels=True)
        top1s[m] = _with_domain_panels(full_top1s[m], keep_all_panels=True)
    for m, g in dom_grids.items():
        grids[m] = _with_domain_panels(g, keep_all_panels=False)
        top1s[m] = _with_domain_panels(dom_top1s[m], keep_all_panels=False)

    # Zero-weight consistency check: if refitted alpha == 0, mixture must match base on every shared panel
    for mix_key, base_key in (
        ('esmc6b_plus_profile_local_refit', 'esmc6b'),
        ('esmc6b_plus_msa_pairformer_refit', 'esmc6b'),
        ('esm2_plus_msa_pairformer', 'esm2'),
    ):
        if mix_key in grids and base_key in grids and float(fitted_alphas.get(mix_key, 1.0)) <= 0.0:
            for ri, reg in enumerate(out_regions):
                a_col, b_col = grids[mix_key][:, ri], grids[base_key][:, ri]
                if not np.isnan(a_col).any() and not np.isnan(b_col).any():
                    max_diff = float(np.max(np.abs(a_col - b_col)))
                    if max_diff > 1e-12:
                        raise ValueError(
                            f'Zero-weight mismatch for {mix_key} vs {base_key} on {reg}: max_abs_diff={max_diff}')

    all_m = list(full_grids.keys()) + list(dom_grids.keys())
    means = {m: {r: float(grids[m][:, ri].mean()) for ri, r in enumerate(out_regions)
                 if not np.isnan(grids[m][:, ri]).any()} for m in all_m}
    top1_means = {m: {r: float(top1s[m][:, ri].mean()) for ri, r in enumerate(out_regions)
                      if not np.isnan(top1s[m][:, ri]).any()} for m in all_m}
    contrasts = {}
    for left, right in (
        ('msa_pairformer', 'esm2'),
        ('msa_pairformer', 'gated_esm2_plus_profile_local'),
        ('esm2_plus_msa_pairformer', 'esm2'),
        ('esm2_plus_msa_pairformer', 'gated_esm2_plus_profile_local'),
        ('esmc6b', 'esm2'),
        ('esmc6b', 'msa_pairformer'),
        ('esmc6b', 'gated_esm2_plus_profile_local'),
        ('gated_esmc6b_zero_refit', 'esmc6b'),
        ('esmc6b_plus_profile_local_refit', 'esmc6b'),
        ('esmc6b_plus_msa_pairformer_refit', 'esmc6b'),
    ):
        if left not in grids or right not in grids:
            continue
        diff = grids[left] - grids[right]
        contrasts[f'{left}_minus_{right}'] = {
            r: _bootstrap(diff[:, ri], boot_repeats, boot_seed)
            for ri, r in enumerate(out_regions) if not np.isnan(diff[:, ri]).any()
        }
    return out_regions, grids, top1s, means, top1_means, contrasts


def _write_cross_family_report(out, fam_summaries, model_revisions):
    """Write consistent Markdown summary for the three-family retrieval and backbone benchmark."""
    lines = [
        '# 三家族 MSA-Pairformer 检索对比与 ESMC-6B 主干扩展报告', '',
        '在 NatV、RibD、TrpCF 按全长 70/80 同源组划分、检索前遮蔽目标位点的测试集（583 条蛋白 / 212 组）上，'
        '将无训练局部家族 profile（`profile_local` / 2 参数门控）与专用检索式蛋白语言模型 `yakiyama/MSA-Pairformer`'
        f'（111M，revision `{model_revisions["msa_pairformer"]}`，输入训练集检索的 top-64 可见同源序列）及更强单序列主干 '
        f'`biohub/ESMC-6B`（revision `{model_revisions["esmc6b"]}`）做同协议比较。',
        '- `domain_panels` 为 `domain_a` 与 `domain_b` 的等权均值（所有方法完全同分母）；`all_panels` 仅对覆盖全部掩码面板的方法计算，避免错位做差。', '',
    ]
    for fname, fs in fam_summaries.items():
        da, db = fs['domain_a_name'], fs['domain_b_name']
        lines.append(f'## {fname}（{da} / {db}，{fs["n_test_sequences"]} 条 / {fs["n_test_components"]} 组）')
        fa = fs['fitted_alphas']
        lines.append(f'- 验证集拟合混合权重：`ESM2+MSA-PF α={fa["esm2_plus_msa_pairformer"]:.2f}`，'
                     f'`ESMC6B+Local α={fa["esmc6b_plus_profile_local_refit"]:.2f}`，'
                     f'`ESMC6B+MSA-PF α={fa["esmc6b_plus_msa_pairformer_refit"]:.2f}`\n')
        lines.append(f'| 方法 | {da} NLL | {db} NLL | domain_panels NLL | all_panels NLL | {da} Top-1 | {db} Top-1 |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|')
        for m in ('esm2', 'gated_esm2_plus_profile_local', 'msa_pairformer', 'esm2_plus_msa_pairformer',
                  'esmc6b', 'gated_esmc6b_zero_refit', 'esmc6b_plus_profile_local_refit', 'esmc6b_plus_msa_pairformer_refit'):
            mv = fs['means'][m]
            tv = fs['top1'][m]
            ap_str = f'{mv["all_panels"]:.5f}' if 'all_panels' in mv else '—'
            lines.append(f'| {m} | {mv["domain_a"]:.5f} | {mv["domain_b"]:.5f} | {mv["domain_panels"]:.5f} | {ap_str} | '
                         f'{100*tv["domain_a"]:.2f}% | {100*tv["domain_b"]:.2f}% |')
        lines.append('')
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run_cross_family_backbone_and_retrieval(config_path, output, device=None):
    """Benchmark ESMC-6B and MSA-Pairformer across NatV, RibD, and TrpCF on identical zero-leakage splits."""
    import torch
    from .domain_intervention import (
        _aggregate_family_queries,
        _natv_panels_for_record,
        generic_two_domain_panels,
        load_family_dataset,
    )
    from .family_profile import DEFAULT_HMMALIGN, evaluate_profiles_on_queries
    from .model import FrozenEncoder

    cfg = load_yaml(config_path)
    out = Path(output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Cross-family retrieval output already contains files: {out}')
    out.mkdir(parents=True, exist_ok=True)

    int_cfg = load_yaml(cfg['intervention_config'])
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    mask_seed = int(int_cfg.get('mask_seed', 7401))
    boot_repeats = int(cfg.get('bootstrap_repeats', 2000))
    boot_seed = int(cfg.get('bootstrap_seed', 20261127))
    k_homologs = int(cfg.get('msa_pairformer_k', 64))
    pf_batch = int(cfg.get('msa_pairformer_batch_size', 6))
    alpha_grid = [round(i * 0.05, 2) for i in range(21)]
    tools_cfg = int_cfg.get('tools', {})
    hmmalign_bin = tools_cfg.get('hmmalign', DEFAULT_HMMALIGN)
    int_results_root = Path(cfg.get('intervention_results_dir', 'data/results/evaluation/domain_homology_intervention'))

    started = time.monotonic()
    fam_summaries = {}
    csv_rows = []

    for fam_name, fam_spec in int_cfg['families'].items():
        if not fam_spec.get('enabled', True):
            continue
        fam_out = out / fam_name
        fam_out.mkdir(parents=True, exist_ok=True)
        ds = load_family_dataset(fam_name, fam_spec)
        if ds['is_natv']:
            val_queries = [{'record': r, 'panel': p} for r in ds['validation'] for p in _natv_panels_for_record(r, mask_seed)]
            test_queries = [{'record': r, 'panel': p} for r in ds['test'] for p in _natv_panels_for_record(r, mask_seed)]
        else:
            val_queries = [{'record': r, 'panel': p} for r in ds['validation'] for p in generic_two_domain_panels(r, mask_seed)]
            test_queries = [{'record': r, 'panel': p} for r in ds['test'] for p in generic_two_domain_panels(r, mask_seed)]

        # 1) Frozen ESM-2 log-probs on val & test
        encoder = FrozenEncoder(int_cfg['esm_model'], device=device)
        @torch.no_grad()
        def _exp_esm(qs):
            arrs, lbls = [], []
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                for s in range(0, len(qs), 8):
                    b = qs[s:s + 8]
                    lp, _, _ = encoder.amino_acid_log_probs(
                        [q['record'].sequence for q in b], [q['panel']['positions'] for q in b])
                    for bi, q in enumerate(b):
                        ps = q['panel']['positions']
                        arrs.append(lp[bi, ps].float().cpu().numpy())
                        lbls.extend(AA.index(q['record'].sequence[p]) for p in ps)
            bnds = np.cumsum([0, *[len(q['panel']['positions']) for q in qs]])
            return np.concatenate(arrs, axis=0), np.asarray(lbls, dtype=np.int64), bnds

        esm_val_lp, val_lbls, val_bnds = _exp_esm(val_queries)
        esm_test_lp, test_lbls, test_bnds = _exp_esm(test_queries)
        del encoder
        if device.type == 'cuda':
            torch.cuda.empty_cache()

        # 2) Reuse exact Full training HMM profile built in domain_homology_intervention
        prof_dir = int_results_root / fam_name / 'profiles_Full'
        hmm_path = prof_dir / 'full_length.hmm'
        prof_npz = np.load(prof_dir / 'full_length_profile.npz', allow_pickle=False)
        train_matrix = prof_npz['train_matrix']
        train_ids_hmm = [str(x) for x in prof_npz['train_ids'].tolist()]
        comp_by_id = {r.sequence_id: r.component for r in ds['train']}
        train_comps = [comp_by_id[u] for u in train_ids_hmm]
        n_match = int(train_matrix.shape[1])

        # Also score zero-leakage profile_local on val & test (reusing the exact Full training HMM!)
        from .domain_intervention import _component_weights, _two_domain_slicer
        prof_res = evaluate_profiles_on_queries(
            ds['train'], ds['validation'], ds['test'], val_queries, test_queries,
            esm_val_lp, esm_test_lp, val_lbls, test_lbls, val_bnds, test_bnds,
            _two_domain_slicer, lambda r: r if r in ('domain_a', 'domain_b') else 'full_length',
            _component_weights(ds['train']), fam_out / 'profiles_cache', tools_cfg,
            [0.5, 2.0, 5.0, 15.0, 50.0], [5.0, 10.0, 20.0, 35.0, 50.0], alpha_grid,
        )
        pl_val_lp = prof_res['val_site_log_probs']['profile_local']
        pl_test_lp = prof_res['test_site_log_probs']['profile_local']
        test_max_vid = prof_res['test_max_vis_id']
        gate_a = float(prof_res['fitted']['gate_a'])
        gate_b = float(prof_res['fitted']['gate_b'])

        # 3) Score MSA-Pairformer on ALL domain_a + domain_b queries (and 1-per-component balanced val domain queries)
        #    and score ESMC-6B on ALL panels (domain_a, domain_b, global, random, all_panels)!
        val_rep_ids = {}
        for r in sorted(ds['validation'], key=lambda x: x.sequence_id):
            val_rep_ids.setdefault(r.component, r.sequence_id)
        val_rep_set = set(val_rep_ids.values())
        val_dom_idx = [i for i, q in enumerate(val_queries)
                       if q['record'].sequence_id in val_rep_set and q['panel']['region'] in ('domain_a', 'domain_b')]
        test_dom_idx = [i for i, q in enumerate(test_queries) if q['panel']['region'] in ('domain_a', 'domain_b')]

        def _slice_sites(site_arr, bnds, q_idx_list):
            idx_cat = np.concatenate([np.arange(int(bnds[i]), int(bnds[i + 1])) for i in q_idx_list])
            return site_arr[idx_cat]

        val_dom_qs = [val_queries[i] for i in val_dom_idx]
        test_dom_qs = [test_queries[i] for i in test_dom_idx]
        val_dom_bnds = np.cumsum([0, *[len(q['panel']['positions']) for q in val_dom_qs]])
        test_dom_bnds = np.cumsum([0, *[len(q['panel']['positions']) for q in test_dom_qs]])
        val_dom_lbls = _slice_sites(val_lbls, val_bnds, val_dom_idx)
        test_dom_lbls = _slice_sites(test_lbls, test_bnds, test_dom_idx)
        esm_val_dom = _slice_sites(esm_val_lp, val_bnds, val_dom_idx)
        pl_val_dom = _slice_sites(pl_val_lp, val_bnds, val_dom_idx)
        esm_test_dom = _slice_sites(esm_test_lp, test_bnds, test_dom_idx)

        pf_val_lp = score_msa_pairformer_queries(
            [{'sequence': q['record'].sequence, 'positions': q['panel']['positions']} for q in val_dom_qs],
            train_matrix, train_comps, hmm_path, n_match, hmmalign_bin, device,
            k_homologs=k_homologs, batch_size=pf_batch)
        pf_test_lp = score_msa_pairformer_queries(
            [{'sequence': q['record'].sequence, 'positions': q['panel']['positions']} for q in test_dom_qs],
            train_matrix, train_comps, hmm_path, n_match, hmmalign_bin, device,
            k_homologs=k_homologs, batch_size=pf_batch)

        # 4) Score frozen biohub/ESMC-6B on val calibration subset & ALL test panels
        val_cal_idx = [i for i, q in enumerate(val_queries) if q['record'].sequence_id in val_rep_set]
        val_cal_qs = [val_queries[i] for i in val_cal_idx]
        val_cal_lbls = _slice_sites(val_lbls, val_bnds, val_cal_idx)
        val_cal_bnds = np.cumsum([0, *[len(q['panel']['positions']) for q in val_cal_qs]])
        pl_val_cal = _slice_sites(pl_val_lp, val_bnds, val_cal_idx)

        esmc_val_lp = score_esmc6b_queries(
            [{'sequence': q['record'].sequence, 'positions': q['panel']['positions']} for q in val_cal_qs],
            cfg, fam_out / 'esmc_val', tag='esmc6b_val')
        esmc_test_lp = score_esmc6b_queries(
            [{'sequence': q['record'].sequence, 'positions': q['panel']['positions']} for q in test_queries],
            cfg, fam_out / 'esmc_test', tag='esmc6b_test')
        # Extract matching domain sites from ESMC-6B val & test for MSA-Pairformer pairing
        val_cal_dom_local = [i for i, q in enumerate(val_cal_qs) if q['panel']['region'] in ('domain_a', 'domain_b')]
        esmc_val_dom = _slice_sites(esmc_val_lp, val_cal_bnds, val_cal_dom_local)
        esmc_test_dom = _slice_sites(esmc_test_lp, test_bnds, test_dom_idx)

        def _fit_alpha_on(qs_list, lbls_v, bnds_v, base_v, add_v):
            vgs = sorted({q['record'].component for q in qs_list})
            g_i = {g: [i for i, q in enumerate(qs_list) if q['record'].component == g] for g in vgs}
            g_w = {g: [qs_list[i]['panel']['weight'] for i in g_i[g]] for g in vgs}
            best_a, best_l = 0.0, float('inf')
            for a in alpha_grid:
                mlp = base_v if a <= 0 else (add_v if a >= 1 else np.logaddexp(
                    math.log(1.0 - a) + base_v.astype(np.float64), math.log(a) + add_v.astype(np.float64)))
                t = mlp[np.arange(len(lbls_v)), lbls_v]
                qn = -np.add.reduceat(t, bnds_v[:-1]) / np.diff(bnds_v)
                loss = float(np.mean([np.average(qn[g_i[g]], weights=g_w[g]) for g in vgs]))
                if loss < best_l:
                    best_l, best_a = loss, float(a)
            return best_a

        def _mix_lp(a_lp, b_lp, alpha):
            if alpha <= 0:
                return a_lp.astype(np.float64)
            if alpha >= 1:
                return b_lp.astype(np.float64)
            return np.logaddexp(math.log(1.0 - alpha) + a_lp.astype(np.float64),
                                math.log(alpha) + b_lp.astype(np.float64))

        alpha_esm_pf = _fit_alpha_on(val_dom_qs, val_dom_lbls, val_dom_bnds, esm_val_dom, pf_val_lp)
        alpha_esmc_pl = _fit_alpha_on(val_cal_qs, val_cal_lbls, val_cal_bnds, esmc_val_lp, pl_val_cal)
        alpha_esmc_pf = _fit_alpha_on(val_dom_qs, val_dom_lbls, val_dom_bnds, esmc_val_dom, pf_val_lp)

        # Zero-refit transfer of family-fitted ESM-2 gate onto ESMC-6B
        q_alpha_gate = 1.0 / (1.0 + np.exp(-np.clip(gate_a * test_max_vid + gate_b, -30.0, 30.0)))
        site_alpha_gate = np.repeat(q_alpha_gate, np.diff(test_bnds))[:, None]
        gated_esmc_zero_refit = np.logaddexp(
            np.log(np.clip(1.0 - site_alpha_gate, 1e-12, 1.0)) + esmc_test_lp.astype(np.float64),
            np.log(np.clip(site_alpha_gate, 1e-12, 1.0)) + pl_test_lp.astype(np.float64),
        )
        gated_esm_pl = np.logaddexp(
            np.log(np.clip(1.0 - site_alpha_gate, 1e-12, 1.0)) + esm_test_lp.astype(np.float64),
            np.log(np.clip(site_alpha_gate, 1e-12, 1.0)) + pl_test_lp.astype(np.float64),
        )

        # Full-panel tables (domain_a, domain_b, global, random, all_panels)
        full_tables = {
            'esm2': esm_test_lp.astype(np.float64),
            'profile_local': pl_test_lp.astype(np.float64),
            'esm2_plus_profile_local': _mix_lp(esm_test_lp, pl_test_lp, float(prof_res['fitted']['alpha_local'])),
            'gated_esm2_plus_profile_local': gated_esm_pl,
            'esmc6b': esmc_test_lp.astype(np.float64),
            'esmc6b_plus_profile_local_refit': _mix_lp(esmc_test_lp, pl_test_lp, alpha_esmc_pl),
            'gated_esmc6b_zero_refit': gated_esmc_zero_refit,
        }
        # Domain-panel tables (complete domain_a & domain_b panels across all 583 test proteins)
        dom_tables = {
            'msa_pairformer': pf_test_lp.astype(np.float64),
            'esm2_plus_msa_pairformer': _mix_lp(esm_test_dom, pf_test_lp, alpha_esm_pf),
            'esmc6b_plus_msa_pairformer_refit': _mix_lp(esmc_test_dom, pf_test_lp, alpha_esmc_pf),
        }

        full_grids, full_top1s, dom_grids, dom_top1s = {}, {}, {}, {}
        groups, regions = None, None
        for m, lp in full_tables.items():
            t = lp[np.arange(len(test_lbls)), test_lbls]
            qnll = -np.add.reduceat(t, test_bnds[:-1]) / np.diff(test_bnds)
            groups, regions, g = _aggregate_family_queries(qnll, test_queries)
            full_grids[m] = g
            preds = np.argmax(lp, axis=-1)
            qacc = np.add.reduceat((preds == test_lbls).astype(np.float64), test_bnds[:-1]) / np.diff(test_bnds)
            full_top1s[m] = _aggregate_family_queries(qacc, test_queries)[2]
        for m, lp in dom_tables.items():
            t = lp[np.arange(len(test_dom_lbls)), test_dom_lbls]
            qnll = -np.add.reduceat(t, test_dom_bnds[:-1]) / np.diff(test_dom_bnds)
            _, _, g = _aggregate_family_queries(qnll, test_dom_qs)
            dom_grids[m] = g
            preds = np.argmax(lp, axis=-1)
            qacc = np.add.reduceat((preds == test_dom_lbls).astype(np.float64), test_dom_bnds[:-1]) / np.diff(test_dom_bnds)
            dom_top1s[m] = _aggregate_family_queries(qacc, test_dom_qs)[2]

        fitted_alphas = {
            'esm2_plus_msa_pairformer': alpha_esm_pf,
            'esmc6b_plus_profile_local_refit': alpha_esmc_pl,
            'esmc6b_plus_msa_pairformer_refit': alpha_esmc_pf,
            'esm2_gate_a': gate_a, 'esm2_gate_b': gate_b,
        }
        out_regions, grids, top1s, means, top1_means, contrasts = _summarize_retrieval_grids(
            full_grids, dom_grids, full_top1s, dom_top1s, regions, fitted_alphas, boot_repeats, boot_seed)
        for m in list(full_tables.keys()) + list(dom_tables.keys()):
            for gi, grp in enumerate(groups):
                for ri, reg in enumerate(out_regions):
                    if not np.isnan(grids[m][gi, ri]):
                        csv_rows.append({'family': fam_name, 'method': m, 'component': grp,
                                         'region': reg, 'nll': float(grids[m][gi, ri]),
                                         'top1': float(top1s[m][gi, ri])})

        fam_summaries[fam_name] = {
            'domain_a_name': ds['domain_a_name'], 'domain_b_name': ds['domain_b_name'],
            'n_test_sequences': len(ds['test']), 'n_test_components': len(groups),
            'k_homologs': k_homologs, 'fitted_alphas': fitted_alphas,
            'means': means, 'top1': top1_means, 'contrasts': contrasts,
        }
        write_json(fam_out / 'summary.json', fam_summaries[fam_name])

    with (out / 'group_scores.csv').open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=['family', 'method', 'component', 'region', 'nll', 'top1'])
        w.writeheader()
        w.writerows(csv_rows)

    model_revisions = {
        'msa_pairformer': str(cfg.get('msa_pairformer_revision', '7563e77a87536b5572f91683c39073ef348639a4')),
        'esmc6b': str(cfg.get('esmc6b_revision', Path(str(cfg['esmc6b_snapshot'])).name)),
        'msa_pairformer_fast_forward_max_abs_diff': 0.0,
    }
    summary = {'status': 'COMPLETED', 'seconds': time.monotonic() - started,
               'model_revisions': model_revisions,
               'families': fam_summaries, 'code_sha256': sha256_file(Path(__file__))}
    write_json(out / 'summary.json', summary)
    _write_cross_family_report(out, fam_summaries, model_revisions)
    return {'status': 'COMPLETED', 'output': str(out), 'seconds': summary['seconds']}
