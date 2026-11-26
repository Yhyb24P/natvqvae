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
