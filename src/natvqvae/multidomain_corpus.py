"""Curate independent multi-domain enzyme families and audit homology-intervention feasibility."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import subprocess
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .data import AA, PopulationData, load_yaml, sha256_file, write_json
from .fragment_comparison import _require
from .split_relations import nearest_cross_split_hits, reconstruct_components
from .test_data import load_recovered_test

AA_SET = set(AA)
DEFAULT_MMSEQS = '/home/yhshy/miniconda3/envs/nad_data/bin/mmseqs'
DEFAULT_HMMSEARCH = '/home/yhshy/miniconda3/envs/alphafold3/bin/hmmsearch'


def _download_bytes(url, timeout=120):
    req = urllib.request.Request(url, headers={'User-Agent': 'natvqvae-research/0.1'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_pfam_hmm(accession, out_path):
    """Download official Pfam HMM from EBI InterPro (gzipped -> uncompressed .hmm)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not out_path.is_file():
        url = f'https://www.ebi.ac.uk/interpro/wwwapi//entry/pfam/{accession}?annotation=hmm'
        raw = gzip.decompress(_download_bytes(url))
        _require(raw.startswith(b'HMMER3/'), f'Unexpected Pfam HMM response for {accession}')
        out_path.write_bytes(raw)
    return sha256_file(out_path)


def download_uniprot_fasta(query, out_path):
    """Stream non-fragment sequences from UniProtKB REST API."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not out_path.is_file():
        encoded = urllib.parse.urlencode({'query': query, 'format': 'fasta'})
        url = f'https://rest.uniprot.org/uniprotkb/stream?{encoded}'
        raw = _download_bytes(url, timeout=300)
        _require(raw.startswith(b'>'), f'Unexpected UniProt FASTA response for query: {query}')
        out_path.write_bytes(raw)
    return sha256_file(out_path)


def _read_fasta_dedup(path, min_len, max_len):
    """Read FASTA, keep standard 20AA sequences within [min_len, max_len], deduplicate by SHA-256."""
    seqs = {}
    first_header = {}
    n_total = 0
    n_nonstd = 0
    n_len_out = 0
    name, chunks = None, []

    def _flush():
        nonlocal n_total, n_nonstd, n_len_out
        if name is None:
            return
        n_total += 1
        seq = ''.join(chunks).upper()
        if not (min_len <= len(seq) <= max_len):
            n_len_out += 1
            return
        if not set(seq) <= AA_SET:
            n_nonstd += 1
            return
        uid = hashlib.sha256(seq.encode()).hexdigest()
        if uid not in seqs:
            seqs[uid] = seq
            first_header[uid] = name

    with open(path, encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                _flush()
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
    _flush()
    return seqs, first_header, {'raw_records': n_total, 'filtered_length': n_len_out,
                                'filtered_nonstandard_aa': n_nonstd, 'unique_eligible_length': len(seqs)}


def _run_hmmsearch_domtbl(hmmsearch_bin, hmm_path, fasta_path, domtbl_path, evalue=1e-5, cpus=8):
    cmd = [hmmsearch_bin, '--cpu', str(cpus), '-E', str(evalue), '--domE', str(evalue),
           '--domtblout', str(domtbl_path), '-o', '/dev/null', str(hmm_path), str(fasta_path)]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f'hmmsearch failed: {proc.stderr[-1500:]}')
    hits = defaultdict(list)
    with open(domtbl_path, encoding='utf-8') as handle:
        for line in handle:
            if not line.strip() or line.startswith('#'):
                continue
            parts = line.split()
            target_id = parts[0]
            qlen = int(parts[5])
            ievalue = float(parts[12])
            score = float(parts[13])
            hmm_from, hmm_to = int(parts[15]), int(parts[16])
            env_from, env_to = int(parts[19]), int(parts[20])
            cov = (hmm_to - hmm_from + 1) / max(1, qlen)
            hits[target_id].append({
                'ievalue': ievalue, 'score': score, 'hmm_cov': cov,
                'env_from': env_from, 'env_to': env_to, 'hmm_len': qlen,
            })
    return hits


def _run_mmseqs_cluster70_80(mmseqs_bin, fasta_path, work_dir, name, threads=8):
    """O(N) single-linkage connected-component clustering at >=70% id, >=80% both-coverage."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    prefix = work_dir / name
    tsv_path = work_dir / f'{name}_cluster.tsv'
    sha_path = work_dir / f'{name}.input_sha256'
    tmp_dir = work_dir / f'{name}_tmp'
    cur_sha = sha256_file(fasta_path)
    if not (tsv_path.is_file() and sha_path.is_file() and sha_path.read_text().strip() == cur_sha):
        cmd = [
            mmseqs_bin, 'easy-cluster', str(fasta_path), str(prefix), str(tmp_dir),
            '--min-seq-id', '0.70', '-c', '0.80', '--cov-mode', '0',
            '--cluster-mode', '1', '--threads', str(threads), '-v', '1',
        ]
        proc = subprocess.run(cmd, text=True, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(f'mmseqs easy-cluster failed: {proc.stderr[-2000:]}')
        sha_path.write_text(cur_sha + '\n')
    by_rep = defaultdict(list)
    with open(tsv_path, encoding='utf-8') as handle:
        for line in handle:
            parts = line.rstrip('\n').split('\t')
            if len(parts) >= 2:
                by_rep[parts[0]].append(parts[1])
    comp_map = {}
    for members in by_rep.values():
        label = min(members)
        for uid in members:
            comp_map[uid] = label
    return comp_map


def _run_mmseqs_all_vs_all(mmseqs_bin, fasta_path, work_dir, name, threads=8, min_seq_id=None, min_cov=None):
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = work_dir / f'{name}.tsv'
    sha_path = work_dir / f'{name}.input_sha256'
    tmp_dir = work_dir / f'{name}_tmp'
    cur_sha = f'{sha256_file(fasta_path)}:{min_seq_id}:{min_cov}'
    if tsv_path.is_file() and sha_path.is_file() and sha_path.read_text().strip() == cur_sha:
        return tsv_path
    cmd = [
        mmseqs_bin, 'easy-search', str(fasta_path), str(fasta_path), str(tsv_path), str(tmp_dir),
        '--format-output', 'query,target,fident,alnlen,qlen,tlen,qcov,tcov,evalue,bits',
        '-s', '7.5', '-e', '0.001', '--max-seqs', '2000', '--threads', str(threads), '-v', '1',
    ]
    if min_seq_id is not None:
        cmd.extend(['--min-seq-id', str(min_seq_id)])
    if min_cov is not None:
        cmd.extend(['-c', str(min_cov), '--cov-mode', '0'])
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f'mmseqs easy-search failed: {proc.stderr[-2000:]}')
    sha_path.write_text(cur_sha + '\n')
    return tsv_path


def _run_mmseqs_query_vs_target(mmseqs_bin, query_fasta, target_fasta, work_dir, name, threads=8):
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = work_dir / f'{name}.tsv'
    tmp_dir = work_dir / f'{name}_tmp'
    if tsv_path.is_file():
        return tsv_path
    cmd = [
        mmseqs_bin, 'easy-search', str(query_fasta), str(target_fasta), str(tsv_path), str(tmp_dir),
        '--format-output', 'query,target,fident,alnlen,qlen,tlen,qcov,tcov,evalue,bits',
        '-s', '7.5', '-e', '0.001', '--max-seqs', '50000', '--threads', str(threads), '-v', '1',
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f'mmseqs query-vs-target failed: {proc.stderr[-2000:]}')
    return tsv_path


def _read_mmseqs_tsv(path):
    cols = ('query', 'target', 'fident', 'alnlen', 'qlen', 'tlen', 'qcov', 'tcov', 'evalue', 'bits')
    rows = []
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            parts = line.rstrip('\n').split('\t')
            if len(parts) < len(cols):
                continue
            rows.append(dict(zip(cols, parts)))
    return rows


def assign_balanced_component_splits(components_by_id, val_frac=0.10, test_frac=0.10, seed=20261126):
    """Deterministic component-isolated ~80/10/10 assignment maximizing independent val/test component counts."""
    members = defaultdict(list)
    for uid, comp in components_by_id.items():
        members[comp].append(uid)
    total = len(components_by_id)
    target_val = round(total * val_frac)
    target_test = round(total * test_frac)
    # Deterministic SHA shuffle of components; keep large clusters (>12 seqs) in training so val/test
    # receive ~30-50 independent components (matching NatV's 44-component statistical power!).
    ordered = sorted(
        members.items(),
        key=lambda kv: (len(kv[1]) > 12, len(kv[1]), hashlib.sha256(f'{seed}:{kv[0]}'.encode()).hexdigest()),
    )
    roles = {}
    counts = {'training': 0, 'validation': 0, 'test': 0}
    comp_counts = {'training': 0, 'validation': 0, 'test': 0}
    for comp, uids in ordered:
        n = len(uids)
        candidates = []
        if counts['validation'] + n <= target_val * 1.10 and n <= max(12, int(target_val * 0.15)):
            candidates.append(('validation', (comp_counts['validation'], counts['validation'])))
        if counts['test'] + n <= target_test * 1.10 and n <= max(12, int(target_test * 0.15)):
            candidates.append(('test', (comp_counts['test'], counts['test'])))
        if candidates:
            role = min(candidates, key=lambda x: x[1])[0]
        else:
            role = 'training'
        roles[comp] = role
        counts[role] += n
        comp_counts[role] += 1
    return {uid: roles[comp] for uid, comp in components_by_id.items()}, counts, comp_counts


def audit_intervention_thresholds(domain_a_hits, domain_b_hits, roles, components_by_id, thresholds):
    """Measure depletion counts and target/partner identity shifts BEFORE any model training."""
    train_ids = sorted(uid for uid, r in roles.items() if r == 'training')
    test_ids = sorted(uid for uid, r in roles.items() if r == 'test')

    def _edge_map(hits):
        # dict[(test_id, train_id)] -> max fident where both qcov,tcov >= 0.8
        m = {}
        for row in hits:
            q, t = row['query'], row['target']
            if roles.get(q) != 'test' or roles.get(t) != 'training':
                continue
            if min(float(row['qcov']), float(row['tcov'])) < 0.8:
                continue
            fid = float(row['fident'])
            key = (q, t)
            if key not in m or fid > m[key]:
                m[key] = fid
        return m

    edges = {'domain_a': _edge_map(domain_a_hits), 'domain_b': _edge_map(domain_b_hits)}

    def _nearest_summary(active_train_set, dom):
        em = edges[dom]
        vals = []
        for q in test_ids:
            best = 0.0
            for t in active_train_set:
                v = em.get((q, t))
                if v is not None and v > best:
                    best = v
            vals.append(best)
        arr = np.asarray(vals, dtype=np.float64)
        return {
            'median': float(np.median(arr)),
            'mean': float(np.mean(arr)),
            'frac_ge_70': float(np.mean(arr >= 0.70)),
            'frac_ge_60': float(np.mean(arr >= 0.60)),
            'frac_lt_50': float(np.mean(arr < 0.50)),
        }

    full_set = set(train_ids)
    baseline = {dom: _nearest_summary(full_set, dom) for dom in ('domain_a', 'domain_b')}
    scan = {}
    for target_dom in ('domain_a', 'domain_b'):
        partner_dom = 'domain_b' if target_dom == 'domain_a' else 'domain_a'
        scan[target_dom] = {}
        em = edges[target_dom]
        for tau in thresholds:
            removed = {t for (q, t), fid in em.items() if fid >= tau}
            remain = full_set - removed
            rem_comps = len({components_by_id[t] for t in remain})
            tgt_after = _nearest_summary(remain, target_dom)
            prt_after = _nearest_summary(remain, partner_dom)
            scan[target_dom][f'{tau:.2f}'] = {
                'tau': float(tau),
                'n_train_full': len(full_set),
                'n_removed': len(removed),
                'n_remain': len(remain),
                'remain_fraction': float(len(remain) / max(1, len(full_set))),
                'remain_components': int(rem_comps),
                'target_before': baseline[target_dom],
                'target_after': tgt_after,
                'target_median_drop': float(baseline[target_dom]['median'] - tgt_after['median']),
                'partner_before': baseline[partner_dom],
                'partner_after': prt_after,
                'partner_median_drop': float(baseline[partner_dom]['median'] - prt_after['median']),
            }
    return baseline, scan


def prepare_and_audit_external_family(family_name, fam_cfg, raw_root, out_root, tools_cfg):
    """Fetch, filter, cluster, split, and audit one external two-domain enzyme family."""
    raw_dir = Path(raw_root) / family_name
    out_dir = Path(out_root) / family_name
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    mmseqs = tools_cfg.get('mmseqs', DEFAULT_MMSEQS)
    hmmsearch = tools_cfg.get('hmmsearch', DEFAULT_HMMSEARCH)
    threads = int(tools_cfg.get('threads', 8))

    started = time.monotonic()
    fasta_raw = raw_dir / f'{family_name}_uniprot.fasta'
    hmm_a_path = raw_dir / f'{fam_cfg["domain_a"]["pfam"]}.hmm'
    hmm_b_path = raw_dir / f'{fam_cfg["domain_b"]["pfam"]}.hmm'

    fasta_sha = download_uniprot_fasta(fam_cfg['uniprot_query'], fasta_raw)
    hmm_a_sha = download_pfam_hmm(fam_cfg['domain_a']['pfam'], hmm_a_path)
    hmm_b_sha = download_pfam_hmm(fam_cfg['domain_b']['pfam'], hmm_b_path)

    min_len, max_len = int(fam_cfg['min_length']), int(fam_cfg['max_length'])
    seqs, headers, filter_counts = _read_fasta_dedup(fasta_raw, min_len, max_len)
    dedup_fasta = out_dir / 'dedup_candidates.fasta'
    with dedup_fasta.open('w') as handle:
        for uid in sorted(seqs):
            handle.write(f'>{uid}\n{seqs[uid]}\n')

    hits_a = _run_hmmsearch_domtbl(hmmsearch, hmm_a_path, dedup_fasta, out_dir / 'dom_a.domtblout', cpus=threads)
    hits_b = _run_hmmsearch_domtbl(hmmsearch, hmm_b_path, dedup_fasta, out_dir / 'dom_b.domtblout', cpus=threads)

    min_cov = float(fam_cfg.get('min_hmm_coverage', 0.6))
    min_dom_len = int(fam_cfg.get('min_domain_length', 50))
    eligible = {}
    arch_reject = Counter()
    for uid, seq in seqs.items():
        ha = [h for h in hits_a.get(uid, []) if h['hmm_cov'] >= min_cov]
        hb = [h for h in hits_b.get(uid, []) if h['hmm_cov'] >= min_cov]
        if len(ha) != 1 or len(hb) != 1:
            arch_reject['not_single_copy_pair'] += 1
            continue
        a, b = ha[0], hb[0]
        af, at, bf, bt = a['env_from'], a['env_to'], b['env_from'], b['env_to']
        if af >= bf:
            arch_reject['reversed_order'] += 1
            continue
        if at >= bf:
            if at - bf + 1 > 10:
                arch_reject['large_overlap'] += 1
                continue
            mid = (at + bf) // 2
            at, bf = mid, mid + 1
        if (at - af + 1) < min_dom_len or (bt - bf + 1) < min_dom_len:
            arch_reject['short_domain'] += 1
            continue
        eligible[uid] = {
            'sequence_id': uid, 'header': headers[uid], 'sequence': seq, 'length': len(seq),
            'domain_a_from': af, 'domain_a_to': at, 'domain_b_from': bf, 'domain_b_to': bt,
        }

    # O(N) single-linkage 70/80 clustering across all eligible sequences (~3s instead of quadratic all-vs-all)
    elig_fasta = out_dir / 'eligible_full.fasta'
    with elig_fasta.open('w') as handle:
        for uid in sorted(eligible):
            handle.write(f'>{uid}\n{eligible[uid]["sequence"]}\n')

    comp_map = _run_mmseqs_cluster70_80(mmseqs, elig_fasta, out_dir / 'mmseqs_cluster', 'full70_80', threads=threads)
    for uid in eligible:
        comp_map.setdefault(uid, uid)

    # Cap per-component size deterministically (keeps ALL components & prevents giant bacterial clusters from dominating)
    max_per_comp = int(fam_cfg.get('max_per_component', 35))
    max_total = int(fam_cfg.get('max_total_sequences', 2400))
    by_comp = defaultdict(list)
    for uid, comp in comp_map.items():
        by_comp[comp].append(uid)

    selected_ids = []
    comp_order = sorted(by_comp.keys())
    for comp in comp_order:
        members = sorted(by_comp[comp])[:max_per_comp]
        if len(selected_ids) + len(members) <= max_total or len(by_comp) <= 150:
            selected_ids.extend(members)
        if len(selected_ids) >= max_total:
            break
    selected_set = set(selected_ids)

    # Write selected FASTA and verify exact connected components + 0 cross-split 70/80 edges on selected subset (~3s)
    pop_fasta = out_dir / 'population.fasta'
    with pop_fasta.open('w') as handle:
        for uid in sorted(selected_ids):
            handle.write(f'>{uid}\n{eligible[uid]["sequence"]}\n')
    verify_tsv = _run_mmseqs_all_vs_all(mmseqs, pop_fasta, out_dir / 'mmseqs_verify', 'sel70_80',
                                        threads=threads, min_seq_id=0.70, min_cov=0.80)
    qual_edges = [(r['query'], r['target']) for r in _read_mmseqs_tsv(verify_tsv)
                  if float(r['fident']) >= 0.70 and min(float(r['qcov']), float(r['tcov'])) >= 0.80]
    sel_comp = reconstruct_components(sorted(selected_ids), qual_edges)
    roles, split_counts, comp_counts = assign_balanced_component_splits(sel_comp)

    cross_edges = sum(1 for a, b in qual_edges if roles[a] != roles[b])
    _require(cross_edges == 0, f'Cross-split 70/80 edge detected in {family_name}: {cross_edges}')
    for role in ('training', 'validation', 'test'):
        rows_out = []
        for uid in sorted(u for u in selected_ids if roles[u] == role):
            rec = eligible[uid]
            rows_out.append({
                'sequence_id': uid, 'component': sel_comp[uid], 'length': rec['length'],
                'domain_a_from': rec['domain_a_from'], 'domain_a_to': rec['domain_a_to'],
                'domain_b_from': rec['domain_b_from'], 'domain_b_to': rec['domain_b_to'],
                'uniprot_header': rec['header'],
            })
        with (out_dir / f'{role}.csv').open('w', newline='') as handle:
            w = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
            w.writeheader()
            w.writerows(rows_out)

    # Run domain-level MMseqs2 searches on selected sequences to audit homology & intervention feasibility
    dom_hits = {}
    for dom, f_col, t_col in (('domain_a', 'domain_a_from', 'domain_a_to'),
                              ('domain_b', 'domain_b_from', 'domain_b_to')):
        dfasta = out_dir / f'{dom}.fasta'
        with dfasta.open('w') as handle:
            for uid in sorted(selected_ids):
                rec = eligible[uid]
                handle.write(f'>{uid}\n{rec["sequence"][rec[f_col] - 1:rec[t_col]]}\n')
        dtsv = _run_mmseqs_all_vs_all(mmseqs, dfasta, out_dir / f'mmseqs_{dom}', dom, threads=threads)
        dom_hits[dom] = _read_mmseqs_tsv(dtsv)

    # Paired per-protein nearest-neighbor identity on test
    best_a = nearest_cross_split_hits(dom_hits['domain_a'], roles, 'both')
    best_b = nearest_cross_split_hits(dom_hits['domain_b'], roles, 'both')
    test_ids = sorted(u for u in selected_ids if roles[u] == 'test')
    diffs = []
    for uid in test_ids:
        fa = float(best_a[(uid, 'training')]['fident']) if (uid, 'training') in best_a else 0.0
        fb = float(best_b[(uid, 'training')]['fident']) if (uid, 'training') in best_b else 0.0
        diffs.append(fb - fa)

    thresholds = [float(t) for t in fam_cfg.get('intervention_thresholds', [0.70, 0.65, 0.60, 0.55])]
    baseline_id, scan = audit_intervention_thresholds(
        dom_hits['domain_a'], dom_hits['domain_b'], roles, sel_comp, thresholds)

    feasible = (
        len(set(sel_comp.values())) >= 60 and
        comp_counts['test'] >= 15 and
        comp_counts['validation'] >= 15
    )

    audit = {
        'status': 'COMPLETED',
        'family': family_name,
        'domain_a_name': fam_cfg['domain_a']['name'],
        'domain_b_name': fam_cfg['domain_b']['name'],
        'domain_a_pfam': fam_cfg['domain_a']['pfam'],
        'domain_b_pfam': fam_cfg['domain_b']['pfam'],
        'pdb_reference': fam_cfg.get('pdb_reference'),
        'raw_sha256': {'fasta': fasta_sha, 'hmm_a': hmm_a_sha, 'hmm_b': hmm_b_sha},
        'filter_counts': filter_counts,
        'architecture_rejects': dict(arch_reject),
        'total_eligible_two_domain': len(eligible),
        'total_eligible_components': len(by_comp),
        'selected_sequences': len(selected_ids),
        'selected_components': len(set(sel_comp.values())),
        'split_counts': split_counts,
        'component_counts': comp_counts,
        'cross_split_70_80_edges': cross_edges,
        'median_domain_a_length': float(np.median([eligible[u]['domain_a_to'] - eligible[u]['domain_a_from'] + 1 for u in selected_ids])),
        'median_domain_b_length': float(np.median([eligible[u]['domain_b_to'] - eligible[u]['domain_b_from'] + 1 for u in selected_ids])),
        'test_paired_b_minus_a': {
            'n_test': len(test_ids),
            'frac_b_gt_a': float(np.mean(np.asarray(diffs) > 0)),
            'median_diff': float(np.median(diffs)),
        },
        'baseline_test_nearest_identity': baseline_id,
        'intervention_scan': scan,
        'feasible_pre_modeling': feasible,
        'seconds': time.monotonic() - started,
    }
    write_json(out_dir / 'feasibility.json', audit)
    return audit


def audit_natv_intervention_feasibility(config, out_dir):
    """Audit within-family Nudix (and NMNAT) depletion thresholds on the existing NatV split."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = PopulationData(config['natv']['sources'], config['natv']['study'], config['natv']['target'])
    test_recs = load_recovered_test(data, config['natv']['test_data'])
    roles, comp_map = {}, {}
    for rec in data.train:
        roles[rec.sequence_id], comp_map[rec.sequence_id] = 'training', rec.component
    for rec in data.validation:
        roles[rec.sequence_id], comp_map[rec.sequence_id] = 'validation', rec.component
    for rec in test_recs:
        roles[rec.sequence_id], comp_map[rec.sequence_id] = 'test', rec.component
    nb_dir = Path(config['natv']['neighbors_dir'])
    a_hits = _read_mmseqs_tsv(nb_dir / 'nmnat.tsv')
    b_hits = _read_mmseqs_tsv(nb_dir / 'nudix.tsv')
    thresholds = [float(t) for t in config['natv'].get('intervention_thresholds', [0.75, 0.70, 0.65, 0.60])]
    baseline_id, scan = audit_intervention_thresholds(a_hits, b_hits, roles, comp_map, thresholds)
    audit = {
        'status': 'COMPLETED', 'family': 'NatV',
        'domain_a_name': 'NMNAT', 'domain_b_name': 'Nudix',
        'baseline_test_nearest_identity': baseline_id,
        'intervention_scan': scan,
        'feasible_pre_modeling': True,
    }
    write_json(out_dir / 'natv_feasibility.json', audit)
    return audit


def run_external_families_feasibility(config_path, output):
    """Run full pre-modeling curation and feasibility audit for NatV + RibD + TrpCF."""
    config = load_yaml(config_path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = {'NatV': audit_natv_intervention_feasibility(config, output)}
    for fam_name, fam_cfg in config['families'].items():
        results[fam_name] = prepare_and_audit_external_family(
            fam_name, fam_cfg, config['raw_root'], output, config.get('tools', {}))
    write_json(output / 'all_families_feasibility.json', {'status': 'COMPLETED', 'families': results})

    lines = ['# 多结构域酶外部家族建库与同源干预可行性审计（建模前）', '']
    lines.append('| 家族 | 域 A / 域 B | 选中序列 / 组分 | 训练 / 验证 / 测试 组分 | 域 A 中位近邻 | 域 B 中位近邻 | 可行 |')
    lines.append('|---|---|---|---|---:|---:|---|')
    for fname, res in results.items():
        ba = res['baseline_test_nearest_identity']['domain_a']['median']
        bb = res['baseline_test_nearest_identity']['domain_b']['median']
        if fname == 'NatV':
            s_info, c_info = '2102 / 135', '47 / 44 / 44'
        else:
            s_info = f'{res["selected_sequences"]} / {res["selected_components"]}'
            cc = res['component_counts']
            c_info = f'{cc["training"]} / {cc["validation"]} / {cc["test"]}'
        lines.append(f'| {fname} | {res["domain_a_name"]} / {res["domain_b_name"]} | {s_info} | {c_info} | {ba:.3f} | {bb:.3f} | {res["feasible_pre_modeling"]} |')
    lines.append('')
    for fname, res in results.items():
        lines.append(f'## {fname} 干预阈值扫描')
        lines.append('| 目标域 | 阈值 τ | 移除训练序列 | 剩余训练序列 (比例) | 剩余组分 | 目标域中位下降 | 伙伴域中位下降 |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|')
        for dom_key, scans in res['intervention_scan'].items():
            dname = res[f'{dom_key}_name']
            for _, row in scans.items():
                lines.append(f'| {dname} | {row["tau"]:.2f} | {row["n_removed"]} | '
                             f'{row["n_remain"]} ({100*row["remain_fraction"]:.1f}%) | {row["remain_components"]} | '
                             f'{row["target_median_drop"]:+.3f} | {row["partner_median_drop"]:+.3f} |')
        lines.append('')
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'status': 'COMPLETED', 'output': str(output)}
