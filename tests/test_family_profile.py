"""Tests for leakage-free visible-context family profiles."""
from __future__ import annotations

import numpy as np

from natvqvae.data import AA
from natvqvae.family_profile import (
    align_masked_queries_to_hmm,
    build_region_hmm_profile,
    compute_visible_identities,
    mask_sequence_for_alignment,
    score_global_profile_sites,
    score_local_profile_sites,
)


def _synthetic_family():
    base = 'MSHAIFIGRFRPFHNGHLSAITQAFDALDLDKMTILIGSSNRHRSVKNPFVFEEVRDMMGVALPDHIRSKVR'
    rng = np.random.default_rng(42)
    records = []
    for i in range(12):
        chars = list(base)
        # Create two distinct clades
        if i < 6:
            chars[5] = 'V'
            chars[10] = 'K'
            chars[20] = 'E'
        else:
            chars[5] = 'L'
            chars[10] = 'R'
            chars[20] = 'D'
        for p in rng.choice(len(chars), 4, replace=False):
            if p not in (5, 10, 20):
                chars[p] = AA[int(rng.integers(0, 20))]
        records.append({'sequence_id': f't{i:02d}', 'sequence': ''.join(chars), 'weight': 1.0})
    return records, base


def test_profile_zero_target_leakage_and_normalization(tmp_path):
    records, base = _synthetic_family()
    meta = build_region_hmm_profile(records, 'demo', tmp_path)
    npz = np.load(tmp_path / 'demo_profile.npz', allow_pickle=False)
    hmm_path = tmp_path / 'demo.hmm'
    n_cols = meta['n_match_cols']

    # Query resembles clade 1 at visible positions; mask positions 5, 10, 20
    q_orig = list(base)
    q_orig[5], q_orig[10], q_orig[20] = 'V', 'K', 'E'
    q_mut = list(q_orig)
    q_mut[5], q_mut[10], q_mut[20] = 'W', 'C', 'P'  # drastically alter masked residues

    masked_pos = [5, 10, 20]
    assert mask_sequence_for_alignment(''.join(q_orig), masked_pos) == mask_sequence_for_alignment(''.join(q_mut), masked_pos)

    qm1, sc1 = align_masked_queries_to_hmm(
        [{'query_id': 'q1', 'sequence': ''.join(q_orig), 'local_positions_0based': masked_pos}],
        hmm_path, n_cols)
    qm2, sc2 = align_masked_queries_to_hmm(
        [{'query_id': 'q1', 'sequence': ''.join(q_mut), 'local_positions_0based': masked_pos}],
        hmm_path, n_cols)

    assert np.array_equal(qm1, qm2)
    assert np.array_equal(sc1[0], sc2[0])

    id1, qual1, mv1, _ = compute_visible_identities(qm1, npz['train_matrix'])
    id2, qual2, mv2, _ = compute_visible_identities(qm2, npz['train_matrix'])
    assert np.array_equal(id1, id2)
    assert np.array_equal(qual1, qual2)
    assert np.array_equal(mv1, mv2)

    g1 = score_global_profile_sites(npz['col_counts'], npz['bg_probs'], sc1, pseudocount=2.0)
    g2 = score_global_profile_sites(npz['col_counts'], npz['bg_probs'], sc2, pseudocount=2.0)
    assert np.array_equal(g1, g2)
    assert np.allclose(np.exp(g1).sum(-1), 1.0, atol=1e-5)

    l1, fb1 = score_local_profile_sites(npz['train_matrix'], npz['train_weights'], npz['col_counts'],
                                        npz['bg_probs'], sc1, id1, qual1, tau=20.0, pseudocount=2.0)
    l2, fb2 = score_local_profile_sites(npz['train_matrix'], npz['train_weights'], npz['col_counts'],
                                        npz['bg_probs'], sc2, id2, qual2, tau=20.0, pseudocount=2.0)
    assert fb1 == fb2 == 0
    assert np.array_equal(l1, l2)
    assert np.allclose(np.exp(l1).sum(-1), 1.0, atol=1e-5)
    # Local retrieval should prefer clade 1 residue V/K/E at masked positions? Note clade 1 differs only at masked sites here,
    # so test clade differentiation when visible clade marker is present
    q_clade1 = list(records[0]['sequence'])
    q_clade2 = list(records[7]['sequence'])
    qm_both, sc_both = align_masked_queries_to_hmm(
        [{'query_id': 'c1', 'sequence': ''.join(q_clade1), 'local_positions_0based': [5]},
         {'query_id': 'c2', 'sequence': ''.join(q_clade2), 'local_positions_0based': [5]}],
        hmm_path, n_cols)
    id_b, qual_b, _, _ = compute_visible_identities(qm_both, npz['train_matrix'])
    lb, _ = score_local_profile_sites(npz['train_matrix'], npz['train_weights'], npz['col_counts'],
                                      npz['bg_probs'], sc_both, id_b, qual_b, tau=30.0, pseudocount=1.0)
    # Clade 1 (has K at 10, E at 20) must assign higher prob to V at pos 5 than Clade 2 (has R at 10, D at 20)
    assert lb[0, AA.index('V')] > lb[1, AA.index('V')]
    assert lb[1, AA.index('L')] > lb[0, AA.index('L')]
