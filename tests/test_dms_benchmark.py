"""Tests for HGVS parsing, non-NA experimental filtering, and position-level bootstrap Spearman."""
from __future__ import annotations

import numpy as np

from natvqvae.dms_benchmark import (
    _paired_within_position_diff,
    _within_and_between_position_metrics,
    load_experimental_dms_variants,
    parse_hgvs_single_missense,
    position_bootstrap_spearman,
)


def test_hgvs_parsing_and_strict_exp_score_filtering(tmp_path):
    assert parse_hgvs_single_missense('p.Met1Ser') == ('M', 1, 'S')
    assert parse_hgvs_single_missense('p.Ala10Ala') is None  # synonymous excluded
    assert parse_hgvs_single_missense('p.Arg5Ter') is None   # nonsense excluded
    assert parse_hgvs_single_missense('p.[Met1Ser;Ala2Val]') is None  # multi-mutant excluded

    csv_file = tmp_path / 'mthfr_toy.csv'
    csv_file.write_text(
        'accession,hgvs_pro,score,exp.score\n'
        '1,p.Met1Ser,0.2,NA\n'          # imputed only -> MUST be excluded!
        '2,p.Ala2Val,0.5,0.48\n'        # measured -> kept
        '3,p.Ala2Gly,0.8,0.82\n'        # measured -> kept
        '4,p.Gly3Asp,0.1,0.12\n'        # measured -> kept
        '5,p.Gly3Glu,0.9,0.91\n'        # measured -> kept
        '6,p.Lys4Arg,0.3,0.31\n'        # measured -> kept
        '7,p.Arg5Val,0.5,0.50\n'        # WT mismatch at pos 5 -> excluded
    )
    wt = 'MAGKA'
    variants, stats = load_experimental_dms_variants(csv_file, wt, 'exp.score')
    assert stats['skipped_na_or_imputed'] == 1
    assert stats['mismatched_wt'] == 1
    assert len(variants) == 5
    preds = np.asarray([0.4, 0.85, 0.1, 0.95, 0.3])
    res = position_bootstrap_spearman(variants, preds, n_repeats=200, seed=1)
    assert res['spearman'] > 0.95
    assert res['n_positions'] == 3


def test_within_and_between_position_decomposition():
    # Two positions with 6 variants each; model A ranks both between and within positions accurately,
    # model B matches between-position sensitivity but collapses within-position order.
    variants = []
    preds_a, preds_b = [], []
    muts = 'ACDEFG'
    for pos_idx, base_y in enumerate((0.2, 0.8)):
        for k, m_aa in enumerate(muts):
            y = base_y + 0.05 * k
            variants.append({'position_0based': pos_idx, 'position_1based': pos_idx + 1,
                             'wt': 'W', 'mut': m_aa, 'exp_score': y})
            preds_a.append(base_y + 0.05 * k)
            preds_b.append(base_y - 0.01 * k)  # opposite within-position order!
    wt_a = np.asarray([1.5, 0.5])
    wt_b = np.asarray([0.4, 0.2])  # lower WT NLL even though within-pos fails!
    ma = _within_and_between_position_metrics(variants, np.asarray(preds_a), wt_a, min_within_n=5, n_repeats=100, seed=1)
    mb = _within_and_between_position_metrics(variants, np.asarray(preds_b), wt_b, min_within_n=5, n_repeats=100, seed=1)
    assert ma['within_position_spearman_mean'] > 0.99
    assert mb['within_position_spearman_mean'] < -0.99
    assert mb['wt_recovery_nll'] < ma['wt_recovery_nll']
    diff = _paired_within_position_diff(variants, np.asarray(preds_b), np.asarray(preds_a), wt_b, wt_a,
                                        min_within_n=5, n_repeats=100, seed=1)
    assert diff['wt_nll_diff'] < 0.0
    assert diff['within_pos_diff'] < -1.5
