"""Tests for HGVS parsing, non-NA experimental filtering, and position-level bootstrap Spearman."""
from __future__ import annotations

import numpy as np

from natvqvae.dms_benchmark import (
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
