"""Tests for fixed-test controlled training-homology intervention splits."""
from __future__ import annotations

from natvqvae.domain_intervention import (
    TwoDomainRecord,
    _two_way_bootstrap,
    build_matched_intervention_splits,
    build_partner_balanced_splits,
)


def test_matched_intervention_split_size_and_depletion_invariants():
    train = [
        TwoDomainRecord(f'tr{i:02d}', 'A' * 200, f'c{i // 2}', 200, 1, 100, 101, 200)
        for i in range(60)
    ]
    test = [
        TwoDomainRecord(f'te{i:02d}', 'A' * 200, f'tc{i}', 200, 1, 100, 101, 200)
        for i in range(6)
    ]
    # First 8 training sequences are near-neighbors (>=0.70) of test on domain_b
    hits_b = []
    hits_a = []
    for te in test:
        for idx, tr in enumerate(train):
            fid_b = 0.78 if idx < 8 else 0.45
            fid_a = 0.50 if idx < 8 else 0.48
            hits_b.append({'query': te.sequence_id, 'target': tr.sequence_id,
                           'fident': str(fid_b), 'qcov': '0.95', 'tcov': '0.95'})
            hits_a.append({'query': te.sequence_id, 'target': tr.sequence_id,
                           'fident': str(fid_a), 'qcov': '0.95', 'tcov': '0.95'})

    plan = build_matched_intervention_splits(
        train, test, hits_a, hits_b, target_domain='domain_b', tau=0.65, seed=123, n_candidates=50)
    assert plan['n_removed'] == 8
    assert plan['n_remain'] == 52
    assert len(plan['arms']['Full']) == 60
    assert len(plan['arms']['Depleted']) == 52
    assert len(plan['arms']['MatchedRandom']) == 52
    # Depleted must exclude all 8 high-identity sequences
    dep_set = set(plan['arms']['Depleted'])
    for i in range(8):
        assert f'tr{i:02d}' not in dep_set
    # Depleted target median dropped from 0.78 to 0.45, while MatchedRandom retains high target median
    assert plan['arm_diagnostics']['Full']['target_median'] > 0.75
    assert plan['arm_diagnostics']['Depleted']['target_median'] < 0.50
    assert plan['arm_diagnostics']['MatchedRandom']['target_median'] > 0.75


def test_partner_balanced_splits_match_size_and_partner():
    train = [
        TwoDomainRecord(f'tr{i:02d}', 'A' * 200, f'c{i // 2}', 200, 1, 100, 101, 200)
        for i in range(60)
    ]
    test = [
        TwoDomainRecord(f'te{i:02d}', 'A' * 200, f'tc{i}', 200, 1, 100, 101, 200)
        for i in range(6)
    ]
    hits_a, hits_b = [], []
    for te in test:
        for idx, tr in enumerate(train):
            # 0..4: high target, high partner; 5..9: high target, low partner; 10..14: low target, high partner
            fid_b = 0.80 if idx < 10 else 0.45
            fid_a = 0.75 if (idx < 5 or 10 <= idx < 15) else 0.45
            hits_b.append({'query': te.sequence_id, 'target': tr.sequence_id,
                           'fident': str(fid_b), 'qcov': '0.95', 'tcov': '0.95'})
            hits_a.append({'query': te.sequence_id, 'target': tr.sequence_id,
                           'fident': str(fid_a), 'qcov': '0.95', 'tcov': '0.95'})
    plan = build_partner_balanced_splits(
        train, test, hits_a, hits_b, target_domain='domain_b', tau=0.65, n_replicates=3, seed=7, n_swaps=300)
    assert plan['n_remain'] == 50
    for r in range(3):
        key = f'PartnerMatched_r{r}'
        assert len(plan['arms'][key]) == 50
        d = plan['arm_diagnostics'][key]
        assert abs(d['delta_partner_mean_dep_minus_pm']) < 0.05
        assert d['delta_target_mean_dep_minus_pm'] < -0.25
    tw = _two_way_bootstrap([[0.1, 0.2, 0.3], [0.15, 0.25, 0.35]], n_repeats=200, seed=1)
    assert tw['ci95_two_way'][0] > 0.0 and tw['n_replicates'] == 2 and tw['n_components'] == 3
