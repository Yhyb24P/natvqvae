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


def test_summarize_retrieval_grids_panel_alignment_and_zero_weight_guard():
    import numpy as np
    import pytest
    from natvqvae.backbone_and_structure_checks import _summarize_retrieval_grids

    regions = ['domain_a', 'domain_b', 'global', 'random', 'all_panels']
    base_full = np.array([
        [1.0, 2.0, 1.8, 1.9, 1.675],
        [1.2, 2.2, 2.0, 2.1, 1.875],
        [0.8, 1.8, 1.6, 1.7, 1.475],
    ], dtype=np.float64)
    # Domain-only model evaluated on domain_a & domain_b only (with bogus all_panels equal to 0.5*(a+b))
    dom_zero = np.array([
        [1.0, 2.0, np.nan, np.nan, 1.5],
        [1.2, 2.2, np.nan, np.nan, 1.7],
        [0.8, 1.8, np.nan, np.nan, 1.3],
    ], dtype=np.float64)
    out_regs, grids, _, means, _, contrasts = _summarize_retrieval_grids(
        {'esmc6b': base_full, 'esmc6b_plus_profile_local_refit': base_full.copy()},
        {'esmc6b_plus_msa_pairformer_refit': dom_zero},
        {'esmc6b': base_full, 'esmc6b_plus_profile_local_refit': base_full.copy()},
        {'esmc6b_plus_msa_pairformer_refit': dom_zero},
        regions,
        {'esmc6b_plus_profile_local_refit': 0.0, 'esmc6b_plus_msa_pairformer_refit': 0.0},
        boot_repeats=100, boot_seed=42,
    )
    assert 'domain_panels' in out_regs
    assert 'all_panels' not in means['esmc6b_plus_msa_pairformer_refit']
    assert 'all_panels' not in contrasts['esmc6b_plus_msa_pairformer_refit_minus_esmc6b']
    assert abs(means['esmc6b']['domain_panels'] - 1.5) < 1e-12
    assert abs(contrasts['esmc6b_plus_msa_pairformer_refit_minus_esmc6b']['domain_panels']['mean']) < 1e-12

    # Inject a discrepancy at alpha=0 -> guard must raise ValueError
    bad_dom = dom_zero.copy()
    bad_dom[0, 0] += 0.05
    with pytest.raises(ValueError, match='Zero-weight mismatch'):
        _summarize_retrieval_grids(
            {'esmc6b': base_full}, {'esmc6b_plus_msa_pairformer_refit': bad_dom},
            {'esmc6b': base_full}, {'esmc6b_plus_msa_pairformer_refit': bad_dom},
            regions, {'esmc6b_plus_msa_pairformer_refit': 0.0}, boot_repeats=50, boot_seed=1,
        )


def test_msa_pairformer_fast_logits_exact_parity():
    import torch
    from natvqvae.backbone_and_structure_checks import _msa_pairformer_fast_logits

    torch.manual_seed(0)

    class _MockCore(torch.nn.Module):
        def __init__(self, d_m=8, d_p=4):
            super().__init__()
            self.p1 = torch.nn.Linear(d_m, d_m)
            self.t1 = torch.nn.Linear(d_m, d_m)
            self.o1 = torch.nn.Linear(d_m, d_p)
            self.b1 = torch.nn.Linear(d_p, d_p)
            self.fp = torch.nn.Linear(d_m, d_m)
            self.ft = torch.nn.Linear(d_m, d_m)
            self.layers = [(self._pwa, self.t1, self._opm, self._pblk)]

        def _pwa(self, msa, pairwise_repr, mask=None):
            return self.p1(msa) + pairwise_repr.mean(dim=(2, 3)).unsqueeze(1).unsqueeze(-1)

        def _opm(self, msa, **kwargs):
            h = self.o1(msa.mean(dim=1))
            return h.unsqueeze(2) + h.unsqueeze(1), None

        def _pblk(self, pairwise_repr, mask=None):
            return self.b1(pairwise_repr)

        def final_msa_pwa(self, msa, pairwise_repr, mask=None):
            return self.fp(msa)

        def final_msa_transition(self, msa):
            return self.ft(msa)

    class _MockModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj_m = torch.nn.Linear(6, 8)
            self.proj_p = torch.nn.Linear(6, 4)
            self.core_stack = _MockCore()
            self.lm_head = torch.nn.Linear(8, 20)

        def init_representations(self, msa_oh, mask):
            m = self.proj_m(msa_oh)
            p = self.proj_p(msa_oh[:, 0, :, :])
            return m, p.unsqueeze(2) + p.unsqueeze(1)

        def forward(self, msa_oh):
            m, p = self.init_representations(msa_oh, None)
            for pwa, trans, opm, pblk in self.core_stack.layers:
                m = m + pwa(msa=m, pairwise_repr=p, mask=None)
                m = m + trans(m)
                u, _ = opm(m, mask=None)
                p = p + u
                p = pblk(pairwise_repr=p, mask=None)
            m = m + self.core_stack.final_msa_pwa(msa=m, pairwise_repr=p, mask=None)
            m = m + self.core_stack.final_msa_transition(m)
            return self.lm_head(m[:, :1, :, :])

    model = _MockModel().eval()
    x = torch.randn(2, 5, 7, 6)
    with torch.no_grad():
        ref = model(x)
        fast = _msa_pairformer_fast_logits(model, x)
    assert float((ref - fast).abs().max()) == 0.0
