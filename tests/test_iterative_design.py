"""Tests for iterative confidence-ordered unmasking and exact chain-rule joint NLL."""
from __future__ import annotations

import numpy as np

from natvqvae.data import AA
from natvqvae.iterative_design import evaluate_chain_rule_joint_nll, iterative_unmask_generate


def _epistatic_toy_scorer(sequences, positions_list):
    """Toy conditional model where position 2 prefers 'D' if position 1 is 'K', else 'R'."""
    out = []
    for seq, pos in zip(sequences, positions_list):
        arr = np.full((len(pos), 20), -5.0, dtype=np.float64)
        for j, p in enumerate(pos):
            if p == 1:
                arr[j, AA.index('K')] = 2.0  # low entropy -> unmasked first
                arr[j, AA.index('E')] = -1.0
            elif p == 2:
                if 1 not in pos and seq[1] == 'K':
                    arr[j, AA.index('D')] = 4.0  # strong epistasis once pos 1 is revealed as K
                elif 1 not in pos and seq[1] == 'E':
                    arr[j, AA.index('R')] = 4.0
                else:
                    # Unknown pos 1 -> high entropy split between D and R
                    arr[j, AA.index('D')] = 1.0
                    arr[j, AA.index('R')] = 1.0
            else:
                arr[j, AA.index('A')] = 1.0
            arr[j] = arr[j] - np.log(np.exp(arr[j]).sum())
        out.append(arr)
    return out


def test_iterative_unmask_captures_epistasis_and_preserves_exterior():
    wt = 'AKDAAAAAAA'
    res = evaluate_chain_rule_joint_nll(wt, [1, 2], _epistatic_toy_scorer)
    # Chain rule must beat one-shot because unmasking pos 1 ('K') sharply boosts P(pos 2 = 'D')!
    assert res['chain_joint_nll_per_residue'] < res['oneshot_nll_per_residue'] - 0.2
    assert res['epistasis_gain_nll'] < -0.2

    cands1 = iterative_unmask_generate(wt, [1, 2], draws=16, temperature=0.5, seed=7,
                                       score_batch_fn=_epistatic_toy_scorer)
    cands2 = iterative_unmask_generate(wt, [1, 2], draws=16, temperature=0.5, seed=7,
                                       score_batch_fn=_epistatic_toy_scorer)
    assert [c['sequence'] for c in cands1] == [c['sequence'] for c in cands2]
    for c in cands1:
        assert c['sequence'][0] == wt[0] and c['sequence'][3:] == wt[3:]
        # Coupled K-D pair should dominate draws
    kd_frac = sum(c['sequence'][1:3] == 'KD' for c in cands1) / len(cands1)
    assert kd_frac >= 0.8
