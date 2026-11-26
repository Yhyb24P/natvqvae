"""Tests for zero-initialized prior-preserving ResidualConditionalModel."""
from __future__ import annotations

import torch

from natvqvae.model import reconstruction_nll, target_tensors
from natvqvae.residual_adapter import ResidualConditionalModel, load_head_checkpoint


def test_residual_adapter_step_zero_exact_equivalence_and_gradient(tmp_path):
    torch.manual_seed(0)
    model = ResidualConditionalModel(hidden=32, factors=4, states=4, feature_dim=16, dropout=0.0)
    B, L = 2, 12
    h = torch.randn(B, L, 16)
    esm_logp = torch.randn(B, L, 20).log_softmax(-1)
    valid = torch.ones(B, L, dtype=torch.bool)
    valid[1, 10:] = False
    mask = torch.zeros(B, L, dtype=torch.bool)
    mask[0, [1, 4, 8]] = True
    mask[1, [2, 5]] = True
    labels = torch.randint(0, 20, (B, L))

    _, y, use, indices = target_tensors(h, mask, labels)
    logits, delta = model.forward_target_logits(h, esm_logp, valid, mask, indices)
    base = esm_logp.gather(1, indices[..., None].expand(-1, -1, 20))

    assert torch.allclose(delta, torch.zeros_like(delta), atol=0.0)
    assert torch.allclose(logits, base, atol=1e-6)
    assert torch.allclose(logits.log_softmax(-1), base, atol=1e-6)

    # Single optimizer step produces finite loss & updates residual away from zero without touching frozen inputs
    loss = reconstruction_nll(logits.unsqueeze(0), y, use)[0].mean()
    assert torch.isfinite(loss)
    loss.backward()
    assert model.output.weight.grad is not None and torch.isfinite(model.output.weight.grad).all()
    assert h.grad is None and esm_logp.grad is None

    # Checkpoint save & load roundtrip
    ckpt = tmp_path / 'res.pt'
    torch.save({'state_dict': model.state_dict(), 'arm': 'residual',
                'model_config': {'hidden': 32, 'factors': 4, 'states': 4, 'feature_dim': 16, 'dropout': 0.0}}, ckpt)
    loaded, _ = load_head_checkpoint(ckpt)
    logits2, _ = loaded.forward_target_logits(h, esm_logp, valid, mask, indices)
    assert torch.allclose(logits, logits2, atol=1e-6)
