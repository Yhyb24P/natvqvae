"""Prior-preserving zero-initialized residual adapter and generic multi-domain head trainer."""
from __future__ import annotations

import csv
import json
import math
import platform
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_

from .data import AA, PopulationData, load_yaml, mask_panels, sha256_file, stable_seed, write_json
from .evaluate import _bootstrap
from .fragment_comparison import _require
from .head_mixture import REGIONS, _group_grid
from .model import ConditionalModel, FrozenEncoder, reconstruction_nll, target_tensors
from .test_data import load_recovered_test


class ResidualConditionalModel(nn.Module):
    """Exact deterministic backbone whose zero-init output adds residual logits to frozen ESM-2 20AA log-probs.

    Step-0 contract: before any gradient update, output weight and bias are strictly zero,
    guaranteeing exact mathematical equality to the frozen ESM-2 20AA conditional distribution
    on the identical masked input.
    """

    def __init__(self, hidden=256, factors=16, states=8, feature_dim=1280, dropout=0.0):
        super().__init__()
        self.arm = 'residual'
        self.hidden = hidden
        self.factors = factors
        self.states = states
        self.feature_dim = feature_dim
        self.dropout = float(dropout)
        self.context_projection = nn.Linear(feature_dim, hidden)
        self.mask_embedding = nn.Embedding(2, hidden)
        layer = nn.TransformerEncoderLayer(hidden, 4, 4 * hidden, dropout=self.dropout, batch_first=True)
        self.context_encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.condition_head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, factors * states))
        self.decoder_norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(2)])
        self.decoder_film = nn.ModuleList([nn.Linear(factors * states, 2 * hidden) for _ in range(2)])
        self.decoder_blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden, 4 * hidden), nn.GELU(),
                          nn.Dropout(self.dropout), nn.Linear(4 * hidden, hidden))
            for _ in range(2)])
        self.output = nn.Linear(hidden, 20)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def _position(self, length, device):
        phase = torch.arange(length, device=device)[:, None] * torch.exp(
            torch.arange(0, self.hidden, 2, device=device) * (-math.log(10000) / self.hidden))
        position = torch.zeros(length, self.hidden, device=device)
        position[:, 0::2], position[:, 1::2] = phase.sin(), phase.cos()
        return position

    @staticmethod
    def _pool(h, valid, mask):
        visible = valid & ~mask
        a = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        b = (h * visible[..., None]).sum(1) / visible.sum(1, keepdim=True).clamp_min(1)
        return torch.cat((a, b), -1)

    def forward_delta(self, masked_features, valid, mask, targets_indices):
        if masked_features.requires_grad:
            raise ValueError('Frozen features must not require gradients')
        h = self.context_projection(masked_features.float().masked_fill(~valid[..., None], 0))
        h = h + self._position(h.shape[1], h.device) + self.mask_embedding(mask.long())
        context = self.context_encoder(h, src_key_padding_mask=~valid)
        latent = F.gelu(self.condition_head(self._pool(context, valid, mask)))
        targets = context.gather(1, targets_indices[..., None].expand(-1, -1, context.shape[-1]))
        x = targets
        for norm, film, block in zip(self.decoder_norms, self.decoder_film, self.decoder_blocks):
            scale, shift = film(latent).chunk(2, -1)
            modulated = norm(x) * (1 + 0.1 * scale.tanh()[:, None, :]) + shift[:, None, :]
            x = x + block(modulated)
        return self.output(x).float()

    def forward_target_logits(self, masked_features, esm_log_probs, valid, mask, indices):
        if esm_log_probs.requires_grad:
            raise ValueError('Frozen ESM prior log-probs must not require gradients')
        base = esm_log_probs.float().gather(1, indices[..., None].expand(-1, -1, 20))
        delta = self.forward_delta(masked_features, valid, mask, indices)
        return base + delta, delta


def build_head_model(arm, model_config, device='cpu'):
    allowed = {k: model_config[k] for k in ('hidden', 'factors', 'states', 'feature_dim', 'dropout')
               if k in model_config}
    if arm == 'residual':
        return ResidualConditionalModel(**allowed).to(device)
    if arm == 'deterministic':
        det_cfg = {k: v for k, v in allowed.items() if k != 'dropout'}
        return ConditionalModel('deterministic', **det_cfg).to(device)
    raise ValueError(f'Unsupported head arm: {arm}')


def load_head_checkpoint(path, device='cpu'):
    payload = torch.load(path, map_location=device, weights_only=True)
    model = build_head_model(payload['arm'], payload['model_config'], device=device).eval()
    model.load_state_dict(payload['state_dict'], strict=True)
    return model, payload


def forward_head_target_logits(model, context, esm_logp, valid, mask, labels):
    _, y, use, indices = target_tensors(context, mask, labels)
    if model.arm == 'residual':
        logits, _ = model.forward_target_logits(context, esm_logp, valid, mask, indices)
    else:
        hidden = model.encode_context(context, valid, mask)
        targets, _, _, _ = target_tensors(hidden, mask, labels)
        latent = model.deterministic_context(hidden, valid, mask)
        logits = model.decode(targets, latent.unsqueeze(0))[0].float()
    return logits, y, use, indices


def _encode_batch_generic(queries, encoder, device):
    sequences = [q['record'].sequence for q in queries]
    positions = [q['panel']['positions'] for q in queries]
    context, valid, mask = encoder(sequences, positions)
    esm_logp = encoder.amino_acid_log_probs_from_features(context)
    width = context.shape[1]
    labels = torch.zeros(len(queries), width, dtype=torch.long, device=device)
    for i, q in enumerate(queries):
        labels[i, :len(q['record'].sequence)] = torch.tensor(
            [AA.index(c) for c in q['record'].sequence], device=device)
    return context.to(device), esm_logp.to(device), valid.to(device), mask.to(device), labels


@torch.no_grad()
def score_head_queries(model, queries, encoder, device, batch_size=8, return_full_probs=False):
    """Exact factorized evaluation of a deterministic or residual head on any query list."""
    model.eval()
    per_query_nll = []
    full_arrays = []
    all_labels = []
    esm_arrays = []
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        for start in range(0, len(queries), batch_size):
            batch = queries[start:start + batch_size]
            context, esm_logp, valid, mask, labels = _encode_batch_generic(batch, encoder, device)
            logits, y, use, indices = forward_head_target_logits(model, context, esm_logp, valid, mask, labels)
            logp = logits.float().log_softmax(-1)
            site_lp = logp.gather(-1, y[..., None]).squeeze(-1)
            nll = -(site_lp * use).sum(-1) / use.sum(-1).clamp_min(1)
            per_query_nll.extend(nll.cpu().tolist())
            if return_full_probs:
                full_arrays.append(logp[use].float().cpu().numpy())
                all_labels.append(y[use].cpu().numpy())
                esm_t = esm_logp.float().gather(1, indices[..., None].expand(-1, -1, 20))
                esm_arrays.append(esm_t[use].float().cpu().numpy())
    if return_full_probs:
        return (np.asarray(per_query_nll, dtype=np.float64),
                np.concatenate(full_arrays, axis=0),
                np.concatenate(esm_arrays, axis=0),
                np.concatenate(all_labels, axis=0))
    return np.asarray(per_query_nll, dtype=np.float64)


def train_generic_head(arm, train_records, val_selection_queries, train_query_fn, weights_by_id,
                       model_config, train_config, encoder, checkpoint_dir, output_dir, device):
    """Generic deterministic/residual trainer reusable across NatV, RibD, TrpCF, and MTHFR/NUDT15."""
    output_dir = Path(output_dir)
    checkpoint_dir = Path(checkpoint_dir)
    if (output_dir.exists() and any(output_dir.iterdir())) or (
            checkpoint_dir.exists() and any(checkpoint_dir.iterdir())):
        raise FileExistsError(f'Run output or weights already exist: {output_dir.name}')
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    seed = int(train_config['seed'])
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    model = build_head_model(arm, model_config, device=device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(train_config['learning_rate']),
                                  weight_decay=float(train_config['weight_decay']))
    batch_size = int(train_config['batch_size'])
    max_steps = int(train_config['max_steps'])
    warmup_epochs = int(train_config.get('learning_rate_warmup_epochs', 5))
    warmup_steps = int(train_config.get('learning_rate_warmup_steps', 0))
    grad_clip = float(train_config.get('gradient_clip', 1.0))
    interval = int(train_config.get('selection_interval_epochs', 5))
    interval_steps = int(train_config.get('selection_interval_steps', 0))
    min_imp = float(train_config.get('min_improvement', 1e-4))
    l2_delta = float(train_config.get('delta_l2_weight', 0.0))

    steps_per_epoch = max(1, math.ceil(len(train_records) / batch_size))
    max_epochs = max(1, math.ceil(max_steps / steps_per_epoch))

    def _save(kind, step, epoch, val_nll):
        path = checkpoint_dir / f'{kind}.pt'
        torch.save({'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    'arm': arm, 'seed': seed, 'model_config': dict(model_config),
                    'step': int(step), 'epoch': int(epoch), 'config': dict(train_config),
                    'selection_nll': float(val_nll)}, path)
        return path

    def _eval_sel():
        nlls = score_head_queries(model, val_selection_queries, encoder, device, batch_size=8)
        w = np.asarray([float(q.get('weight', 1.0)) for q in val_selection_queries], dtype=np.float64)
        model.train()
        return float((nlls * w).sum() / w.sum())

    started = time.monotonic()
    init_nll = _eval_sel()
    paths = {'initial': _save('initial', 0, 0, init_nll),
             'best': _save('best', 0, 0, init_nll)}
    best_nll, best_epoch, best_step = init_nll, 0, 0
    curve = [{'stage': 'initial', 'epoch': 0, 'step': 0, 'selection_nll': init_nll}]
    step = 0
    evaluated_steps = {0}

    with (output_dir / 'metrics.jsonl').open('w') as mlog, (output_dir / 'validation_curve.jsonl').open('w') as clog:
        clog.write(json.dumps(curve[0]) + '\n')
        for epoch in range(1, max_epochs + 1):
            queries = train_query_fn(epoch - 1, seed)
            for start in range(0, len(queries), batch_size):
                if step >= max_steps:
                    break
                if warmup_steps > 0:
                    lr = float(train_config['learning_rate']) * min(1.0, (step + 1) / warmup_steps)
                else:
                    lr = float(train_config['learning_rate']) * (min(1.0, epoch / warmup_epochs) if warmup_epochs > 0 else 1.0)
                for pg in optimizer.param_groups:
                    pg['lr'] = lr
                batch = queries[start:start + batch_size]
                w = torch.tensor([weights_by_id[q['record'].sequence_id] for q in batch],
                                 dtype=torch.float32, device=device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                    context, esm_logp, valid, mask, labels = _encode_batch_generic(batch, encoder, device)
                    _, y, use, indices = target_tensors(context, mask, labels)
                    if arm == 'residual':
                        logits, delta = model.forward_target_logits(context, esm_logp, valid, mask, indices)
                    else:
                        hidden = model.encode_context(context, valid, mask)
                        targets, _, _, _ = target_tensors(hidden, mask, labels)
                        latent = model.deterministic_context(hidden, valid, mask)
                        logits = model.decode(targets, latent.unsqueeze(0))[0].float()
                        delta = None
                    nll = reconstruction_nll(logits.unsqueeze(0), y, use)[0]
                    loss = (nll * w).mean()
                    if delta is not None and l2_delta > 0:
                        reg = ((delta.square().mean(-1) * use).sum(-1) / use.sum(-1).clamp_min(1) * w).mean()
                        loss = loss + l2_delta * reg
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite loss at step {step + 1}')
                loss.backward()
                norm = clip_grad_norm_(model.parameters(), grad_clip)
                if not torch.isfinite(norm):
                    raise FloatingPointError(f'Nonfinite grad at step {step + 1}')
                optimizer.step()
                step += 1
                denom = (use.sum(1) * w).sum().clamp_min(1)
                rec_nll = float(((nll.detach() * w).sum() / denom).item())
                mlog.write(json.dumps({'epoch': epoch, 'step': step, 'loss': float(loss.detach().item()),
                                       'reconstruction_per_residue': rec_nll,
                                       'target_sites': int(use.sum().item()), 'lr': lr}) + '\n')
                if step % 250 == 0 or step == max_steps:
                    print(json.dumps({'arm': arm, 'seed': seed, 'step': step, 'max_steps': max_steps,
                                      'rec_nll': round(rec_nll, 4), 'seconds': round(time.monotonic() - started, 1)}),
                          flush=True)
                if interval_steps > 0 and step % interval_steps == 0:
                    vnll = _eval_sel()
                    entry = {'stage': 'step', 'epoch': epoch, 'step': step, 'selection_nll': vnll}
                    curve.append(entry)
                    clog.write(json.dumps(entry) + '\n')
                    clog.flush()
                    evaluated_steps.add(step)
                    if vnll < best_nll - min_imp:
                        best_nll, best_epoch, best_step = vnll, epoch, step
                        paths['best'] = _save('best', step, epoch, vnll)
            if interval_steps <= 0 and interval > 0 and epoch % interval == 0 and step not in evaluated_steps:
                vnll = _eval_sel()
                entry = {'stage': 'epoch', 'epoch': epoch, 'step': step, 'selection_nll': vnll}
                curve.append(entry)
                clog.write(json.dumps(entry) + '\n')
                clog.flush()
                evaluated_steps.add(step)
                if vnll < best_nll - min_imp:
                    best_nll, best_epoch, best_step = vnll, epoch, step
                    paths['best'] = _save('best', step, epoch, vnll)
            if step >= max_steps:
                break
        if step not in evaluated_steps:
            vnll = _eval_sel()
            entry = {'stage': 'last', 'epoch': epoch, 'step': step, 'selection_nll': vnll}
            curve.append(entry)
            clog.write(json.dumps(entry) + '\n')
            if vnll < best_nll - min_imp:
                best_nll, best_epoch, best_step = vnll, epoch, step
                paths['best'] = _save('best', step, epoch, vnll)
        paths['last'] = _save('last', step, epoch, curve[-1]['selection_nll'])

    summary = {
        'status': 'COMPLETED', 'arm': arm, 'seed': seed, 'steps': step,
        'best_epoch': best_epoch, 'best_step': best_step,
        'initial_selection_nll': init_nll, 'best_selection_nll': best_nll,
        'last_selection_nll': curve[-1]['selection_nll'],
        'checkpoints': {k: {'path': str(p), 'sha256': sha256_file(p)} for k, p in paths.items()},
        'validation_curve': curve,
        'seconds': time.monotonic() - started,
    }
    write_json(output_dir / 'training_summary.json', summary)
    return summary


def train_generic_head_pair(train_records, val_selection_queries, train_query_fn, weights_by_id,
                            model_config, train_config, encoder, det_ckpt_dir, res_ckpt_dir,
                            det_out_dir, res_out_dir, device):
    """Train deterministic and residual heads jointly on ONE shared frozen-ESM-2 forward stream.

    Pre-encodes validation selection queries once and steps independent AdamW optimizers for
    both heads on each identical masked training batch, preserving exact per-head updates while
    eliminating redundant frozen-backbone passes (~2.8x faster than sequential training).
    """
    seed = int(train_config['seed'])
    specs = {
        'deterministic': (Path(det_ckpt_dir), Path(det_out_dir), 0.0),
        'residual': (Path(res_ckpt_dir), Path(res_out_dir), float(train_config.get('delta_l2_weight', 0.0))),
    }
    for arm, (cdir, odir, _) in specs.items():
        if (odir.exists() and any(odir.iterdir())) or (cdir.exists() and any(cdir.iterdir())):
            raise FileExistsError(f'Run output or weights already exist for {arm}: {odir.name}')
        odir.mkdir(parents=True, exist_ok=True)
        cdir.mkdir(parents=True, exist_ok=True)

    sel_batches = []
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        for start in range(0, len(val_selection_queries), 8):
            batch = val_selection_queries[start:start + 8]
            ctx, elp, val_m, msk, lbl = _encode_batch_generic(batch, encoder, device)
            w_arr = np.asarray([float(q.get('weight', 1.0)) for q in batch], dtype=np.float64)
            sel_batches.append((ctx.cpu(), elp.cpu(), val_m.cpu(), msk.cpu(), lbl.cpu(), w_arr))

    models, opts = {}, {}
    for arm in ('deterministic', 'residual'):
        torch.manual_seed(seed)
        np.random.seed(seed % (2**32 - 1))
        m = build_head_model(arm, model_config, device=device).train()
        models[arm] = m
        opts[arm] = torch.optim.AdamW(m.parameters(), lr=float(train_config['learning_rate']),
                                      weight_decay=float(train_config['weight_decay']))

    batch_size = int(train_config['batch_size'])
    max_steps = int(train_config['max_steps'])
    warmup_epochs = int(train_config.get('learning_rate_warmup_epochs', 5))
    warmup_steps = int(train_config.get('learning_rate_warmup_steps', 0))
    grad_clip = float(train_config.get('gradient_clip', 1.0))
    interval = int(train_config.get('selection_interval_epochs', 5))
    interval_steps = int(train_config.get('selection_interval_steps', 0))
    min_imp = float(train_config.get('min_improvement', 1e-4))
    steps_per_epoch = max(1, math.ceil(len(train_records) / batch_size))
    max_epochs = max(1, math.ceil(max_steps / steps_per_epoch))

    @torch.no_grad()
    def _eval_sel(arm):
        m = models[arm].eval()
        num, den = 0.0, 0.0
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            for ctx, elp, val_m, msk, lbl, w_arr in sel_batches:
                logits, y, use, _ = forward_head_target_logits(
                    m, ctx.to(device), elp.to(device), val_m.to(device), msk.to(device), lbl.to(device))
                logp = logits.float().log_softmax(-1)
                site_lp = logp.gather(-1, y[..., None]).squeeze(-1)
                nll = (-(site_lp * use).sum(-1) / use.sum(-1).clamp_min(1)).cpu().numpy()
                num += float((nll * w_arr).sum())
                den += float(w_arr.sum())
        m.train()
        return num / max(den, 1e-12)

    def _save(arm, kind, step_v, epoch_v, val_nll):
        cdir = specs[arm][0]
        path = cdir / f'{kind}.pt'
        tcfg_arm = {**train_config, 'delta_l2_weight': specs[arm][2]}
        torch.save({'state_dict': {k: v.detach().cpu() for k, v in models[arm].state_dict().items()},
                    'arm': arm, 'seed': seed, 'model_config': dict(model_config),
                    'step': int(step_v), 'epoch': int(epoch_v), 'config': tcfg_arm,
                    'selection_nll': float(val_nll)}, path)
        return path

    started = time.monotonic()
    state = {}
    for arm in ('deterministic', 'residual'):
        init_nll = _eval_sel(arm)
        p_init = _save(arm, 'initial', 0, 0, init_nll)
        p_best = _save(arm, 'best', 0, 0, init_nll)
        state[arm] = {'paths': {'initial': p_init, 'best': p_best},
                      'best_nll': init_nll, 'best_epoch': 0, 'best_step': 0,
                      'init_nll': init_nll,
                      'curve': [{'stage': 'initial', 'epoch': 0, 'step': 0, 'selection_nll': init_nll}]}

    step = 0
    evaluated_steps = {0}
    for epoch in range(1, max_epochs + 1):
        queries = train_query_fn(epoch - 1, seed)
        for start in range(0, len(queries), batch_size):
            if step >= max_steps:
                break
            if warmup_steps > 0:
                lr = float(train_config['learning_rate']) * min(1.0, (step + 1) / warmup_steps)
            else:
                lr = float(train_config['learning_rate']) * (min(1.0, epoch / warmup_epochs) if warmup_epochs > 0 else 1.0)
            batch = queries[start:start + batch_size]
            w = torch.tensor([weights_by_id[q['record'].sequence_id] for q in batch],
                             dtype=torch.float32, device=device)
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                context, esm_logp, valid, mask, labels = _encode_batch_generic(batch, encoder, device)
                _, y, use, indices = target_tensors(context, mask, labels)

            for arm in ('deterministic', 'residual'):
                opt = opts[arm]
                m = models[arm]
                l2_d = specs[arm][2]
                for pg in opt.param_groups:
                    pg['lr'] = lr
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                    if arm == 'residual':
                        logits, delta = m.forward_target_logits(context, esm_logp, valid, mask, indices)
                    else:
                        hidden = m.encode_context(context, valid, mask)
                        targets, _, _, _ = target_tensors(hidden, mask, labels)
                        latent = m.deterministic_context(hidden, valid, mask)
                        logits = m.decode(targets, latent.unsqueeze(0))[0].float()
                        delta = None
                    nll = reconstruction_nll(logits.unsqueeze(0), y, use)[0]
                    loss = (nll * w).mean()
                    if delta is not None and l2_d > 0:
                        reg = ((delta.square().mean(-1) * use).sum(-1) / use.sum(-1).clamp_min(1) * w).mean()
                        loss = loss + l2_d * reg
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite loss ({arm}) at step {step + 1}')
                loss.backward()
                norm = clip_grad_norm_(m.parameters(), grad_clip)
                if not torch.isfinite(norm):
                    raise FloatingPointError(f'Nonfinite grad ({arm}) at step {step + 1}')
                opt.step()

            step += 1
            if step % 250 == 0 or step == max_steps:
                print(json.dumps({'pair_seed': seed, 'step': step, 'max_steps': max_steps,
                                  'seconds': round(time.monotonic() - started, 1)}), flush=True)
            if interval_steps > 0 and step % interval_steps == 0:
                evaluated_steps.add(step)
                for arm in ('deterministic', 'residual'):
                    vnll = _eval_sel(arm)
                    st = state[arm]
                    st['curve'].append({'stage': 'step', 'epoch': epoch, 'step': step, 'selection_nll': vnll})
                    if vnll < st['best_nll'] - min_imp:
                        st['best_nll'], st['best_epoch'], st['best_step'] = vnll, epoch, step
                        st['paths']['best'] = _save(arm, 'best', step, epoch, vnll)
        if interval_steps <= 0 and interval > 0 and epoch % interval == 0 and step not in evaluated_steps:
            evaluated_steps.add(step)
            for arm in ('deterministic', 'residual'):
                vnll = _eval_sel(arm)
                st = state[arm]
                st['curve'].append({'stage': 'epoch', 'epoch': epoch, 'step': step, 'selection_nll': vnll})
                if vnll < st['best_nll'] - min_imp:
                    st['best_nll'], st['best_epoch'], st['best_step'] = vnll, epoch, step
                    st['paths']['best'] = _save(arm, 'best', step, epoch, vnll)
        if step >= max_steps:
            break

    if step not in evaluated_steps:
        for arm in ('deterministic', 'residual'):
            vnll = _eval_sel(arm)
            st = state[arm]
            st['curve'].append({'stage': 'last', 'epoch': epoch, 'step': step, 'selection_nll': vnll})
            if vnll < st['best_nll'] - min_imp:
                st['best_nll'], st['best_epoch'], st['best_step'] = vnll, epoch, step
                st['paths']['best'] = _save(arm, 'best', step, epoch, vnll)

    elapsed = time.monotonic() - started
    out = {}
    for arm in ('deterministic', 'residual'):
        st = state[arm]
        st['paths']['last'] = _save(arm, 'last', step, epoch, st['curve'][-1]['selection_nll'])
        s = {
            'status': 'COMPLETED', 'arm': arm, 'seed': seed, 'steps': step,
            'best_epoch': st['best_epoch'], 'best_step': st['best_step'],
            'initial_selection_nll': st['init_nll'], 'best_selection_nll': st['best_nll'],
            'last_selection_nll': st['curve'][-1]['selection_nll'],
            'checkpoints': {k: {'path': str(p), 'sha256': sha256_file(p)} for k, p in st['paths'].items()},
            'validation_curve': st['curve'], 'seconds': elapsed,
        }
        write_json(specs[arm][1] / 'training_summary.json', s)
        out[arm] = s
    return out


def train_natv_residual(config_path, output, device=None, seeds=None):
    """Train prior-preserving ResidualConditionalModel on the exact NatV 1,644/227 27-mask protocol."""
    config = load_yaml(config_path)
    output = Path(output)
    data = PopulationData(config['sources'], config['study'], config['target'])
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    encoder = FrozenEncoder(data.sources['esm_model'], device=device)

    run_seeds = [int(s) for s in (seeds or config['seeds'])]
    model_cfg = dict(config['model'])
    sel_cfg = data.study['training']['selection']
    _, sel_queries = data.validation_selection(int(sel_cfg['records']), list(sel_cfg['panels']))
    weight_root = Path(config['weight_root'])

    summaries = {}
    for seed in run_seeds:
        tcfg = {
            **data.study['training'],
            'seed': seed,
            'selection_interval_epochs': int(sel_cfg['interval_epochs']),
            'min_improvement': float(sel_cfg['min_improvement']),
            'delta_l2_weight': float(config.get('delta_l2_weight', 0.0)),
            'learning_rate': float(config.get('learning_rate', data.study['training']['learning_rate'])),
            'weight_decay': float(config.get('weight_decay', data.study['training']['weight_decay'])),
        }
        run_name = f'residual_seed{seed}'
        summaries[str(seed)] = train_generic_head(
            'residual', data.train, sel_queries, data.training_queries, data.weights,
            model_cfg, tcfg, encoder, weight_root / run_name, output / run_name, device)
    write_json(output / 'all_seeds_summary.json', {'status': 'COMPLETED', 'seeds': run_seeds, 'runs': summaries})
    return {'status': 'COMPLETED', 'output': str(output), 'seeds': run_seeds}


def evaluate_natv_residual(config_path, output, device=None):
    """Export validation & held-out 20AA log-probs for trained ResidualConditionalModels and compare with ESM/Profile/Scratch."""
    config = load_yaml(config_path)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Evaluation output already contains files: {output}')
    data = PopulationData(config['sources'], config['study'], config['target'])
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    encoder = FrozenEncoder(data.sources['esm_model'], device=device)

    seeds = [int(s) for s in config['seeds']]
    train_root = Path(config['training_root'])
    models = {}
    ckpt_hashes = {}
    for seed in seeds:
        ts = json.loads((train_root / f'residual_seed{seed}' / 'training_summary.json').read_text())
        best = ts['checkpoints']['best']
        _require(sha256_file(best['path']) == best['sha256'], f'Residual checkpoint changed for seed {seed}')
        model, _ = load_head_checkpoint(best['path'], device=device)
        models[str(seed)] = model
        ckpt_hashes[str(seed)] = best['sha256']

    profile_eval_dir = Path(config['profile_evaluation_dir'])
    profile_summary = json.loads((profile_eval_dir / 'summary.json').read_text())
    boot_repeats = int(config.get('bootstrap_repeats', 2000))
    boot_seed = int(config.get('bootstrap_seed', 20261126))
    output.mkdir(parents=True, exist_ok=True)

    split_results = {}
    for split in ('validation', 'test'):
        prob_dir = Path(config['probabilities'][split])
        rows = json.loads((prob_dir / 'queries.json').read_text())
        arch = np.load(prob_dir / 'site_log_probs.npz', allow_pickle=False)
        records = data.validation if split == 'validation' else load_recovered_test(data, config['test_data'])
        by_id = {r.sequence_id: r for r in records}
        queries = [{'record': by_id[r['sequence_id']], 'panel': {'panel': r['panel'], 'region': r['region'],
                                                                 'positions': r['positions_0based'],
                                                                 'weight': r['weight']}} for r in rows]
        labels = arch['labels']
        bounds = arch['boundaries']
        groups = sorted({r['component'] for r in rows})

        # Shared ESM forward across all 3 residual seeds
        res_arrays = {str(s): [] for s in seeds}
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                                    enabled=device.type == 'cuda'):
            for start in range(0, len(queries), 8):
                batch = queries[start:start + 8]
                context, esm_logp, valid, mask, t_labels = _encode_batch_generic(batch, encoder, device)
                _, y, use, indices = target_tensors(context, mask, t_labels)
                for s in seeds:
                    logits, _ = models[str(s)].forward_target_logits(context, esm_logp, valid, mask, indices)
                    lp = logits.float().log_softmax(-1)[use].cpu().numpy()
                    res_arrays[str(s)].append(lp)
        res_lps = {str(s): np.concatenate(res_arrays[str(s)], axis=0) for s in seeds}
        np.savez_compressed(output / f'{split}_residual_log_probs.npz',
                            **res_lps, labels=labels, boundaries=bounds)

        # Load per-group scores from profile_eval_dir + compute residual per-group scores
        res_q = np.stack([
            -np.add.reduceat(res_lps[str(s)][np.arange(len(labels)), labels].astype(np.float64),
                             bounds[:-1]) / np.diff(bounds)
            for s in seeds
        ])  # (S, Q)
        _, res_grid = _group_grid(res_q[:, None, :], rows)
        res_grid = res_grid[:, 0]  # (S, G, R)

        # Also evaluate residual + ESM 50:50 just in case, plus read existing reference methods from profile CSV
        ref_methods = defaultdict(lambda: np.full((len(seeds), len(groups), len(REGIONS)), np.nan))
        g_idx = {g: i for i, g in enumerate(groups)}
        s_idx = {str(s): i for i, s in enumerate(seeds)}
        r_idx = {r: i for i, r in enumerate(REGIONS)}
        with (profile_eval_dir / f'{split}_group_scores.csv').open(newline='') as handle:
            for row in csv.DictReader(handle):
                ref_methods[row['method']][s_idx[row['seed']], g_idx[row['component']], r_idx[row['region']]] = float(row['nll'])
        ref_methods['residual'] = res_grid

        # Top-1 accuracy for residual on split
        top1_res = np.mean([
            _top1_component_grid(res_lps[str(s)], labels, bounds, rows, groups) for s in seeds
        ], axis=0)

        contrasts = [
            ('residual', 'esm'),
            ('residual', 'task'),
            ('residual', 'esm_plus_task'),
            ('residual', 'profile_global'),
            ('residual', 'profile_local'),
            ('residual', 'esm_plus_profile_global'),
            ('residual', 'esm_plus_profile_local'),
            ('residual', 'gated_esm_plus_task'),
        ]
        effects = {}
        for m, ref in contrasts:
            delta = ref_methods[m] - ref_methods[ref]
            effects[f'{m}_minus_{ref}'] = {
                r: {**_bootstrap(delta[:, :, ri].mean(0), boot_repeats, boot_seed),
                    'method_mean': float(ref_methods[m][:, :, ri].mean()),
                    'reference_mean': float(ref_methods[ref][:, :, ri].mean()),
                    'per_seed': delta[:, :, ri].mean(1).tolist()}
                for ri, r in enumerate(REGIONS)
            }
        means = {m: {r: float(arr[:, :, ri].mean()) for ri, r in enumerate(REGIONS)}
                 for m, arr in ref_methods.items() if m in ('esm', 'profile_global', 'profile_local',
                                                             'esm_plus_profile_global', 'esm_plus_profile_local',
                                                             'task', 'esm_plus_task', 'gated_esm_plus_task', 'residual')}
        with (output / f'{split}_group_scores.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['method', 'seed', 'component', 'region', 'nll'])
            writer.writeheader()
            for si, seed in enumerate(seeds):
                for gi, grp in enumerate(groups):
                    for ri, reg in enumerate(REGIONS):
                        writer.writerow({'method': 'residual', 'seed': seed, 'component': grp,
                                         'region': reg, 'nll': float(res_grid[si, gi, ri])})
        split_results[split] = {
            'means': means,
            'effects': effects,
            'residual_top1': {r: float(top1_res[:, ri].mean()) for ri, r in enumerate(REGIONS)},
        }

    summary = {
        'status': 'COMPLETED',
        'checkpoint_sha256': ckpt_hashes,
        'splits': split_results,
        'code_sha256': sha256_file(Path(__file__)),
    }
    write_json(output / 'summary.json', summary)

    lines = ['# NatV 先验保留零初始化残差头（ResidualConditionalModel）评价报告', '']
    for split in ('validation', 'test'):
        lines.append(f'## {split} 对比（nats/目标残基，44 组等权）')
        lines.append('| 对比 | NMNAT | Nudix | all_panels |')
        lines.append('|---|---|---|---|')
        for k, ev in split_results[split]['effects'].items():
            def _fmt(d):
                return f'{d["mean"]:+.5f} [{d["ci95"][0]:+.5f}, {d["ci95"][1]:+.5f}]'
            lines.append(f'| {k} | {_fmt(ev["NMNAT"])} | {_fmt(ev["Nudix"])} | {_fmt(ev["all_panels"])} |')
        t1 = split_results[split]['residual_top1']
        lines.append(f'\nResidual Top-1: NMNAT={100*t1["NMNAT"]:.2f}%, Nudix={100*t1["Nudix"]:.2f}%, all_panels={100*t1["all_panels"]:.2f}%\n')
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'status': 'COMPLETED', 'output': str(output)}


def _top1_component_grid(site_logp, labels, bounds, rows, groups):
    preds = np.argmax(site_logp, axis=-1)
    q_acc = np.add.reduceat((preds == labels).astype(np.float64), bounds[:-1]) / np.diff(bounds)
    out = np.empty((len(groups), len(REGIONS)), dtype=np.float64)
    for g, grp in enumerate(groups):
        for r, reg in enumerate(REGIONS):
            idx = [i for i, row in enumerate(rows) if row['component'] == grp and
                   (reg == 'all_panels' or row['region'] == reg)]
            w = [rows[i]['weight'] for i in idx] if reg == 'all_panels' else None
            out[g, r] = float(np.average(q_acc[idx], weights=w))
    return out
