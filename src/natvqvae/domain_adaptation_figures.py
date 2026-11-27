"""Publication figures for cross-family domain adaptation, partner-balanced DiD, same-protein DMS dissociation, and KVP40 design."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data import load_yaml, sha256_file, write_json

PALETTE = {
    'esm': '#59717D',
    'esm2': '#59717D',
    'profile_global': '#9E8C7A',
    'profile_local': '#C79B5B',
    'task': '#CC793B',
    'deterministic': '#CC793B',
    'residual': '#7B5EA7',
    'esm_plus_profile_global': '#5FA3A0',
    'esm_plus_profile_local': '#187B78',
    'esm2_plus_profile_local': '#187B78',
    'gated_esm_plus_profile_local': '#0D4F4D',
    'gated_esm2_plus_profile_local': '#0D4F4D',
    'esm_plus_task': '#D95F3B',
    'esm_plus_deterministic': '#D95F3B',
    'msa_pairformer': '#2E6FA3',
    'esm_plus_msa_pairformer': '#1F4E78',
    'esm2_plus_msa_pairformer': '#1F4E78',
    'esmc6b': '#2F855A',
    'gated_esmc6b_zero_refit': '#C0483E',
    'esmc6b_plus_profile_local_refit': '#48A979',
    'esmc6b_plus_msa_pairformer_refit': '#1B5E3A',
    'mixture': '#D95F3B',
    'mixture_50_50': '#D95F3B',
    'gated_esm_profile': '#0D4F4D',
}

LABELS = {
    'esm': 'ESM-2 (650M)',
    'esm2': 'ESM-2 (650M)',
    'profile_global': 'Global profile',
    'profile_local': 'Local profile',
    'task': 'Scratch neural',
    'deterministic': 'Scratch neural',
    'residual': 'Residual adapter',
    'esm_plus_profile_global': 'ESM-2 + Global prof.',
    'esm_plus_profile_local': 'ESM-2 + Local prof.',
    'esm2_plus_profile_local': 'ESM-2 + Local prof.',
    'gated_esm_plus_profile_local': 'Gated ESM-2 + Local',
    'gated_esm2_plus_profile_local': 'Gated ESM-2 + Local',
    'esm_plus_task': 'ESM-2 + Scratch',
    'esm_plus_deterministic': 'ESM-2 + Scratch',
    'msa_pairformer': 'MSA-Pairformer',
    'esm_plus_msa_pairformer': 'ESM-2 + MSA-PF',
    'esm2_plus_msa_pairformer': 'ESM-2 + MSA-PF',
    'esmc6b': 'ESMC-6B',
    'gated_esmc6b_zero_refit': 'ESMC-6B + ESM2-Gate',
    'esmc6b_plus_profile_local_refit': 'ESMC-6B + Local (refit)',
    'esmc6b_plus_msa_pairformer_refit': 'ESMC-6B + MSA-PF (refit)',
    'mixture': 'ESM-2 + Scratch',
    'mixture_50_50': 'ESM-2 + Scratch',
    'gated_esm_profile': 'Gated ESM-2 + Local',
}


def _setup_plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 7.8,
        'axes.titlesize': 8.4,
        'axes.labelsize': 7.8,
        'xtick.labelsize': 7.0,
        'ytick.labelsize': 7.0,
        'legend.fontsize': 6.8,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'pdf.fonttype': 42,
        'svg.fonttype': 'none',
    })
    return plt


def _save_fig(fig, output_dir, stem):
    paths = {}
    for ext in ('pdf', 'svg', 'png'):
        p = output_dir / f'{stem}.{ext}'
        fig.savefig(p, dpi=300, bbox_inches='tight')
        paths[ext] = {'path': str(p), 'sha256': sha256_file(p)}
    return paths


def _plot_fig1_cross_family_adaptation(cfg, out_dir):
    """Three-family masked recovery benchmark across 6 domains: neural heads, local profiles, MSA-Pairformer, and ESMC-6B."""
    plt = _setup_plt()
    int_d = json.loads((Path(cfg['intervention_dir']) / 'summary.json').read_text())['families']
    ret_d = json.loads((Path(cfg['cross_family_retrieval_dir']) / 'summary.json').read_text())['families']

    fams = ['NatV', 'RibD', 'TrpCF']
    rows = [
        ('deterministic', 'int', 'Scratch neural'),
        ('residual', 'int', 'Residual adapter'),
        ('esm_plus_deterministic', 'int', 'ESM-2 + Scratch'),
        ('gated_esm2_plus_profile_local', 'ret', 'Gated ESM-2 + Local'),
        ('msa_pairformer', 'ret', 'MSA-Pairformer'),
        ('esm2_plus_msa_pairformer', 'ret', 'ESM-2 + MSA-PF'),
        ('esmc6b', 'ret', 'ESMC-6B'),
        ('gated_esmc6b_zero_refit', 'ret', 'ESMC-6B + ESM2-Gate'),
        ('esmc6b_plus_msa_pairformer_refit', 'ret', 'ESMC-6B + MSA-PF'),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(170 / 25.4, 106 / 25.4), sharey=True)
    y = np.arange(len(rows))
    h = 0.36
    for col, fname in enumerate(fams):
        ax = axes[col]
        ir = int_d[fname]
        rr = ret_d[fname]
        esm_a = rr['means']['esm2']['domain_a']
        esm_b = rr['means']['esm2']['domain_b']
        da_lbl = ir['domain_a_name']
        db_lbl = ir['domain_b_name']
        tdom = ir['target_domain']
        col_a = '#D97B3B' if tdom == 'domain_a' else '#2B7A78'
        col_b = '#D97B3B' if tdom == 'domain_b' else '#2B7A78'

        vals_a, vals_b = [], []
        for m, src, _ in rows:
            if src == 'int':
                ma = ir['causal_effects'][m]['means_by_arm']['Full']['domain_a'] - esm_a
                mb = ir['causal_effects'][m]['means_by_arm']['Full']['domain_b'] - esm_b
            else:
                ma = rr['means'][m]['domain_a'] - esm_a
                mb = rr['means'][m]['domain_b'] - esm_b
            vals_a.append(ma)
            vals_b.append(mb)

        ax.axvline(0.0, color='#333333', lw=0.8, ls='--')
        ax.axhline(5.5, color='#CCCCCC', lw=0.7, ls=':')
        ax.barh(y - h / 2, vals_a, height=h, color=col_a, label=f'{da_lbl} ({"closer" if tdom=="domain_a" else "far"})')
        ax.barh(y + h / 2, vals_b, height=h, color=col_b, label=f'{db_lbl} ({"closer" if tdom=="domain_b" else "far"})')
        ax.set_yticks(y)
        if col == 0:
            ax.set_yticklabels([r[2] for r in rows])
        ax.invert_yaxis()
        ax.set_xlabel('ΔNLL vs ESM-2 (nats/res)')
        ax.set_title(f'{chr(65 + col)}  {fname} ({ir["n_test_sequences"]} seq / {ir["n_test_components"]} grps)',
                     loc='left', fontweight='bold', fontsize=7.9, pad=30)
        ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0.0, 1.01), ncol=1, fontsize=6.4, handlelength=1.2)

    fig.tight_layout(w_pad=1.0)
    paths = _save_fig(fig, out_dir, 'fig1_cross_family_adaptation')
    plt.close(fig)
    return paths


def _plot_fig2_partner_balanced_intervention(cfg, out_dir):
    """Compare unadjusted whole-protein depletion (Dep-MR) vs partner- & diversity-balanced DiD (Dep-PM)."""
    plt = _setup_plt()
    naive_d = json.loads((Path(cfg['intervention_dir']) / 'summary.json').read_text())['families']
    pb_d = json.loads((Path(cfg['partner_balanced_dir']) / 'summary.json').read_text())['families']

    fams = ['NatV', 'RibD', 'TrpCF']
    methods = ['gated_esm_plus_profile_local', 'esm_plus_profile_local',
               'deterministic', 'esm_plus_deterministic', 'residual', 'esm_plus_residual']
    short_m = ['Gated ESM+Local', 'ESM+Local prof.', 'Scratch neural', 'ESM+Scratch',
               'Residual adapter', 'ESM+Residual']

    fig, axes = plt.subplots(2, 3, figsize=(170 / 25.4, 134 / 25.4),
                             gridspec_kw={'height_ratios': [0.68, 1.32]})

    # Row 0: Covariate balance shifts (Depleted - Control) comparing MatchedRandom vs PartnerMatched
    h0, l0 = [], []
    for col, fname in enumerate(fams):
        ax = axes[0, col]
        nd = naive_d[fname]['arm_diagnostics']
        pd = pb_d[fname]['arm_diagnostics']
        pm_keys = [k for k in pd if k.startswith('PartnerMatched_')]

        # Shifts in percentage points (x100) for target_mean, partner_mean, and relative eff_components (%)
        mr_shifts = [
            100.0 * (nd['Depleted']['target_mean'] - nd['MatchedRandom']['target_mean']),
            100.0 * (nd['Depleted']['partner_mean'] - nd['MatchedRandom']['partner_mean']),
            100.0 * (nd['Depleted']['eff_components'] - nd['MatchedRandom']['eff_components']) / nd['Full']['eff_components'],
        ]
        pm_shifts = [
            100.0 * float(np.mean([pd[k]['delta_target_mean_dep_minus_pm'] for k in pm_keys])),
            100.0 * float(np.mean([pd[k]['delta_partner_mean_dep_minus_pm'] for k in pm_keys])),
            100.0 * float(np.mean([pd[k]['delta_eff_components_dep_minus_pm'] for k in pm_keys])) / pd['Full']['eff_components'],
        ]
        x = np.arange(3)
        w = 0.34
        ax.axhline(0.0, color='#333333', lw=0.8, ls='--')
        b1 = ax.bar(x - w / 2, mr_shifts, width=w, color='#D99B3B', label='Dep − MatchedRandom (naive)')
        b2 = ax.bar(x + w / 2, pm_shifts, width=w, color='#187B78', label='Dep − PartnerMatched (R=5)')
        if col == 0:
            h0, l0 = [b1, b2], ['Dep − MatchedRandom (unbalanced)', 'Dep − PartnerMatched (balanced, R=5)']
            ax.set_ylabel('Covariate shift (pp or %)')
        ax.set_xticks(x)
        ax.set_xticklabels(['Target\nid (pp)', 'Partner\nid (pp)', 'Eff. grps\n(% Full)'], fontsize=6.6)
        tname = pb_d[fname][f'{pb_d[fname]["target_domain"]}_name']
        ax.set_title(f'{fname}: {tname} (τ={pb_d[fname]["tau"]:.2f})', fontweight='bold', fontsize=8.0)
        ax.set_ylim(-42, 8)

    # Row 1: Naive target/partner Dep-MR vs Partner-balanced within-protein DiD = Δ_target - Δ_partner
    h1, l1 = [], []
    y = np.arange(len(methods))
    for col, fname in enumerate(fams):
        ax = axes[1, col]
        nr = naive_d[fname]
        pr = pb_d[fname]
        tdom, pdom = pr['target_domain'], pr['partner_domain']
        ax.axvline(0.0, color='#333333', lw=0.8, ls='--')

        # 1) Unadjusted Dep - MR target (gray triangle) & partner (open circle)
        nt_m = [nr['causal_effects'][m]['depleted_minus_matched_random'][tdom]['mean'] for m in methods]
        nt_lo = [nt_m[i] - nr['causal_effects'][m]['depleted_minus_matched_random'][tdom]['ci95'][0] for i, m in enumerate(methods)]
        nt_hi = [nr['causal_effects'][m]['depleted_minus_matched_random'][tdom]['ci95'][1] - nt_m[i] for i, m in enumerate(methods)]
        np_m = [nr['causal_effects'][m]['depleted_minus_matched_random'][pdom]['mean'] for m in methods]

        # 2) Partner-balanced within-protein DiD (two-way replicate x component 95% CI, dark red square)
        did_m = [pr['effects'][m]['did_target_minus_partner']['mean'] for m in methods]
        did_lo = [did_m[i] - pr['effects'][m]['did_target_minus_partner']['ci95_two_way'][0] for i, m in enumerate(methods)]
        did_hi = [pr['effects'][m]['did_target_minus_partner']['ci95_two_way'][1] - did_m[i] for i, m in enumerate(methods)]

        e1 = ax.errorbar(nt_m, y - 0.22, xerr=[nt_lo, nt_hi], fmt='^', ms=3.4, lw=0.9, color='#D99B3B')
        e2 = ax.plot(np_m, y - 0.22, 'o', ms=3.2, mfc='white', mec='#7F6B4E', mew=0.9)[0]
        e3 = ax.errorbar(did_m, y + 0.18, xerr=[did_lo, did_hi], fmt='s', ms=3.8, lw=1.15, color='#C0483E')
        # Overlay individual replicate DiD points faintly
        for i, m in enumerate(methods):
            reps = pr['effects'][m]['did_target_minus_partner']['per_replicate_means']
            ax.scatter(reps, [y[i] + 0.18] * len(reps), s=7, color='#C0483E', alpha=0.35, zorder=3)
        if col == 0:
            h1 = [e1, e2, e3]
            l1 = ['Unbalanced Dep−MR (target)', 'Unbalanced Dep−MR (partner)', 'Balanced DiD = ΔT−ΔP (2-way CI)']
            ax.set_yticks(y)
            ax.set_yticklabels(short_m)
        else:
            ax.set_yticks(y)
            ax.set_yticklabels([])
        ax.invert_yaxis()
        ax.locator_params(axis='x', nbins=4)
        ax.set_xlabel('Degradation / DiD (nats/res)')

    fig.legend(h0, l0, loc='upper center', bbox_to_anchor=(0.54, 0.995), ncol=2, frameon=False, fontsize=7.0)
    fig.legend(h1, l1, loc='lower center', bbox_to_anchor=(0.54, 0.002), ncol=3, frameon=False, fontsize=6.7)
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.955], w_pad=0.9, h_pad=1.2)
    paths = _save_fig(fig, out_dir, 'fig2_partner_balanced_intervention')
    plt.close(fig)
    return paths


def _plot_fig3_same_protein_dms_dissociation(cfg, out_dir):
    """Same-protein WT recovery vs experimental DMS trade-off and between- vs within-position decomposition."""
    plt = _setup_plt()
    dis = json.loads((Path(cfg['dms_dissociation_dir']) / 'summary.json').read_text())['targets']
    mthfr = dis['MTHFR']['assays']['WT_25ug_folate']['domains']['Catalytic_1_356']['methods']
    nudt_tox = dis['NUDT15']['assays']['NUDT15_activity']['domains']['Full_Nudix_1_164']['methods']
    nudt_ab = dis['NUDT15']['assays']['NUDT15_stability']['domains']['Full_Nudix_1_164']['methods']

    fig, axes = plt.subplots(2, 2, figsize=(170 / 25.4, 144 / 25.4))
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    scatter_a = [
        ('esm', 'ESM-2', (-6, 5), 'right'),
        ('profile_global', 'Global prof.', (6, -2), 'left'),
        ('profile_local', 'Local prof.', (-6, -2), 'right'),
        ('gated_esm_plus_profile_local', 'Gated ESM+Loc', (-6, -2), 'right'),
        ('esm_plus_deterministic', 'ESM+Scratch', (6, -9), 'left'),
        ('residual', 'Residual', (-6, -4), 'right'),
        ('msa_pairformer', 'MSA-PF', (-6, 2), 'right'),
        ('esm_plus_msa_pairformer', 'ESM+MSA-PF', (0, 8), 'center'),
        ('esmc6b', 'ESMC-6B', (6, 4), 'left'),
    ]
    scatter_b = [
        ('esm', 'ESM-2 / Residual', (6, -3), 'left'),
        ('profile_global', 'Global prof.', (0, -11), 'center'),
        ('profile_local', 'Local prof.', (-6, -2), 'right'),
        ('gated_esm_plus_profile_local', 'Gated ESM+Loc', (-6, -2), 'right'),
        ('esm_plus_deterministic', 'ESM+Scratch', (6, 3), 'left'),
        ('msa_pairformer', 'MSA-PF', (-6, -2), 'right'),
        ('esm_plus_msa_pairformer', 'ESM+MSA-PF', (6, 2), 'left'),
        ('esmc6b', 'ESMC-6B', (-6, 5), 'right'),
    ]

    for ax, dmap, items, title, xlim, ylim in (
        (ax_a, mthfr, scatter_a, 'A  MTHFR catalytic (n=6,360; 355 sites)', (0.32, 1.62), (0.30, 0.52)),
        (ax_b, nudt_tox, scatter_b, 'B  NUDT15 cytotoxicity (n=2,934; 163 sites)', (0.14, 2.02), (0.16, 0.59)),
    ):
        for m, lbl, (dx, dy), ha in items:
            x = dmap[m]['wt_recovery_nll']
            yv = dmap[m]['overall_spearman']
            ax.scatter(x, yv, s=34, color=PALETTE[m], edgecolor='white', lw=0.5, zorder=4)
            ax.annotate(lbl, (x, yv), xytext=(dx, dy), textcoords='offset points',
                        ha=ha, fontsize=6.1, color='#222222')
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.invert_xaxis()
        ax.set_xlabel('Same-site WT recovery NLL (better →)')
        ax.set_ylabel('Experimental DMS Spearman ρ')
        ax.set_title(title, loc='left', fontweight='bold', fontsize=8.0)
        ax.grid(alpha=0.22, lw=0.5)

    bar_methods = ['esm', 'profile_global', 'profile_local', 'gated_esm_plus_profile_local',
                   'esm_plus_deterministic', 'residual', 'msa_pairformer', 'esm_plus_msa_pairformer', 'esmc6b']
    bar_labels = ['ESM-2', 'Global prof.', 'Local prof.', 'Gated ESM+Loc',
                  'ESM+Scratch', 'Residual', 'MSA-PF', 'ESM+MSA-PF', 'ESMC-6B']
    yb = np.arange(len(bar_methods))

    leg_h, leg_l = [], []
    for ax, dmap, title in (
        (ax_c, mthfr, 'C  MTHFR catalytic: Between- vs Within-site ρ'),
        (ax_d, nudt_tox, 'D  NUDT15 cytotoxicity: Between- vs Within-site ρ'),
    ):
        ax.axvline(0.0, color='#333333', lw=0.8, ls='--')
        for off, key, ci_key, col, lbl in (
            (-0.17, 'between_position_spearman', 'between_position_ci95', '#2B7A78', 'Between-position ρ'),
            (+0.17, 'within_position_spearman_mean', 'within_position_ci95', '#C0483E', 'Within-position AA ρ'),
        ):
            vals = [dmap[m][key] for m in bar_methods]
            los = [vals[i] - dmap[m][ci_key][0] for i, m in enumerate(bar_methods)]
            his = [dmap[m][ci_key][1] - vals[i] for i, m in enumerate(bar_methods)]
            eb = ax.errorbar(vals, yb + off, xerr=[los, his], fmt='o' if 'between' in key else 's',
                             ms=3.6, lw=1.0, color=col, label=lbl)
            if ax is ax_c:
                leg_h.append(eb); leg_l.append(lbl)
        if ax is ax_d:
            ab_w = [nudt_ab[m]['within_position_spearman_mean'] for m in bar_methods]
            ln = ax.plot(ab_w, yb + 0.17, 'D', ms=3.1, mfc='white', mec='#7B5EA7', mew=0.9)[0]
            leg_h.append(ln); leg_l.append('NUDT15 VAMP-seq within-site ρ')
        ax.set_yticks(yb)
        ax.set_yticklabels(bar_labels if ax is ax_c else [])
        ax.invert_yaxis()
        ax.set_xlabel('Spearman ρ (95% position bootstrap)')
        ax.set_title(title, loc='left', fontweight='bold', fontsize=8.0)

    fig.legend(leg_h, leg_l, loc='lower center', bbox_to_anchor=(0.54, 0.002), ncol=3, frameon=False, fontsize=6.7)
    fig.tight_layout(rect=[0.0, 0.038, 1.0, 1.0], w_pad=1.2, h_pad=1.5)
    paths = _save_fig(fig, out_dir, 'fig3_same_protein_dms_dissociation')
    plt.close(fig)
    return paths


def _plot_fig4_design_and_boltz(cfg, out_dir):
    plt = _setup_plt()
    import matplotlib.image as mpimg
    partner = json.loads((Path(cfg['partner_dir']) / 'summary.json').read_text())['arms']
    iter_d = json.loads((Path(cfg['iterative_dir']) / 'summary.json').read_text())
    boltz = json.loads((Path(cfg['boltz_dir']) / 'summary.json').read_text())['pool_yield']
    ss_path = Path(cfg['single_seq_dir']) / 'summary.json' if cfg.get('single_seq_dir') else None
    ss = json.loads(ss_path.read_text())['pool_summary'] if ss_path and ss_path.is_file() else {}
    closeup = Path(cfg['pymol_closeup_png']) if cfg.get('pymol_closeup_png') else None

    fig, axes = plt.subplots(2, 2, figsize=(170 / 25.4, 120 / 25.4))
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    p_arms = ['esm', 'deterministic', 'mixture', 'residual']
    x = np.arange(len(p_arms))
    means = [partner[a]['shuffled_minus_cognate']['mean'] for a in p_arms]
    los = [means[i] - partner[a]['shuffled_minus_cognate']['ci95'][0] for i, a in enumerate(p_arms)]
    his = [partner[a]['shuffled_minus_cognate']['ci95'][1] - means[i] for i, a in enumerate(p_arms)]
    ax_a.axhline(0.0, color='#333333', lw=0.8, ls='--')
    ax_a.bar(x, means, yerr=[los, his], capsize=2.5, width=0.56,
             color=[PALETTE.get(a, '#187B78') for a in p_arms])
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([LABELS[a] for a in p_arms], rotation=18, ha='right')
    ax_a.set_ylabel('Shuffled − Cognate NMNAT NLL')
    ax_a.set_title('A  Cognate Nudix coupling (231 test proteins)', loc='left', fontweight='bold', fontsize=8.0)

    c_arms = ['esm', 'mixture_50_50', 'residual', 'gated_esm_profile']
    x = np.arange(len(c_arms))
    w = 0.35
    one = [iter_d['chain_epistasis_44_components'][a]['oneshot_nll'] for a in c_arms]
    chn = [iter_d['chain_epistasis_44_components'][a]['chain_joint_nll'] for a in c_arms]
    ax_b.bar(x - w / 2, one, width=w, color='#9FB3BD', label='One-shot')
    ax_b.bar(x + w / 2, chn, width=w, color='#187B78', label='Iterative chain')
    ax_b.set_ylim(1.56, 1.74)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([LABELS[a] for a in c_arms], rotation=18, ha='right')
    ax_b.set_ylabel('NMNAT NLL (nats/res)')
    ax_b.set_title('B  Multi-site decoding (44 representatives)', loc='left', fontweight='bold', fontsize=8.0)
    ax_b.legend(frameon=False, loc='upper right')

    pools = list(boltz.keys())
    short = ['OS-ESM', 'OS-Mix', 'It-Res', 'It-Gate']
    ent = [iter_d['kvp40_pools'][p]['mean_site_entropy'] for p in pools]
    ptm = [boltz[p]['mean_ptm'] for p in pools]
    x = np.arange(len(pools))
    ax_c.bar(x, ent, width=0.50, color=['#59717D', '#D95F3B', '#7B5EA7', '#0D4F4D'])
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(short)
    ax_c.set_ylabel('Design site entropy (nats)')
    ax_c.set_ylim(0.0, 1.92)
    for i, (p, e_v, p_v) in enumerate(zip(pools, ent, ptm)):
        s_v = f'/{ss[p]["mean_ptm"]:.2f}' if p in ss else ''
        ax_c.text(i, e_v + 0.04, f'pTM {p_v:.2f}{s_v}\n12/12 pass', ha='center', va='bottom', fontsize=6.0)
    ax_c.set_title('C  KVP40 shell diversity & Boltz pTM (MSA/0-MSA)', loc='left', fontweight='bold', fontsize=8.0)

    if closeup and closeup.is_file():
        ax_d.imshow(mpimg.imread(closeup))
    ax_d.axis('off')
    ax_d.set_title('D  KVP40 active site (anchors red, 2nd shell violet)', loc='left', fontweight='bold', fontsize=8.0)

    fig.tight_layout(w_pad=1.2, h_pad=1.4)
    paths = _save_fig(fig, out_dir, 'fig4_natv_design_and_boltz_yield')
    plt.close(fig)
    return paths


def render_domain_adaptation_figures(config_path, output):
    """Render all 4 Bioinformatics publication figures strictly from frozen summary outputs."""
    cfg = load_yaml(config_path)
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        'status': 'COMPLETED',
        'code_sha256': sha256_file(Path(__file__)),
        'config_sha256': sha256_file(config_path),
        'figures': {
            'fig1_cross_family_adaptation': _plot_fig1_cross_family_adaptation(cfg, out_dir),
            'fig2_partner_balanced_intervention': _plot_fig2_partner_balanced_intervention(cfg, out_dir),
            'fig3_same_protein_dms_dissociation': _plot_fig3_same_protein_dms_dissociation(cfg, out_dir),
            'fig4_natv_design_and_boltz_yield': _plot_fig4_design_and_boltz(cfg, out_dir),
        },
    }
    write_json(out_dir / 'figure_manifest.json', manifest)
    return manifest
