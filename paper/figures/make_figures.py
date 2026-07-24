#!/usr/bin/env python3
"""V4 figures: designed at column width so LaTeX won't downscale text.

This is the canonical figure script for the paper (kept as make_figures.py);
it regenerates the figure PDFs referenced by main.tex (fig1_pareto.pdf,
fig3_overlay.pdf, fig4_sft_trap.pdf) from eval_results/ at the repo root.
"""
import json, os
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# Design at twice column width so text reads correctly when LaTeX scales by 0.5.
# ICML \columnwidth ~ 3.25in, so figsize=(6.5, ...) renders at half size on page.
mpl.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif', 'Times'],
    'font.size': 18, 'axes.labelsize': 19, 'axes.titlesize': 19,
    'legend.fontsize': 16, 'xtick.labelsize': 17, 'ytick.labelsize': 17,
    'axes.linewidth': 1.4, 'xtick.major.width': 1.4, 'ytick.major.width': 1.4,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'figure.dpi': 200, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.05,
})

C_COLD  = '#999999'
C_LATE  = '#D55E00'
C_EARLY = '#009E73'
C_BASE  = '#000000'

EVAL = str(Path(__file__).resolve().parents[2] / "eval_results")
OUT = Path(__file__).parent

def load(path, key='click_in_gt'):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None, 0
    rows = []
    with open(path) as f:
        for line in f:
            try: rows.append(json.loads(line.strip()))
            except: pass
    if not rows: return None, 0
    for k in [key, 'correct', 'hit']:
        c = sum(1 for x in rows if x.get(k, False))
        if c > 0: return c/len(rows)*100, len(rows)
    return 0, len(rows)

CONFIGS = [
    ('SFT',                 'cold',  'v42_sft_cp{}_test',          'sspro_v42_sft_cp{}',          'osworld_g_sft_cp{}'),
    ('SFD-EMA',             'cold',  'v42_self_ema_cp{}_test',     'sspro_v42_self_ema_cp{}',     'osworld_g_self_ema_cp{}'),
    ('SFD-4B',              'cold',  'v42_4b_hint_cp{}_test',      'sspro_v42_4b_hint_cp{}',      'osworld_g_4b_hint_cp{}'),
    ('SFT +RL Late',        'late',  'v42_grpo_sftcp900_cp{}_test','sspro_v42_grpo_sftcp900_cp{}','osworld_g_v42_grpo_sftcp900_cp{}'),
    ('SFD-EMA +RL Late',    'late',  'v42_grpo_ema_cp{}_test',     'sspro_v42_grpo_ema_cp{}',     'osworld_g_grpo_ema_cp{}'),
    ('SFD-4B +RL Late',     'late',  'v42_grpo_4bhint_cp{}_test',  'sspro_v42_grpo_4bhint_cp{}', 'osworld_g_grpo_4bhint_cp{}'),
    ('SFT +RL Early',       'early', 'v42_grpo_cp{}_test',         'sspro_v42_grpo_cp{}',        'osworld_g_grpo_cp{}'),
    ('SFD-EMA +RL Early',   'early', 'v42_grpo_emacp100_cp{}_test','sspro_v42_grpo_emacp100_cp{}','osworld_g_v42_grpo_emacp100_cp{}'),
    ('SFD-4B +RL Early',    'early', 'v42_grpo4bh_cp{}_test',      'sspro_v42_grpo4bh_cp{}',     'osworld_g_grpo4bh_cp{}'),
]

def best_per_config():
    """Per-row best-checkpoint values, hard-coded from \\cref{tab:main} so
    the OOD axis on the Pareto plot includes ScreenSpot-V2 (which was only
    run at the per-row best checkpoint, not at every checkpoint)."""
    # (name, family, cp, in_dist, OOD_mean_of_three) -- OOD is the mean of
    # SS-Pro / OSWorld-G / SS-V2 reported in tab:main.
    return [
        ('SFT',                 'cold',  900,  82.1, 60.8),
        ('SFD-EMA',             'cold',  700,  76.8, 64.5),
        ('SFD-4B',              'cold',  200,  76.5, 65.0),
        ('SFT +RL Late',        'late', 1000,  80.8, 63.1),
        ('SFD-EMA +RL Late',    'late',  800,  79.0, 63.2),
        ('SFD-4B +RL Late',     'late',  200,  79.7, 64.4),
        ('SFT +RL Early',       'early', 500,  77.2, 64.3),
        ('SFD-EMA +RL Early',   'early', 400,  75.4, 65.2),
        ('SFD-4B +RL Early',    'early', 250,  76.5, 66.3),
    ]

# Base = Qwen3.5-2B; OOD includes SS-V2 (52.2 + 47.5 + 83.0)/3 = 60.9.
BASE = ('Qwen3.5-2B (base)', 'base', 0, 70.0, 60.9)


def fig1_pareto():
    pts = [BASE] + best_per_config()

    # Pareto frontier hard-coded to the three '+RL Early' configurations
    # (SFT Early, SFD-EMA Early, SFD-4B Early) per the paper's narrative.
    pareto_names = {'SFT +RL Early', 'SFD-EMA +RL Early', 'SFD-4B +RL Early'}
    pareto_set = pareto_names

    fig, ax = plt.subplots(figsize=(9.0, 6.8))

    # (Pareto frontier line removed per user.)

    # Wong color-blind-safe palette: cold-start type -> color.
    COLORS = {'SFT': '#0072B2', 'SFD-EMA': '#E69F00', 'SFD-4B': '#CC79A7'}
    # Stage -> shape.
    SHAPES = {'plain': 'o', 'late': 's', 'early': '^'}

    def classify(name):
        # Returns (cold_type, stage) or (None, None) for the base point.
        if name == 'Qwen3.5-2B (base)':
            return None, None
        if '+RL Early' in name:
            stage = 'early'
        elif '+RL Late' in name:
            stage = 'late'
        else:
            stage = 'plain'
        cold_type = name.split(' +')[0]   # 'SFT', 'SFD-EMA', 'SFD-4B'
        return cold_type, stage

    # Plot points: shape = stage, color = cold-start type. (No halo rings;
    # the Pareto frontier line was removed at the user's request.)
    for name, family, cp, own, ood in pts:
        cold, stage = classify(name)
        if cold is None:
            ax.scatter(own, ood, marker='*', s=480, facecolor='#000000',
                       edgecolor='white', linewidth=1.4, alpha=1.0, zorder=4)
        else:
            ax.scatter(own, ood, marker=SHAPES[stage], s=240,
                       facecolor=COLORS[cold], edgecolor='white',
                       linewidth=1.4, alpha=1.0, zorder=4)

    # Label only the four highlighted points (3 Pareto + base). Hand-tuned
    # offsets chosen to keep each label in an empty quadrant.
    HIGHLIGHT_OFFS = {
        'Qwen3.5-2B (base)':   ( 0.55,  0.10, 'left',   'normal', 'italic'),
        'SFT':                 ( 0.55,  0.10, 'left',   'bold',   'normal'),
        'SFD-4B +RL Early':    ( 0.10,  0.55, 'left',   'bold',   'normal'),
        'SFD-4B +RL Late':     ( 0.55,  0.10, 'left',   'bold',   'normal'),
        'SFT +RL Late':        ( 0.55,  0.10, 'left',   'bold',   'normal'),
    }
    for name, family, cp, own, ood in pts:
        if name not in HIGHLIGHT_OFFS:
            continue
        dx, dy, ha, weight, style = HIGHLIGHT_OFFS[name]
        # The triangle marker has its centroid offset from its bbox centre,
        # so for +RL Early points (triangle), nudge the highlight ring DOWN
        # by a small visual amount so it sits concentric with the triangle.
        cy = ood
        if '+RL Early' in name:
            cy = ood - 0.05
        ax.plot([own, own + dx*0.85], [cy, ood + dy*0.85],
                color='#888888', lw=0.6, alpha=0.85, zorder=2)
        ax.scatter(own, cy, marker='o', s=520, facecolor='none',
                   edgecolor='#444444', linewidth=1.4, zorder=5)
        ax.text(own + dx, ood + dy, name, fontsize=9, ha=ha, va='center',
                fontweight=weight, fontstyle=style, color='#222222',
                alpha=0.98)

    ax.set_xlabel('In-distribution accuracy (%)', fontweight='bold', fontsize=11)
    ax.set_ylabel('OOD mean (%)', fontweight='bold', fontsize=11)
    ax.tick_params(labelsize=10)
    ax.grid(True, linestyle=':', alpha=0.25, linewidth=0.8)
    ax.spines[['top','right']].set_visible(False)

    xs = [p[3] for p in pts]; ys = [p[4] for p in pts]
    ax.set_xlim(min(xs) - 2.0, max(xs) + 2.5)
    ax.set_ylim(min(ys) - 2.4, max(ys) + 3.0)

    # ---- Single combined legend at top-left ----
    # All entries (cold-start type, training stage, frontier + base) live
    # inside one framed block in the upper-left corner of the axes, with
    # bold section headers separating the groups.
    color_h = [
        plt.Line2D([0],[0], marker='o', linestyle='', markerfacecolor=COLORS[t],
                   markeredgecolor='white', markeredgewidth=1.0,
                   markersize=13, label=t)
        for t in ['SFT', 'SFD-EMA', 'SFD-4B']]
    shape_h = [
        plt.Line2D([0],[0], marker=SHAPES[s], linestyle='',
                   markerfacecolor='#666666', markeredgecolor='white',
                   markeredgewidth=1.0, markersize=13,
                   label={'plain':'Cold-start only',
                          'late':'+RL Late (step 900)',
                          'early':'+RL Early (step 100)'}[s])
        for s in ['plain', 'late', 'early']]
    misc_h = [
        plt.Line2D([0],[0], marker='*', linestyle='', markerfacecolor='#000000',
                   markeredgecolor='white', markeredgewidth=1.0,
                   markersize=18, label='Base (Qwen3.5-2B)'),
    ]
    # Use empty (invisible) handles for section headers so the legend has
    # bold "Cold-start type" / "Training stage" / "Other" rows above each
    # group.
    blank = plt.Line2D([0],[0], linestyle='', marker='', label='')
    def hdr(text):
        h = plt.Line2D([0],[0], linestyle='', marker='', label=text)
        return h
    handles = [
        hdr(r'$\bf{Cold\text{-}start\ type}$'), *color_h,
        hdr(r'$\bf{Training\ stage}$'),         *shape_h,
        hdr(r'$\bf{Other}$'),                   *misc_h,
    ]
    leg = ax.legend(handles=handles, loc='upper left',
                    bbox_to_anchor=(0.01, 0.99),
                    frameon=True, framealpha=0.96, edgecolor='#BBBBBB',
                    fontsize=12, handletextpad=0.5,
                    borderpad=0.55, labelspacing=0.40)
    leg.get_frame().set_linewidth(0.8)

    fig.tight_layout()
    fig.savefig(OUT / 'fig1_pareto.pdf')
    print('  saved fig1_pareto.pdf')


def fig4_sft_trap():
    """3 x 3 grid: rows = cold-start method, columns = benchmark
    (in-distribution, ScreenSpot-Pro, OSWorld-G). Each cell plots three
    trajectories: cold-start (gray dotted), +RL Late (gray solid),
    +RL Early (highlighted in the method's accent colour)."""

    METHODS = [
        # (display name, cold-templates (own, ss, og), early-templates,
        #  early_cp, late-templates, late_cp, highlight color)
        ('SFT',
         ('v42_sft_cp{}_test', 'sspro_v42_sft_cp{}', 'osworld_g_sft_cp{}'),
         ('v42_grpo_cp{}_test', 'sspro_v42_grpo_cp{}', 'osworld_g_grpo_cp{}'), 100,
         ('v42_grpo_sftcp900_cp{}_test', 'sspro_v42_grpo_sftcp900_cp{}',
          'osworld_g_v42_grpo_sftcp900_cp{}'), 900,
         '#0072B2'),
        ('SFD-EMA',
         ('v42_self_ema_cp{}_test', 'sspro_v42_self_ema_cp{}', 'osworld_g_self_ema_cp{}'),
         ('v42_grpo_emacp100_cp{}_test', 'sspro_v42_grpo_emacp100_cp{}',
          'osworld_g_v42_grpo_emacp100_cp{}'), 100,
         ('v42_grpo_ema_cp{}_test', 'sspro_v42_grpo_ema_cp{}', 'osworld_g_grpo_ema_cp{}'), 900,
         '#E69F00'),
        ('SFD-4B',
         ('v42_4b_hint_cp{}_test', 'sspro_v42_4b_hint_cp{}', 'osworld_g_4b_hint_cp{}'),
         ('v42_grpo4bh_cp{}_test', 'sspro_v42_grpo4bh_cp{}', 'osworld_g_grpo4bh_cp{}'), 100,
         ('v42_grpo_4bhint_cp{}_test', 'sspro_v42_grpo_4bhint_cp{}',
          'osworld_g_grpo_4bhint_cp{}'), 900,
         '#CC79A7'),
    ]

    BENCHMARKS = ['In-distribution', 'ScreenSpot-Pro', 'OSWorld-G']

    # Minimum sample-count thresholds per benchmark, used to drop
    # in-progress / incomplete runs that would otherwise show noisy
    # accuracy numbers. Order matches the templates tuple
    # (own / ss-pro / osworld-g).
    MIN_N = (2000, 1530, 447)

    def collect(templates, cp_range, x_offset=0):
        out = []
        for cp in cp_range:
            vals = []
            ok = True
            for t, min_n in zip(templates, MIN_N):
                v, n = load(f"{EVAL}/{t.format(cp)}/results.jsonl")
                if v is None or n < min_n:
                    ok = False
                    break
                vals.append(v)
            if not ok:
                continue
            out.append((cp + x_offset, *vals))
        return out

    def smooth(xs, ys):
        try:
            from scipy.interpolate import make_interp_spline
        except Exception:
            return xs, ys
        if len(xs) < 4:
            return xs, ys
        import numpy as np
        xs_arr = np.asarray(xs, dtype=float)
        ys_arr = np.asarray(ys, dtype=float)
        order = np.argsort(xs_arr)
        xs_arr = xs_arr[order]; ys_arr = ys_arr[order]
        xs_dense = np.linspace(xs_arr.min(), xs_arr.max(), 240)
        try:
            spl = make_interp_spline(xs_arr, ys_arr, k=min(3, len(xs_arr)-1))
            ys_dense = spl(xs_dense)
        except Exception:
            return xs_arr.tolist(), ys_arr.tolist()
        return xs_dense.tolist(), ys_dense.tolist()

    fig, axes = plt.subplots(3, 3, figsize=(13.0, 10.5), sharex=False)
    GRAY = '#9A9A9A'
    import matplotlib.colors as _mc
    def _wash(c, amt=0.55):
        rgb = _mc.to_rgb(c)
        return tuple(rgb[i] * (1 - amt) + amt for i in range(3))

    # Base model accuracy at training step 0 (Qwen3.5-2B base from
    # tab:main): in-dist 70.0, SS-Pro 52.2, OSWorld-G 47.5. Each
    # cold-start trajectory begins from this point.
    BASE_POINT = (0, 70.0, 52.2, 47.5)

    for row_idx, (name, cold_t, early_t, ecp, late_t, lcp, hl) in enumerate(METHODS):
        cold = [BASE_POINT] + collect(cold_t, range(50, 1050, 50))
        early = collect(early_t, range(50, 1050, 50), x_offset=ecp)
        late = collect(late_t, range(50, 1050, 50), x_offset=lcp)

        cold_at = {r[0]: r[1:] for r in cold}
        if ecp in cold_at:
            early = [(ecp,) + cold_at[ecp]] + [r for r in early if r[0] > ecp]
        if lcp in cold_at:
            late = [(lcp,) + cold_at[lcp]] + [r for r in late if r[0] > lcp]

        for col_idx in range(3):
            ax = axes[row_idx][col_idx]
            metric_idx = col_idx + 1   # 1=in-dist, 2=ss-pro, 3=osg

            def plot_one(rows, color, lw, alpha, ls, zorder=2):
                xs = [r[0] for r in rows]
                ys = [r[metric_idx] for r in rows]
                xs_s, ys_s = smooth(xs, ys)
                ax.plot(xs_s, ys_s, linestyle=ls, color=color, lw=lw,
                        alpha=alpha, zorder=zorder, solid_capstyle='round')

            plot_one(cold,  _wash(hl, 0.55), lw=2.4, alpha=1.00, ls=(0, (1.6, 1.4)))
            plot_one(late,  _wash(hl, 0.65), lw=2.0, alpha=0.80, ls='-')
            plot_one(early, hl,              lw=3.0, alpha=1.00, ls='-', zorder=4)

            for cpx in [ecp, lcp]:
                ax.axvline(cpx, color='#999999', lw=0.6, linestyle='--',
                           alpha=0.45, zorder=1)
            # Mark the base model (step 0) with a black star.
            ax.scatter([0], [BASE_POINT[1+col_idx]], marker='*',
                       s=240, color='#000000', edgecolor='white',
                       linewidth=1.2, zorder=5)

            ax.grid(True, linestyle=':', alpha=0.30, linewidth=0.7)
            ax.spines[['top','right']].set_visible(False)
            ax.tick_params(labelsize=11)

            if row_idx == 0:
                ax.set_title(BENCHMARKS[col_idx], fontweight='bold',
                             fontsize=14, pad=6)
            ax.set_xlabel('Training step', fontweight='bold', fontsize=12)
            if col_idx == 0:
                ax.set_ylabel(f'{name}\nAccuracy (%)', fontweight='bold',
                              fontsize=14)

    # Bottom legend, generic class proxies (no per-metric line styles
    # since each cell is one metric).
    legend_h = [
        plt.Line2D([0],[0], marker='*', linestyle='', markerfacecolor='#000000',
                   markeredgecolor='white', markeredgewidth=1.0,
                   markersize=16, label='Base (step 0)'),
        plt.Line2D([0],[0], linestyle=(0, (1.6, 1.4)), color=GRAY, lw=2.8, alpha=0.95,
                   label='cold-start'),
        plt.Line2D([0],[0], linestyle='-', color=GRAY, lw=2.8, alpha=0.75,
                   label='+RL Late'),
        plt.Line2D([0],[0], linestyle='-', color='#222', lw=3.6, alpha=0.97,
                   label='+RL Early'),
    ]
    leg = fig.legend(handles=legend_h, loc='lower center', ncol=4,
                     bbox_to_anchor=(0.5, 0.0),
                     frameon=True, framealpha=0.95, edgecolor='#BBBBBB',
                     fontsize=15, handletextpad=0.6, borderpad=0.6,
                     labelspacing=0.4, columnspacing=1.8, handlelength=3.0)
    leg.get_frame().set_linewidth(0.8)

    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / 'fig4_sft_trap.pdf')
    print('  saved fig4_sft_trap.pdf')


def collect_trajectories(group):
    """Like best_per_config but returns all checkpoints."""
    out = {}
    for name, family, ot, ss, og in group:
        rows = []
        for cp in range(50, 1500, 50):
            ao, no = load(f"{EVAL}/{ot.format(cp)}/results.jsonl")
            as_, ns = load(f"{EVAL}/{ss.format(cp)}/results.jsonl")
            ag, ng = load(f"{EVAL}/{og.format(cp)}/results.jsonl")
            if ao is None or as_ is None or ag is None: continue
            if no < 2000 or ns < 1530 or ng < 447: continue
            rows.append((cp, ao, as_, ag))
        if rows:
            out[name] = rows
    return out


def fig3_overlay():
    """Cold-start (dotted, dim) vs RL (solid, bold) trajectories."""
    cold_data = collect_trajectories([c for c in CONFIGS if c[1] == 'cold'])
    late_data = collect_trajectories([c for c in CONFIGS if c[1] == 'late'])
    early_data = collect_trajectories([c for c in CONFIGS if c[1] == 'early'])

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))

    families = [
        ('SFT',     '#000000'),
        ('SFD-EMA', '#E69F00'),
        ('SFD-4B',  '#56B4E9'),
    ]

    # Plot cold (dotted) under late/early
    for ax_idx, ax in enumerate(axes):
        get_y = (lambda r: r[1]) if ax_idx == 0 else (lambda r: (r[2]+r[3])/2)

        for fam_name, col in families:
            if fam_name in cold_data:
                rows = cold_data[fam_name]
                ax.plot([r[0] for r in rows], [get_y(r) for r in rows],
                        ':', color=col, lw=2.0, alpha=0.55,
                        label=f'{fam_name} cold-start' if ax_idx == 1 else None)
        for fam_name, col in families:
            late_name = f'{fam_name} +RL Late'
            if late_name in late_data:
                rows = late_data[late_name]
                ax.plot([r[0] for r in rows], [get_y(r) for r in rows],
                        '-', color=col, lw=2.8, alpha=0.85, marker='^',
                        markersize=8, markeredgecolor='white', markeredgewidth=1,
                        label=f'{fam_name} +RL Late' if ax_idx == 1 else None)
            early_name = f'{fam_name} +RL Early'
            if early_name in early_data:
                rows = early_data[early_name]
                ax.plot([r[0] for r in rows], [get_y(r) for r in rows],
                        '-', color=col, lw=3.2, alpha=0.95, marker='*',
                        markersize=14, markeredgecolor='white', markeredgewidth=1,
                        label=f'{fam_name} +RL Early' if ax_idx == 1 else None)

        ax.set_xlabel('Training step', fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.45, linewidth=1.0)
        ax.spines[['top','right']].set_visible(False)

    axes[0].set_ylabel('In-distribution accuracy (%)', fontweight='bold')
    axes[0].set_title('In-distribution', fontweight='bold')
    axes[0].set_ylim(70, 84)

    axes[1].set_ylabel('OOD accuracy, mean (%)', fontweight='bold')
    axes[1].set_title('Out-of-distribution', fontweight='bold')
    axes[1].set_ylim(46, 56)
    leg = axes[1].legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
                  frameon=True, framealpha=0.96, edgecolor='#999999',
                  fontsize=14, labelspacing=0.7, handletextpad=0.7,
                  borderpad=0.7, fancybox=False)
    leg.get_frame().set_linewidth(1.4)

    fig.tight_layout()
    fig.savefig(OUT / 'fig3_overlay.pdf')
    print('  saved fig3_overlay.pdf')


if __name__ == '__main__':
    print('Generating v4 figures...')
    fig1_pareto()
    fig4_sft_trap()
    fig3_overlay()
    print('Done.')
