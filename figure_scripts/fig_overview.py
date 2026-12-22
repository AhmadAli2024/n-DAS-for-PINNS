"""Draws figures/error_overview.pdf: the relative L2, Linf and L1 errors of every line-search
and LM run, in the full space and restricted to the DAS, on one logarithmic axis per norm.

All errors are computed from the saved final parameters on the grids of the paper. The fixed-step
runs are in the tables only: their full-space heat-1D run ends on a transient spike.
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import *
from runs import runs
from solutions import get
from matplotlib.lines import Line2D
OUT = sys.argv[1]
GROUPS = [('wave-1D', 'wave', ('BT', 'Wolfe')), ('Poisson-2D', 'poisson', ('BT', 'Wolfe', 'LM')),
          ('heat-1D', 'heat', ('BT', 'Wolfe')), ('Burgers-1D', 'burgers', ('BT', 'Wolfe', 'LM'))]
RING = dict(marker='o', ms=7.6, mfc='none', mec='0.15', mew=0.8)
DOT = dict(marker='o', ms=3.6, mew=0.0)
CROSS = dict(marker='x', ms=4.4, mew=1.1)

def norms(exp, r):
    d = get(exp, r); e = (d['u'] - d['ue']).ravel(); u = d['ue'].ravel()
    return (np.linalg.norm(e) / np.linalg.norm(u), np.abs(e).max() / np.abs(u).max(), np.abs(e).sum() / np.abs(u).sum())

fig, axs = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.75), sharey=True)
y, ticks, labels, rows = 0.0, [], [], []
for title, exp, globs in GROUPS:
    for i, g in enumerate(globs):
        rows.append((y, title if i == 0 else '', exp, g)); ticks.append(y); labels.append(g); y += 1.0
    y += 0.55
for k, ax in enumerate(axs):
    ax.set_xscale('log'); ax.set_xlim(1.2e-8, 9); ax.set_axisbelow(True)
    for yy, title, exp, g in rows:
        for r in runs(exp):
            if r.glob_ != g: continue
            style = RING if not r.das else DOT if exp in ('wave', 'poisson') or r.sel == 'full' else CROSS
            ax.plot(norms(exp, r)[k], yy, ls='', color=COL[g], zorder=4 if not r.das else 3, **style)
        if title and k == 0:
            ax.text(-0.62, yy, title, transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=9.5)
    ax.set_title('relative ' + LP[{0: 2, 1: 'inf', 2: 1}[k]] + ' error')
    ax.set_xticks([1e-7, 1e-5, 1e-3, 1e-1]); ax.minorticks_off()
    ax.tick_params(axis='y', length=0)
    for side in ('left', 'right', 'top'): ax.spines[side].set_visible(False)
axs[0].set_ylim(y - 0.9, -0.6); axs[0].set_yticks(ticks); axs[0].set_yticklabels(labels)
bottom_legend(fig, [Line2D([], [], ls='', **RING), Line2D([], [], ls='', color='0.2', **DOT), Line2D([], [], ls='', color='0.2', **CROSS)],
              ['full space', 'DAS (full selection or full batch)', 'DAS (batch selection)'], columnspacing=1.6, handletextpad=0.3)
save(fig, OUT + '/error_overview.pdf')
print('error overview done')
