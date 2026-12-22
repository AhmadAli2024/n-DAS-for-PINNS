"""Draws figures/heat_sgd.pdf: heat-1D, mini-batch SGD."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import *
from runs import runs
from matplotlib.lines import Line2D
OUT = sys.argv[1]
R = runs('heat')
G = ['fixed', 'BT', 'Wolfe']
KINDS = ['full', 'batch', 'full_sel']
LS = {'full': '-', 'batch': '--', 'full_sel': ':'}
LAB = {'full': 'full-space SGD', 'batch': r'DAS-SGD, batch selection', 'full_sel': r'DAS-SGD, full selection'}
def pick(g, kind):
    for r in R:
        if r.glob_ != g: continue
        if kind == 'full' and r.observe: return r
        if kind == 'batch' and r.das and r.sel == 'batch': return r
        if kind == 'full_sel' and r.das and r.sel == 'full': return r

fig = plt.figure(figsize=(TEXTWIDTH, 4.2))
gs = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.0])
for ax, (key, yl) in zip(lead_row(fig, gs[0]), [('l2_error', ERR), ('full_loss', 'training loss'),
                                                ('test_loss', 'test loss')]):
    ax.set_xlim(0, 10000)
    for g in G:
        for k, kind in enumerate(KINDS):
            r = pick(g, kind)
            ax.plot(r['step'], running_median(r[key], 25), LS[kind], color=COL[g],
                    lw=1.0 if key == 'l2_error' else 0.9,
                    **gmark(ax, r['step'], g, k, n=6 if key == 'l2_error' else 4))
    ax.set_yscale('log'); ax.set_title(yl); time_axis(ax)
    if key == 'l2_error': plain_log_ticks(ax, [0.02, 0.05, 0.1, 0.2, 0.5])
    else: decade_ticks(ax)
low = gs[1].subgridspec(1, 3)
for j, g in enumerate(G):
    ax = fig.add_subplot(low[0, j]); ax.set_xlim(0, 10000)
    for k, kind in enumerate(KINDS):
        r = pick(g, kind)
        ax.plot(r['step'], running_median(r['subspace_dim'], 25), LS[kind], color=COL[g], lw=1.0,
                **gmark(ax, r['step'], g, k))
    ax.set_title(r'$k_t$, ' + GNAME[g]); ax.set_ylim(0, 200); time_axis(ax)
h1 = [ghandle(g) for g in G]
h2 = [Line2D([], [], color='k', ls=LS[k], lw=1.0) for k in KINDS]
bottom_legend(fig, h1 + h2, [GNAME[g] for g in G] + [LAB[k] for k in KINDS])
save(fig, OUT + '/heat_sgd.pdf')
print('heat done')
