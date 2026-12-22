"""Draws figures/poisson_gn.pdf and figures/poisson_selection.pdf: Poisson-2D, Gauss-Newton."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import *
from runs import runs
from matplotlib.lines import Line2D
OUT = sys.argv[1]
R = runs('poisson')
G = ['BT', 'Wolfe', 'LM']
KINDS = ['full', 0.999, 0.9999]
LS = {'full': '-', 0.999: ':', 0.9999: '--'}
LAB = {'full': 'full space', 0.999: r'DAS-GN, $\tau=0.999$', 0.9999: r'DAS-GN, $\tau=0.9999$'}
def pick(g, kind):
    for r in R:
        if r.glob_ != g: continue
        if kind == 'full' and not r.das: return r
        if kind != 'full' and r.das and abs(r.tau - kind) < 1e-12: return r

fig = plt.figure(figsize=(TEXTWIDTH, 4.65))
gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.12])
for ax, (key, yl) in zip(lead_row(fig, gs[0]), [('l2_error', ERR), ('full_loss', 'training loss'),
                                                ('test_loss', 'test loss')]):
    ax.set_xscale('symlog', linthresh=100); ax.set_xlim(0, 10000)
    for g in G:
        for k, kind in enumerate(KINDS):
            r = pick(g, kind)
            ax.plot(r['step'], r[key], LS[kind], color=COL[g], lw=1.0 if key == 'l2_error' else 0.9,
                    **gmark(ax, r['step'], g, k, n=6 if key == 'l2_error' else 4))
    ax.set_yscale('log'); ax.set_title(yl); ax.set_xlabel(r'iteration $t$')
    ax.set_xticks([0, 100, 1000, 10000])
    decade_ticks(ax, numticks=8 if key == 'l2_error' else 5)
low = gs[1].subgridspec(1, 3, width_ratios=[1.0, 1.0, 1.0])
for j, tau in enumerate([0.999, 0.9999]):
    sub = low[0, j].subgridspec(3, 1, hspace=0.0)
    for i, g in enumerate(G):
        ax = fig.add_subplot(sub[i]); ax.set_xlim(0, 10000)
        r = pick(g, tau)
        ax.plot(r['step'], r['subspace_dim'], '-', color=COL[g], lw=0.35, alpha=0.6)
        ax.plot(r['step'], running_median(r['subspace_dim'], 25), LS[tau], color=COL[g], lw=1.1,
                **gmark(ax, r['step'], g))
        ax.set_ylim(0, 160); ax.set_yticks([0, 100])
        ax.text(0.97, 0.90, GNAME[g], transform=ax.transAxes, ha='right', va='top', fontsize=9,
                bbox=dict(fc='white', ec='none', pad=0.6, alpha=0.85))
        ax.set_xticks([0, 5000, 10000])
        if i == 0: ax.set_title(r'$k_t$, $\tau=%g$' % tau)
        if i < 2: ax.set_xticklabels([])
        else: ax.set_xlabel(r'iteration $t$')
ax = fig.add_subplot(low[0, 2]); ax.set_xscale('log'); ax.set_xlim(1, 500)
for g in G:
    for k, tau in enumerate([0.999, 0.9999]):
        r = pick(g, tau); ranks = r.p - r['sel_idx']
        rr = np.sort(ranks); cdf = np.arange(1, rr.size + 1) / rr.size
        ax.step(rr, cdf, where='post', ls=LS[tau], color=COL[g], lw=0.9, **gmark(ax, rr, g, k, n=5))
ax.set_ylim(0, 1.02)
ax.set_title('selections with rank $\\leq j$'); ax.set_xlabel(r'eigenvalue rank $j$')
h1 = [ghandle(g) for g in G]
h2 = [Line2D([], [], color='k', ls=LS[k], lw=1.0) for k in KINDS]
bottom_legend(fig, h1 + h2, [GNAME[g] for g in G] + [LAB[k] for k in KINDS])
save(fig, OUT + '/poisson_gn.pdf')

fig, axs = plt.subplots(2, 3, figsize=(TEXTWIDTH, 3.9), sharex=True, sharey=True)
for i, tau in enumerate([0.999, 0.9999]):
    for j, g in enumerate(G):
        r = pick(g, tau); s = r['step']; nwin = 100; maxr = 500
        H = np.zeros((maxr, nwin))
        for t in range(len(s)):
            w = min(int((s[t] - 1) // 100), nwin - 1)
            rk = r.p - r.selected(t); rk = rk[rk <= maxr]
            H[rk - 1, w] += 1
        H = H / 10.0
        ax = axs[i, j]
        im = ax.pcolormesh(np.arange(nwin + 1) * 100, np.arange(1, maxr + 2), np.ma.masked_where(H == 0, H),
                           cmap='viridis', vmin=0, vmax=1, shading='flat', rasterized=True)
        ax.set_yscale('log'); ax.set_ylim(130, 1); ax.grid(False)
        ax.set_title('%s, $\\tau=%g$' % (GNAME[g], tau)); ax.set_xticks([0, 5000, 10000])
        if i == 1: ax.set_xlabel(r'iteration $t$')
        if j == 0: ax.set_ylabel('eigenvalue rank')
fig.colorbar(im, ax=axs, shrink=0.8, label='selection frequency')
save(fig, OUT + '/poisson_selection.pdf')
print('poisson done')
