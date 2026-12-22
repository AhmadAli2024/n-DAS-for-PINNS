"""Draws figures/burgers_gn.pdf and figures/burgers_selection.pdf: Burgers-1D, Gauss-Newton."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import *
from runs import runs
from matplotlib.lines import Line2D
OUT = sys.argv[1]
R = runs('burgers')
G = ['BT', 'Wolfe', 'LM']
KINDS = ['full', 0.999, 0.9999]
LS = {'full': '-', 0.999: ':', 0.9999: '--'}
LAB = {'full': 'full space', 0.999: r'DAS-GN, $\tau=0.999$', 0.9999: r'DAS-GN, $\tau=0.9999$'}
def pick(g, kind, sel=None):
    for r in R:
        if r.glob_ != g: continue
        if kind == 'full' and not r.das: return r
        if kind != 'full' and r.das and abs(r.tau - kind) < 1e-12 and r.sel == sel: return r

ROWS = [('l2_error', ERR), ('full_loss', 'training loss'), ('subspace_dim', r'$k_t$')]
fig, axs = plt.subplots(3, 2, figsize=(TEXTWIDTH, 5.3), height_ratios=[1.45, 1.0, 1.0], sharex=True)
for jc, sel in enumerate(['batch', 'full']):
    for ir, (key, yl) in enumerate(ROWS):
        ax = axs[ir, jc]; ax.set_xlim(0, 10000)
        for g in G:
            for k, kind in enumerate(KINDS):
                if key == 'subspace_dim' and kind == 'full': continue
                r = pick(g, kind, sel)
                ax.plot(r['step'], running_median(r[key], 25), LS[kind], color=COL[g],
                        lw=1.1 if key == 'l2_error' else 0.9, **gmark(ax, r['step'], g, k))
        if key == 'l2_error':
            ax.set_yscale('log'); ax.set_ylim(0.02, 0.5); plain_log_ticks(ax, [0.02, 0.05, 0.1, 0.2, 0.4])
        elif key == 'full_loss':
            ax.set_yscale('log'); decade_ticks(ax, numticks=6)
        else:
            ax.set_ylim(0, 340 if sel == 'full' else 40)
        ax.set_title('%s, %s selection' % (yl, sel)); time_axis(ax, label=ir == 2)
axs[0, 0].sharey(axs[0, 1]); axs[1, 0].sharey(axs[1, 1])
h1 = [ghandle(g) for g in G]
h2 = [Line2D([], [], color='k', ls=LS[k], lw=1.0) for k in KINDS]
bottom_legend(fig, h1 + h2, [GNAME[g] for g in G] + [LAB[k] for k in KINDS])
save(fig, OUT + '/burgers_gn.pdf')

fig, axs = plt.subplots(4, 3, figsize=(TEXTWIDTH, 7.0), sharex=True, sharey=True)
row = 0
for sel in ['batch', 'full']:
    for tau in [0.999, 0.9999]:
        for j, g in enumerate(G):
            r = pick(g, tau, sel); s = r['step']; nwin = 100; maxr = 750
            H = np.zeros((maxr, nwin))
            for t in range(len(s)):
                w = min(int((s[t] - 1) // 100), nwin - 1)
                rk = r.p - r.selected(t); rk = rk[(rk >= 1) & (rk <= maxr)]
                H[rk - 1, w] += 1
            H /= 10.0
            ax = axs[row, j]
            im = ax.pcolormesh(np.arange(nwin + 1) * 100, np.arange(1, maxr + 2), np.ma.masked_where(H == 0, H),
                               cmap='viridis', vmin=0, vmax=1, shading='flat', rasterized=True)
            ax.set_yscale('log'); ax.set_ylim(750, 1); ax.grid(False)
            ax.set_title('%s, %s, $\\tau=%g$' % ({'BT': 'BT', 'Wolfe': 'Wolfe', 'LM': 'LM'}[g], sel, tau))
            ax.set_xticks([0, 5000, 10000])
            if row == 3: ax.set_xlabel(r'iteration $t$')
            if j == 0: ax.set_ylabel('rank')
        row += 1
fig.colorbar(im, ax=axs, shrink=0.6, label='selection frequency')
save(fig, OUT + '/burgers_selection.pdf')
print('burgers done')
