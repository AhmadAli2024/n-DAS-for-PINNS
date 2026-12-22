"""Draws figures/wave_spectrum.pdf and figures/burgers_solution.pdf."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import *
from runs import runs
from solutions import get
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
OUT = sys.argv[1]
W = runs('wave')
def wpick(g, kind):
    for r in W:
        if r.glob_ != g: continue
        if kind == 'full' and r.observe: return r
        if kind != 'full' and r.das and abs(r.tau - kind) < 1e-12: return r
G = ['fixed', 'BT', 'Wolfe']; K = ['full', 0.95, 0.99]
LS = {'full': '-', 0.95: ':', 0.99: '--'}
LAB = {'full': r'full space ($\kappa_2$)', 0.95: r'DAS-GD, $\tau=0.95$ ($\kappa_{\mathcal{A}}$)',
       0.99: r'DAS-GD, $\tau=0.99$ ($\kappa_{\mathcal{A}}$)'}
fig, axs = plt.subplots(2, 3, figsize=(TEXTWIDTH, 4.0), sharex=True)
for j, g in enumerate(G):
    ax = axs[0, j]; r = wpick(g, 'full'); s = r['step']
    xs_, ys_, neg_ = [], [], []
    for t in range(0, len(s), 2):
        idx = r.selected(t); ev = r.selected_eig(t)
        xs_.append(np.full(idx.size, s[t])); ys_.append(idx); neg_.append(ev < 0)
    xs_, ys_, neg_ = map(np.concatenate, (xs_, ys_, neg_))
    ax.scatter(xs_[~neg_], ys_[~neg_], s=0.15, color='#0072B2', rasterized=True, linewidths=0)
    ax.scatter(xs_[neg_], ys_[neg_], s=0.15, color='#D55E00', rasterized=True, linewidths=0)
    ax.set_ylim(-30, 2010); ax.set_yticks([0, 1000, 1980]); ax.set_title('selected indices, ' + ('BT' if g == 'BT' else GNAME[g]))
    if j == 0: ax.set_ylabel('eigenvector index')
    ax = axs[1, j]
    for k in K:
        r = wpick(g, k)
        kap = r['lam_max'] / r['lam_absmin'] if k == 'full' else r['aligned_condition']
        ax.plot(r['step'], running_median(kap, 25), LS[k], color=COL[g], lw=1.0)
    ax.set_yscale('log'); ax.set_ylim(1, 1e25); ax.set_yticks([1e0, 1e10, 1e20])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_title('condition number, ' + ('BT' if g == 'BT' else GNAME[g])); time_axis(ax)
h = [Line2D([], [], marker='o', ls='', color='#0072B2', ms=3.5), Line2D([], [], marker='o', ls='', color='#D55E00', ms=3.5)]
h += [Line2D([], [], color='k', ls=LS[k], lw=1.0) for k in K]
bottom_legend(fig, h, [r'$\lambda_i>0$', r'$\lambda_i<0$'] + [LAB[k] for k in K], columnspacing=1.2, handlelength=1.9)
save(fig, OUT + '/wave_spectrum.pdf')

B = runs('burgers')
def bp(g, kind, sel=None):
    for r in B:
        if r.glob_ != g: continue
        if kind == 'full' and not r.das: return r
        if kind != 'full' and r.das and abs(r.tau - kind) < 1e-12 and r.sel == sel: return r
panels = [(bp('LM', 'full'), 'full space,\nLM'), (bp('LM', 0.9999, 'batch'), 'batch selection,\nLM'),
          (bp('Wolfe', 0.9999, 'full'), 'full selection,\nWolfe')]
fig, axs = plt.subplots(1, 4, figsize=(TEXTWIDTH, 2.2), sharey=True)
d0 = get('burgers', panels[0][0])
im0 = axs[0].pcolormesh(d0['xs'], d0['ys'], d0['ue'], cmap='RdBu_r', vmin=-1, vmax=1, shading='auto', rasterized=True)
axs[0].set_title('reference\nsolution $u$'); axs[0].set_ylabel('$t$')
for a, (r, lab) in zip(axs[1:], panels):
    d = get('burgers', r); Z = np.maximum(np.abs(d['u'] - d['ue']), 1e-8)
    im = a.pcolormesh(d['xs'], d['ys'], Z, norm=LogNorm(vmin=1e-8, vmax=2), cmap='magma', shading='auto', rasterized=True)
    a.set_title(lab)
for a in axs:
    a.grid(False); a.set_xlabel('$x$'); a.set_xticks([-1, 0, 1]); a.set_yticks([0, 0.5, 1])
fig.colorbar(im0, ax=axs[0], shrink=0.9, pad=0.02, ticks=[-1, 0, 1])
cb = fig.colorbar(im, ax=axs[1:], shrink=0.9, pad=0.02, label=r'$|u_\theta-u|$'); cb.set_ticks([1e-8, 1e-6, 1e-4, 1e-2, 1])
save(fig, OUT + '/burgers_solution.pdf')
print('extra figures done')
