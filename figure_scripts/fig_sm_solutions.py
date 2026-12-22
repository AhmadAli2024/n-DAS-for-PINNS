"""Draws the appendix figures: solution errors, residuals, time profiles, snapshots, condition numbers.

usage: fig_sm_solutions.py OUT [galleries]   (the error and residual maps of the wave, heat and Poisson
runs and the Burgers residual maps are drawn only with the second argument)"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import *
from runs import runs
from solutions import get
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
OUT = sys.argv[1]; GALLERIES = len(sys.argv) > 2 and sys.argv[2] == 'galleries'

def field_grid(exp, rows, cols, picker, rowlab, collab, qty, fname, vmin, vmax, xlabel, ylabel, height=4.45):
    fig, axs = plt.subplots(len(rows), len(cols), figsize=(TEXTWIDTH, height), sharex=True, sharey=True)
    for i, rk in enumerate(rows):
        for j, ck in enumerate(cols):
            r = picker(rk, ck); d = get(exp, r)
            Z = np.abs(d['u'] - d['ue']) if qty == 'err' else np.abs(d['res'])
            ax = axs[i, j]
            im = ax.pcolormesh(d['xs'], d['ys'], np.maximum(Z, vmin), norm=LogNorm(vmin=vmin, vmax=vmax), cmap='magma',
                               shading='auto', rasterized=True)
            ax.grid(False); ax.set_yticks([0, 0.5, 1])
            if i == 0: ax.set_title(collab[ck])
            if i == len(rows) - 1: ax.set_xlabel(xlabel)
            if j == 0: ax.set_ylabel(rowlab[rk] + '\n' + ylabel)
    fig.colorbar(im, ax=axs, shrink=0.85, label=r'$|u_\theta-u|$' if qty == 'err' else r'$|\mathcal{R}[u_\theta]|$')
    save(fig, OUT + '/' + fname)

W = runs('wave')
def wpick(g, kind):
    for r in W:
        if r.glob_ != g: continue
        if kind == 'full' and r.observe: return r
        if kind != 'full' and r.das and abs(r.tau - kind) < 1e-12: return r
WG = ['fixed', 'BT', 'Wolfe']; WK = ['full', 0.95, 0.99]
WL = {'full': 'full space', 0.95: r'DAS, $\tau=0.95$', 0.99: r'DAS, $\tau=0.99$'}
RL = {g: GNAME[g] for g in WG}
WLS = {'full': '-', 0.95: ':', 0.99: '--'}

def time_profiles(exp, picker, Gs, K, LS, LAB, fname, height=2.25):
    fig, axs = plt.subplots(1, 3, figsize=(TEXTWIDTH, height))
    for g in Gs:
        for k in K:
            d = get(exp, picker(g, k)); e = d['u'] - d['ue']
            axs[0].plot(d['ys'], np.sqrt(np.mean(e ** 2, axis=1)), LS[k], color=COL[g], lw=1.0)
            axs[1].plot(d['ys'], np.abs(e).max(axis=1), LS[k], color=COL[g], lw=1.0)
            axs[2].plot(d['ys'], np.sqrt(np.mean(d['res'] ** 2, axis=1)), LS[k], color=COL[g], lw=1.0)
    for ax, t in zip(axs, ['RMS error over $x$', 'max error over $x$', 'RMS residual over $x$']):
        ax.set_yscale('log'); ax.set_title(t); ax.set_xlabel('$t$'); decade_ticks(ax); ax.set_xlim(0, 1)
    h1 = [Line2D([], [], color=COL[g], lw=1.4) for g in Gs]
    h2 = [Line2D([], [], color='k', ls=LS[k], lw=1.0) for k in K]
    bottom_legend(fig, h1 + h2, [GNAME[g] for g in Gs] + [LAB[k] for k in K])
    save(fig, OUT + '/' + fname)
time_profiles('wave', wpick, WG, WK, WLS, WL, 'wave_error_vs_t.pdf')

def snapshots(exp, picker, g, K, LS, LAB, times, fname):
    fig, axs = plt.subplots(1, len(times), figsize=(TEXTWIDTH, 1.65), sharey=True)
    for a, tk in zip(axs, times):
        d0 = get(exp, picker(g, K[0])); it = np.argmin(np.abs(d0['ys'] - tk))
        a.plot(d0['xs'], d0['ue'][it], color='k', lw=1.8, alpha=0.35)
        for k in K:
            d = get(exp, picker(g, k)); a.plot(d['xs'], d['u'][it], LS[k], color=COL[g], lw=1.0)
        a.set_title('$t=%.2f$' % d0['ys'][it]); a.set_xlabel('$x$'); a.set_xticks([0, 1])
    h = [Line2D([], [], color='k', lw=1.8, alpha=0.35)] + [Line2D([], [], color=COL[g], ls=LS[k]) for k in K]
    bottom_legend(fig, h, ['exact'] + [LAB[k] for k in K], ncol=4)
    save(fig, OUT + '/' + fname)
snapshots('wave', wpick, 'Wolfe', WK, WLS, WL, [0, 0.25, 0.5, 0.75, 1.0], 'wave_snapshots.pdf')

Hh = runs('heat')
def hpick(g, kind):
    for r in Hh:
        if r.glob_ != g: continue
        if kind == 'full' and r.observe: return r
        if kind == 'batch' and r.das and r.sel == 'batch': return r
        if kind == 'fullsel' and r.das and r.sel == 'full': return r
HK = ['full', 'batch', 'fullsel']; HL = {'full': 'full-space SGD', 'batch': 'batch selection', 'fullsel': 'full selection'}
HLS = {'full': '-', 'batch': '--', 'fullsel': ':'}
time_profiles('heat', hpick, WG, HK, HLS, HL, 'heat_error_vs_t.pdf')
snapshots('heat', hpick, 'BT', HK, HLS, HL, [0, 0.25, 0.5, 0.75, 1.0], 'heat_snapshots.pdf')

P = runs('poisson')
def ppick(kind, g):
    for r in P:
        if r.glob_ != g: continue
        if kind == 'full' and not r.das: return r
        if kind != 'full' and r.das and abs(r.tau - kind) < 1e-12: return r
PK = ['full', 0.999, 0.9999]; PG = ['BT', 'Wolfe', 'LM']
PRL = {'full': 'full space', 0.999: r'DAS, $\tau=0.999$', 0.9999: r'DAS, $\tau=0.9999$'}
PCL = {g: GNAME[g] for g in PG}
B = runs('burgers')
BK = ['full', ('batch', 0.999), ('batch', 0.9999), ('full', 0.999), ('full', 0.9999)]
BRL = {k: 'full space' if k == 'full' else k[0] + ' sel.,\n' + r'$\tau=%g$' % k[1] for k in BK}
def bpick(kind, g):
    for r in B:
        if r.glob_ != g: continue
        if kind == 'full' and not r.das: return r
        if kind != 'full' and r.das and r.sel == kind[0] and abs(r.tau - kind[1]) < 1e-12: return r
field_grid('burgers', BK, PG, bpick, BRL, PCL, 'err', 'burgers_errors.pdf', 1e-8, 2, '$x$', '$t$', 6.6)
if GALLERIES:
    field_grid('wave', WG, WK, wpick, RL, WL, 'err', 'wave_errors.pdf', 1e-5, 2, '$x$', '$t$')
    field_grid('wave', WG, WK, wpick, RL, WL, 'res', 'wave_residuals.pdf', 1e-4, 5, '$x$', '$t$')
    field_grid('heat', WG, HK, hpick, RL, HL, 'err', 'heat_errors.pdf', 1e-5, 0.3, '$x$', '$t$')
    field_grid('heat', WG, HK, hpick, RL, HL, 'res', 'heat_residuals.pdf', 1e-4, 2, '$x$', '$t$')
    field_grid('poisson', PK, PG, ppick, PRL, PCL, 'err', 'poisson_errors.pdf', 1e-10, 1e-5, '$x$', '$y$')
    field_grid('poisson', PK, PG, ppick, PRL, PCL, 'res', 'poisson_residuals.pdf', 1e-7, 1e-2, '$x$', '$y$')
    field_grid('burgers', BK, PG, bpick, BRL, PCL, 'res', 'burgers_residuals.pdf', 1e-6, 1e2, '$x$', '$t$', 6.6)
print('solution figures done')

def kappa(r, full):
    return r['lam_max'] / r['lam_absmin'] if full else r['aligned_condition']
fig, axs = plt.subplots(2, 3, figsize=(TEXTWIDTH, 3.55), sharex=True, sharey=True)
rows = [('wave-1D', wpick, WK, WLS, {'full': r'full ($\kappa_2$)', 0.95: r'$\tau=0.95$ ($\kappa_{\mathcal{A}}$)', 0.99: r'$\tau=0.99$ ($\kappa_{\mathcal{A}}$)'}),
        ('heat-1D', hpick, HK, HLS, {'full': r'full ($\kappa_2$)', 'batch': r'batch sel. ($\kappa_{\mathcal{A}}$)', 'fullsel': r'full sel. ($\kappa_{\mathcal{A}}$)'})]
for i, (name, pick, KS, LSS, LABS) in enumerate(rows):
    for j, g in enumerate(WG):
        a = axs[i, j]
        for k in KS:
            r = pick(g, k)
            a.plot(r['step'], running_median(kappa(r, k == 'full'), 25), LSS[k], color=COL[g], lw=1.0, label=LABS[k])
        a.set_yscale('log'); a.set_ylim(1, 1e25); a.set_yticks([1e0, 1e5, 1e10, 1e15, 1e20, 1e25])
        a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        a.set_title(name + ', ' + GNAME[g]); time_axis(a, label=i == 1)
    axs[i, 0].set_ylabel('condition number')
    axs[i, 0].legend(loc='center left', bbox_to_anchor=(0.0, 0.55), fontsize=9, frameon=False, handlelength=1.8, labelspacing=0.2, borderaxespad=0.1)
save(fig, OUT + '/kappa_first_order.pdf')
print('condition numbers done')
