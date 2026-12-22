"""Shared matplotlib style, colours, markers, and helpers for all figures."""
import matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt
import numpy as np

TEXTWIDTH = 6.0   # JMLR text width in inches; figures are included without scaling
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm',
    'axes.formatter.use_mathtext': True, 'axes.unicode_minus': True,
    'font.size': 9.5, 'axes.labelsize': 9.5, 'axes.titlesize': 9.5,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9.25,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
    'lines.linewidth': 1.0, 'legend.frameon': False, 'legend.handlelength': 2.2,
    'axes.grid': True, 'grid.linewidth': 0.3, 'grid.alpha': 0.5,
    'pdf.fonttype': 42, 'savefig.dpi': 300,
    'figure.constrained_layout.use': True,
})
COL = {'fixed': '#7F7F7F', 'BT': '#0072B2', 'Wolfe': '#D55E00', 'LM': '#009E73'}
GNAME = {'fixed': 'fixed step', 'BT': 'backtracking', 'Wolfe': 'Wolfe', 'LM': 'LM'}
MK = {'fixed': 'o', 'BT': 's', 'Wolfe': '^', 'LM': 'D'}
MS = {'fixed': 3.4, 'BT': 3.1, 'Wolfe': 3.8, 'LM': 3.0}

def gmark(ax, x, g, k=0, n=6):
    """Line properties that put n hollow markers of globalization g on a curve with
    abscissae x, evenly spaced in the axis' current x-scale (set it first). k staggers
    the markers of curves that share a panel."""
    tr = ax.xaxis.get_transform()
    xs = tr.transform(np.asarray(x, float))
    lo, hi = tr.transform(np.asarray(ax.get_xlim(), float))
    frac = ((3 * list(MK).index(g) + k) % 9 + 0.5) / 9
    targets = lo + (hi - lo) * (np.arange(n) + frac) / n
    idx = np.unique(np.abs(xs[None, :] - targets[:, None]).argmin(axis=1))
    return dict(marker=MK[g], markevery=[int(i) for i in idx], ms=MS[g],
                mfc='white', mew=0.7)

def ghandle(g, lw=1.2):
    """Legend handle for globalization g (colour and marker)."""
    from matplotlib.lines import Line2D
    return Line2D([], [], color=COL[g], lw=lw, marker=MK[g], ms=MS[g] + 0.6, mfc='white', mew=0.7)

def running_median(y, w):
    y = np.asarray(y, float); out = np.empty_like(y); h = w // 2
    for i in range(y.size):
        out[i] = np.nanmedian(y[max(0, i - h): i + h + 1])
    return out

def save(fig, path):
    fig.savefig(path)
    plt.close(fig)

def plain_log_ticks(ax, ticks, axis='y'):
    from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
    lab = [('%g' % t) for t in ticks]
    a = ax.yaxis if axis == 'y' else ax.xaxis
    a.set_major_locator(FixedLocator(ticks)); a.set_major_formatter(FixedFormatter(lab))
    a.set_minor_locator(NullLocator())

def decade_ticks(ax, axis='y', numticks=4):
    from matplotlib.ticker import LogLocator, NullFormatter
    a = ax.yaxis if axis == 'y' else ax.xaxis
    a.set_major_locator(LogLocator(base=10, numticks=numticks))
    a.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=12))
    a.set_minor_formatter(NullFormatter())

LP = {2: r'$L^{\!2}$', 1: r'$L^{\!1}$', 'inf': r'$L^{\!\infty}$'}   # \! closes the gap that mathtext leaves after L
ERR = 'relative ' + LP[2] + ' error'

def lead_row(fig, gs_row):
    """First row of a trajectory figure: the relative L2 error in a panel twice as wide as the
    two loss panels, because the error is the measure of quality and the losses are diagnostics."""
    sub = gs_row.subgridspec(1, 3, width_ratios=[2.0, 1.0, 1.0])
    return [fig.add_subplot(sub[0, j]) for j in range(3)]

def bottom_legend(fig, handles, labels, ncol=3, **kw):
    """Legend below all panels, without the padding that constrained layout would add."""
    kw = dict(dict(columnspacing=1.6, handlelength=2.2, borderaxespad=0.0, borderpad=0.1, labelspacing=0.3), **kw)
    return fig.legend(handles, labels, loc='outside lower center', ncol=ncol, **kw)

def time_axis(ax, label=True):
    ax.set_xlim(0, 10000); ax.set_xticks([0, 5000, 10000])
    if label: ax.set_xlabel(r'iteration $t$')
