"""Print the LaTeX rows of the result tables (Tables 2-6 and the savings tables of the appendix)
from the converted run logs and the saved final parameters.

Usage: DAS_DATA=... DAS_WORK=... python tables.py     (make_figures.py sets both variables)

Relative L2, Linf and L1 errors come from the final parameters on the grids of the paper. For the
mini-batch runs the relative L2 error and the losses are medians over the last 1000 iterations.
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from runs import runs, first_below, last_median, kstats
from solutions import get
ORDER = {'fixed': 0, 'BT': 1, 'Wolfe': 2, 'LM': 3}

def norms(exp, r, band=None):
    d = get(exp, r); e, u = d['u'] - d['ue'], d['ue']
    if band is not None:
        m = np.abs(d['xs']) > band + 1e-9; e, u = e[:, m], u[:, m]
    return np.linalg.norm(e) / np.linalg.norm(u), np.abs(e).max() / np.abs(u).max(), np.abs(e).sum() / np.abs(u).sum()

def sci(v, d=1):
    m, x = ('%.*e' % (d, v)).split('e'); return r'$%s\times10^{%d}$' % (m, int(x))
def sig(v, n=3):
    k = n - 1 - int(np.floor(np.log10(abs(v)))); s = '%.*f' % (max(k, 0), v)
    return s
def dims(r):
    if not r.das: return '--- & ---'
    k = kstats(r); return '%s & %s' % (('%.0f' % np.floor(k['median'] + 0.5)), '%.1f' % k['mean'] if k['mean'] < 100 else '%.0f' % k['mean'])
def groups(exp, by_selection):
    R = runs(exp); out = [('full', [r for r in R if not r.das])]
    keys = sorted({(r.sel if by_selection else '', r.tau) for r in R if r.das})
    out += [(k, [r for r in R if r.das and ((r.sel if by_selection else ''), r.tau) == k]) for k in keys]
    return [(k, sorted(v, key=lambda r: ORDER[r.glob_])) for k, v in out]
def reached(r, thr):
    v = first_below(r, 'l2_error', thr); return '---' if v is None else str(v)

print('% wave-1D: k_t median, mean | L2, Linf, L1 | iterations to L2 < 0.2 | training, test loss')
for k, R in groups('wave', False):
    print('%', k)
    for r in R:
        e = norms('wave', r)
        print(r'\quad %s & %s & %s & %s & %s & %s & %s & %s \\' % (r.glob_, dims(r), *(sig(v) for v in e), reached(r, 0.2),
              sci(r['full_loss'][-1]), sci(r['test_loss'][-1])))
print('\n% Poisson-2D: errors in units of 1e-6 | iterations to L2 < 1e-5')
for k, R in groups('poisson', False):
    print('%', k)
    for r in R:
        e = norms('poisson', r)
        print(r'\quad %s & %s & %s & %s & %s & %s & %s & %s \\' % (r.glob_, dims(r), *(sig(1e6 * v) for v in e), reached(r, 1e-5),
              sci(r['full_loss'][-1]), sci(r['test_loss'][-1])))
print('\n% heat-1D: L2 median of the last 1000 iterations, Linf and L1 of the final parameters | iterations to L2 < 0.05')
for k, R in groups('heat', True):
    print('%', k)
    for r in R:
        e = norms('heat', r)
        print(r'\quad %s & %s & %s & %s & %s & %s & %s & %s \\' % (r.glob_, dims(r), sig(last_median(r, 'l2_error')), sig(e[1]), sig(e[2]),
              reached(r, 0.05), sci(last_median(r, 'full_loss')), sci(last_median(r, 'test_loss'))))
print('\n% Burgers-1D: L2 median, Linf, L1 final | L2 for |x| > 0.1 (final parameters)')
for k, R in groups('burgers', True):
    print('%', k)
    for r in R:
        e = norms('burgers', r); o = norms('burgers', r, 0.1)
        print(r'\quad %s & %s & %s & %s & %s & %s & %s & %s \\' % (r.glob_, dims(r), sig(last_median(r, 'l2_error')), sig(e[1]), sig(e[2]), sci(o[0]),
              sci(last_median(r, 'full_loss')), sci(last_median(r, 'test_loss'))))
print('\n% reductions relative to a p x p Gauss-Newton matrix: p^2/mean(k^2), p^3/mean(k^3); solve work to L2 < 1e-5')
for name, R in (('Poisson-2D', [r for r in runs('poisson') if r.das]),
                ('Burgers, batch', [r for r in runs('burgers') if r.das and r.sel == 'batch']),
                ('Burgers, full', [r for r in runs('burgers') if r.das and r.sel == 'full'])):
    k = [r['subspace_dim'] for r in R]; p = R[0].p
    a = [p**2 / np.mean(x**2) for x in k]; b = [p**3 / np.mean(x**3) for x in k]; m = [x.mean() for x in k]
    print('%s & %.0f--%.0f & %s--%s & %s--%s \\\\' % (name, min(m), max(m), sci(min(a)), sci(max(a)), sci(min(b)), sci(max(b))))
F = {r.glob_: r for r in runs('poisson') if not r.das}; q = []; it = []
for r in runs('poisson'):
    if r.das:
        f = F[r.glob_]; T, S = first_below(r, 'l2_error', 1e-5), first_below(f, 'l2_error', 1e-5)
        q.append(S * r.p**3 / (10 * np.sum(r['subspace_dim'][r['step'] <= T]**3))); it.append(T / S)
print('%% Poisson-2D solve work to L2 < 1e-5: %s--%s times smaller, %.0f--%.0f times more iterations' % (sci(min(q)), sci(max(q)), min(it), max(it)))
