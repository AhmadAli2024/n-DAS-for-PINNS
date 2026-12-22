"""Helpers to load preprocessed runs and compute statistics."""
import os, sys, json, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from paths import NPZ
EXP = {'wave': 'paper_section_sgd_wave', 'heat': 'paper_section_sgd_heat',
       'poisson': 'paper_section_gn_poisson2d', 'burgers': 'burgers'}

class Run:
    def __init__(self, exp, name):
        self.exp, self.name = exp, name
        z = np.load(os.path.join(NPZ, EXP[exp], name + '.npz'), allow_pickle=False)
        self.d = {k: z[k] for k in z.files}
        self.c = json.load(open(os.path.join(NPZ, EXP[exp], name + '.config.json')))
        self.p = {'wave': 1981, 'heat': 1981, 'poisson': 1981, 'burgers': 6391}[exp]
    def __getitem__(self, k): return self.d[k]
    @property
    def tau(self): return self.c['projection_coverage']
    @property
    def das(self): return self.c['projection'] == 'exact' and self.c['projection_role'] != 'observe'
    @property
    def observe(self): return self.c['projection_role'] == 'observe'
    @property
    def glob_(self):
        if self.c['optimizer'] == 'gauss_newton_lm': return 'LM'
        return {'none': 'fixed', 'backtracking': 'BT', 'wolfe': 'Wolfe'}[self.c['line_search']]
    @property
    def sel(self): return self.c['selection_gradient']
    def selected(self, i):
        o = self.d['sel_off']; return self.d['sel_idx'][o[i]:o[i+1]]
    def selected_eig(self, i):
        o = self.d['sel_off']; return self.d['sel_eig'][o[i]:o[i+1]]
    def label(self):
        if self.das: return f"DAS {self.glob_} {self.sel} tau={self.tau}"
        if self.observe: return f"full {self.glob_} (observe tau={self.tau})"
        return f"full {self.glob_}"

def runs(exp):
    names = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(NPZ, EXP[exp], '*.npz')))
    return [Run(exp, n) for n in names]

def first_below(r, key, thr):
    v = r[key]; s = r['step']; idx = np.where(v < thr)[0]
    return int(s[idx[0]]) if idx.size else None

def last_median(r, key, n_iter=1000):
    s = r['step']; m = s > s[-1] - n_iter
    return float(np.median(r[key][m]))

def kstats(r):
    k = r['subspace_dim']; k = k[np.isfinite(k)]
    return dict(median=float(np.median(k)), mean=float(np.mean(k)), p10=float(np.percentile(k, 10)),
                p90=float(np.percentile(k, 90)), min=float(k.min()), max=float(k.max()),
                frac_le50=float((k <= 50).mean()))

def rank_fracs(r, cuts=(45, 50, 200)):
    """rank 1 = largest eigenvalue; fraction of all selections with rank <= cut."""
    ranks = r.p - r['sel_idx']
    out = {f'le{c}': float((ranks <= c).mean()) for c in cuts}
    out['gt200'] = float((ranks > 200).mean())
    return out
