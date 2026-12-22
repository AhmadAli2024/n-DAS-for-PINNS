"""Evaluate final models on uniform grids; cache u, residual, exact."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pinn
from ptload import load_state_dict
from runs import runs, EXP
from paths import DATA, SOL as CACHE, BURGERS_REF
TASK = {'wave': 'wave', 'heat': 'heat', 'poisson': 'poisson2d', 'burgers': 'burgers'}

def burgers_reference(X, Y, n_quad=800):
    """Cole-Hopf reference on the Burgers grid (cached; converged to ~1e-15 in n_quad)."""
    if os.path.exists(BURGERS_REF):
        ue = np.load(BURGERS_REF)
        if ue.shape == X.shape:
            return ue
    ue = np.vstack([pinn.burgers_exact(X[i], Y[i], n_quad) for i in range(X.shape[0])])
    os.makedirs(os.path.dirname(BURGERS_REF), exist_ok=True)
    np.save(BURGERS_REF, ue)
    return ue

def get(exp, r):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f'{exp}__{r.name}.npz')
    if os.path.exists(f):
        z = np.load(f); return {k: z[k] for k in z.files}
    task = TASK[exp]
    xs, ys, X, Y = pinn.grid(task)
    sd = load_state_dict(os.path.join(DATA, EXP[exp], r.name, 'model.pt'))
    u, res = pinn.evaluate(task, sd, X.ravel(), Y.ravel())
    if task == 'burgers':
        ue = burgers_reference(X, Y).ravel()
    else:
        ue = pinn.exact(task, X.ravel(), Y.ravel())
    out = dict(xs=xs, ys=ys, u=u.reshape(X.shape), res=res.reshape(X.shape), ue=ue.reshape(X.shape))
    np.savez_compressed(f, **out)
    return out

if __name__ == '__main__':
    for exp in ['wave', 'heat', 'poisson', 'burgers']:
        for r in runs(exp):
            d = get(exp, r)
            e = np.linalg.norm(d['u'] - d['ue']) / np.linalg.norm(d['ue'])
            print(exp, r.label(), 'grid relL2 %.4e' % e, flush=True)
