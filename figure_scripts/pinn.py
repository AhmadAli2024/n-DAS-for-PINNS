"""Numpy evaluation of the tanh MLPs and PDE residuals used in the paper."""
import numpy as np
from ptload import load_state_dict

NU = 0.01 / np.pi
ALPHA = 0.1
C = 1.0

def layers(sd):
    import re
    found = sorted((int(m.group(2)), m.group(1)) for k in sd
                   for m in [re.match(r'(.*net)\.(\d+)\.weight$', k)] if m)
    return [(sd[f'{pre}.{i}.weight'], sd[f'{pre}.{i}.bias']) for i, pre in found]

def mlp(sd, X):
    """Return N, dN/dx0, dN/dx1, d2N/dx0^2, d2N/dx1^2 at points X (n,2)."""
    L = layers(sd)
    h = X
    d = [np.tile(np.eye(2)[j], (X.shape[0], 1)) for j in range(2)]
    dd = [np.zeros_like(X) for _ in range(2)]
    for li, (W, b) in enumerate(L):
        z = h @ W.T + b
        dz = [dj @ W.T for dj in d]
        ddz = [ddj @ W.T for ddj in dd]
        if li == len(L) - 1:
            return z[:, 0], dz[0][:, 0], dz[1][:, 0], ddz[0][:, 0], ddz[1][:, 0]
        h = np.tanh(z)
        s = 1.0 - h * h
        d = [s * dzj for dzj in dz]
        dd = [s * ddzj - 2.0 * h * s * dzj * dzj for dzj, ddzj in zip(dz, ddz)]

def exact(task, x, y):
    if task == 'poisson2d':
        return np.sin(np.pi * x) * np.sin(np.pi * y)
    if task == 'heat':
        return np.sin(np.pi * x) * np.exp(-np.pi ** 2 * ALPHA * y)
    if task == 'wave':
        return np.sin(np.pi * x) * np.cos(np.pi * C * y)
    if task == 'burgers':
        return burgers_exact(x, y)
    raise ValueError(task)

def evaluate(task, sd, x, y):
    """Return u, residual at points (x, y) [y = t for time-dependent tasks]."""
    X = np.stack([x, y], axis=1)
    N, N0, N1, N00, N11 = mlp(sd, X)
    if task == 'burgers':
        g = 1.0 - x ** 2
        u = -np.sin(np.pi * x) + y * g * N
        ut = g * N + y * g * N1
        ux = -np.pi * np.cos(np.pi * x) - 2 * x * y * N + y * g * N0
        uxx = np.pi ** 2 * np.sin(np.pi * x) - 2 * y * N - 4 * x * y * N0 + y * g * N00
        return u, ut + u * ux - NU * uxx
    u = N
    if task == 'poisson2d':
        f = 2 * np.pi ** 2 * np.sin(np.pi * x) * np.sin(np.pi * y)
        return u, -(N00 + N11) - f
    if task == 'heat':
        return u, N1 - ALPHA * N00
    if task == 'wave':
        return u, N11 - C ** 2 * N00
    raise ValueError(task)

_GH = None
def burgers_exact(x, t, n=200):
    """Cole-Hopf solution of u_t + u u_x = nu u_xx, u(x,0) = -sin(pi x), via Gauss-Hermite."""
    global _GH
    if _GH is None or _GH[0].size != n:
        from scipy.special import roots_hermite
        _GH = roots_hermite(n)
    z, w = _GH
    x = np.asarray(x, float); t = np.asarray(t, float)
    out = np.empty_like(x)
    zero = t <= 0
    out[zero] = -np.sin(np.pi * x[zero])
    xs, ts = x[~zero][:, None], t[~zero][:, None]
    eta = np.sqrt(4 * NU * ts) * z[None, :]
    y = xs - eta
    expo = -np.cos(np.pi * y) / (2 * np.pi * NU)
    expo -= expo.max(axis=1, keepdims=True)
    f = np.exp(expo) * w[None, :]
    out[~zero] = -(np.sin(np.pi * y) * f).sum(1) / f.sum(1)
    return out

DOMAIN = {'poisson2d': ((0, 1), (0, 1)), 'heat': ((0, 1), (0, 1)),
          'wave': ((0, 1), (0, 1)), 'burgers': ((-1, 1), (0, 1))}
GRID = {'poisson2d': 201, 'heat': 401, 'wave': 401, 'burgers': 201}

def grid(task, n=None):
    n = n or GRID[task]
    (a, b), (c, d) = DOMAIN[task]
    xs = np.linspace(a, b, n); ys = np.linspace(c, d, n)
    Xg, Yg = np.meshgrid(xs, ys, indexing='xy')
    return xs, ys, Xg, Yg

def rel_l2(task, sd, n=None):
    xs, ys, Xg, Yg = grid(task, n)
    u, _ = evaluate(task, sd, Xg.ravel(), Yg.ravel())
    ue = exact(task, Xg.ravel(), Yg.ravel())
    return np.linalg.norm(u - ue) / np.linalg.norm(ue)
