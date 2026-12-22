"""Convert one parsed run.json into a compact .npz and its config .json."""
import os, json
import numpy as np

SCALARS = ['step','loss','full_loss','test_loss','l2_error','residual','boundary','initial','step_size',
           'subspace_dim','aligned_condition','top_alignment','full_top_alignment','grad_cosine',
           'proj_grad_cosine','curvature_ratio','seconds']

def convert(d, exp, name, out):
    dst = os.path.join(out, exp); os.makedirs(dst, exist_ok=True)
    c = d['config']; h = d['history']
    arr = {}
    for k in SCALARS:
        arr[k] = np.array([np.nan if (e.get(k) is None or isinstance(e.get(k), (list, dict, str))) else float(e[k]) for e in h])
    arr['phase'] = np.array([str(e.get('phase')) for e in h])
    sel_idx, sel_en, sel_eig, offs = [], [], [], [0]
    cap, nnz, npos, lmax, topk_en, topk_en_abs = [], [], [], [], [], []
    lmin_abs, lmin = [], []
    for e in h:
        ev = np.asarray(e.get('eigenvalues') or [], float)
        si = np.asarray(e.get('selected_indices') or [], int)
        se = np.asarray(e.get('selected_energies') or [], float)
        pe = np.asarray(e.get('pool_energies') or [], float)
        sel_idx.append(si); sel_en.append(se)
        sel_eig.append(ev[si] if ev.size and si.size else np.zeros(si.size))
        offs.append(offs[-1] + si.size)
        cap.append(se.sum() if se.size else np.nan)
        nnz.append(int(np.count_nonzero(ev)) if ev.size else -1)
        npos.append(int((ev > 0).sum()) if ev.size else -1)
        lmax.append(float(np.abs(ev).max()) if ev.size else np.nan)
        lmin_abs.append(float(np.abs(ev).min()) if ev.size else np.nan)
        lmin.append(float(ev.min()) if ev.size else np.nan)
        k = si.size
        if pe.size and ev.size and k:
            order = np.argsort(ev)
            topk_en.append(float(pe[order[-k:]].sum()))
            order_abs = np.argsort(np.abs(ev))
            topk_en_abs.append(float(pe[order_abs[-k:]].sum()))
        else:
            topk_en.append(np.nan); topk_en_abs.append(np.nan)
    arr.update(sel_idx=np.concatenate(sel_idx) if sel_idx else np.zeros(0, int),
               sel_en=np.concatenate(sel_en) if sel_en else np.zeros(0),
               sel_eig=np.concatenate(sel_eig) if sel_eig else np.zeros(0),
               sel_off=np.array(offs), captured=np.array(cap), n_nonzero=np.array(nnz),
               n_pos=np.array(npos), lam_max=np.array(lmax), topk_energy=np.array(topk_en),
               topk_energy_abs=np.array(topk_en_abs), lam_absmin=np.array(lmin_abs),
               lam_min=np.array(lmin))
    np.savez_compressed(os.path.join(dst, name + '.npz'), **arr)
    json.dump(c, open(os.path.join(dst, name + '.config.json'), 'w'), indent=1)
    p = len(h[0].get('eigenvalues') or []) if h else 0
    return len(h), p
