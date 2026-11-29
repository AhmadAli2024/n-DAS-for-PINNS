#!/usr/bin/env python3
"""Browse and compare training runs: a local web app (default) or a terminal prompt
(--cli) that plots the metrics logged in run.json files and, in the Solution view,
evaluates the saved models against the exact solutions (error norms, PDE residuals,
error versus time) and exports camera-ready figures.

    python plot.py [ROOT] [--cli] [--port N] [--no-tex] [--hard RUN[=MODE]]
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import webbrowser
import zipfile
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shutil import which

try:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cycler import cycler
except ImportError as exc:
    sys.exit(f"Missing dependency ({exc}). Install with:  pip install matplotlib")

VIEWER = os.environ.get("PLOT_VIEWER", "see")


TEXT_W = 6.0
WIDE_W = 4.8
HALF_W = 2.9
ASPECT = 0.62

FONT_PT = 10.0
TICK_PT = 9.0
LEGEND_PT = 9.0
MIN_PT = 8.0

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
             "#E69F00", "#56B4E9", "#F0E442", "#000000"]

USE_TEX = False
TEXT_FONT = ""

_TEX_SPECIALS = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                 "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
                 "^": r"\textasciicircum{}", "\\": r"\textbackslash{}"}


def tex(s) -> str:
    s = str(s)
    if USE_TEX:
        return "".join(_TEX_SPECIALS.get(c, c) for c in s)
    return s.replace("$", r"\$")


def mdash() -> str:
    if USE_TEX:
        return "---"
    return "--" if TEXT_FONT == "cmr10" else "—"


def _probe_usetex() -> bool:
    fig = None
    try:
        fig = plt.figure(figsize=(0.7, 0.35))
        fig.text(0.5, 0.5, r"$10^{-3}$ a\_b")
        fig.savefig(io.BytesIO(), format="png", dpi=50)
        fig.savefig(io.BytesIO(), format="pdf")
        return True
    except Exception:
        return False
    finally:
        if fig is not None:
            plt.close(fig)


def _kpsewhich(name: str):
    if not which("kpsewhich"):
        return None
    try:
        out = subprocess.run(["kpsewhich", name], capture_output=True, text=True,
                             timeout=30)
    except Exception:
        return None
    p = out.stdout.strip()
    return p if p and Path(p).exists() else None


def _register_latin_modern() -> None:
    from matplotlib import font_manager
    fm = font_manager.fontManager
    if any(f.name == "Latin Modern Roman" for f in fm.ttflist):
        return
    for f in ("lmroman10-regular.otf", "lmroman10-bold.otf",
              "lmroman10-italic.otf", "lmroman10-bolditalic.otf"):
        p = _kpsewhich(f)
        if p:
            try:
                fm.addfont(p)
            except Exception:
                pass


def _pick_text_font() -> str:
    from matplotlib import font_manager
    _register_latin_modern()
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Latin Modern Roman", "CMU Serif", "cmr10"):
        if cand in names:
            return cand
    return "DejaVu Serif"


def setup_style(want_tex: bool = True) -> None:
    global USE_TEX, TEXT_FONT
    text_font = _pick_text_font()
    if which("latex") and not _kpsewhich("courier.sty") and _kpsewhich("type1ec.sty"):
        mono = ["Computer Modern Typewriter"]
    else:
        mono = ["Courier"]
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [text_font, "Latin Modern Roman", "CMU Serif", "cmr10",
                       "DejaVu Serif"],
        "font.sans-serif": ["Latin Modern Sans", "cmss10", "DejaVu Sans"],
        "font.monospace": mono,
        "mathtext.fontset": "cm",
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
        "font.size": FONT_PT,
        "axes.titlesize": FONT_PT,
        "axes.labelsize": FONT_PT,
        "xtick.labelsize": TICK_PT,
        "ytick.labelsize": TICK_PT,
        "figure.titlesize": FONT_PT + 1,
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": text_font != "cmr10",
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.3,
        "lines.markersize": 3.0,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 3.2, "ytick.major.size": 3.2,
        "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.fontsize": LEGEND_PT,
        "legend.handlelength": 1.6,
        "legend.handletextpad": 0.5,
        "legend.labelspacing": 0.35,
        "legend.borderaxespad": 0.3,
        "legend.columnspacing": 1.0,
        "axes.prop_cycle": cycler(color=OKABE_ITO),
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    USE_TEX = False
    reason = "disabled with --no-tex"
    if want_tex:
        if which("latex") and which("dvipng"):
            plt.rcParams["text.usetex"] = True
            if _probe_usetex():
                USE_TEX = True
            else:
                plt.rcParams["text.usetex"] = False
                reason = ("latex found but a probe render failed -- a TeX Live "
                          "with type1cm/geometry/underscore/amsmath and the "
                          "Computer Modern Type 1 fonts is needed")
        else:
            missing = [t for t in ("latex", "dvipng") if not which(t)]
            reason = f"{' and '.join(missing)} not on PATH"
    TEXT_FONT = "Computer Modern (LaTeX)" if USE_TEX else text_font
    if USE_TEX:
        print("Figure text: genuine LaTeX, Computer Modern -- the JMLR paper font.")
    else:
        print(f"Figure text: {text_font} with Computer Modern mathtext, a LaTeX "
              f"look-alike ({reason}).")
        if want_tex:
            print("  install a LaTeX toolchain with dvipng (e.g. texlive + dvipng) "
                  "for genuine LaTeX text in the figures.")


class Run:
    def __init__(self, path: Path, data: dict, root: Path):
        self.path = path
        self.rel = path.relative_to(root)
        self.config: dict = data.get("config") or {}
        self.history: list = data.get("history") or []
        self.name = str(self.config.get("run_name") or self.rel.with_suffix(""))
        self.label = self.name
        secs = [h.get("seconds") if isinstance(h.get("seconds"), (int, float)) else 0.0
                for h in self.history]
        self.cumtime = np.cumsum(secs) if secs else np.array([])

    def metric_types(self) -> dict:
        types: dict = {}
        for h in self.history:
            for k, v in h.items():
                if k == "step":
                    continue
                if isinstance(v, list):
                    types[k] = "list"
                elif isinstance(v, (int, float)) and not isinstance(v, bool):
                    types.setdefault(k, "scalar")
        return types

    def _x(self, i: int, h: dict, axis: str) -> float:
        if axis == "time":
            return float(self.cumtime[i])
        s = h.get("step")
        if isinstance(s, (int, float)) and not isinstance(s, bool):
            return float(s)
        return float(i)

    def scalar_series(self, key: str, axis: str = "step"):
        xs, ys = [], []
        for i, h in enumerate(self.history):
            v = h.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                xs.append(self._x(i, h, axis))
                ys.append(float(v))
        return np.asarray(xs), np.asarray(ys)

    def list_series(self, key: str, axis: str = "step"):
        xs, rows = [], []
        for i, h in enumerate(self.history):
            v = h.get(key)
            if isinstance(v, list) and v:
                xs.append(self._x(i, h, axis))
                rows.append([float(u) if isinstance(u, (int, float)) and not isinstance(u, bool)
                             else np.nan for u in v])
        if not rows:
            return np.asarray([]), np.empty((0, 0))
        width = max(len(r) for r in rows)
        arr = np.full((len(rows), width), np.nan)
        for i, r in enumerate(rows):
            arr[i, :len(r)] = r
        return np.asarray(xs), arr


def scan(root: Path) -> list:
    runs = []
    for p in sorted(root.rglob("*.json")):
        try:
            data = json.loads(p.read_text())
        except Exception:
            continue
        if isinstance(data, dict) and isinstance(data.get("history"), list) and data["history"]:
            runs.append(Run(p, data, root))
    dupes = {n for n, c in Counter(r.name for r in runs).items() if c > 1}
    for r in runs:
        if r.name in dupes:
            r.label = f"{r.name} [{r.rel}]"
    return runs


def ask(prompt: str, default: str = "") -> str:
    try:
        t = input(prompt).strip()
    except EOFError:
        raise SystemExit
    return t or default


def parse_selection(text: str, n: int):
    text = text.strip().lower()
    if text in ("a", "all", "*"):
        return list(range(n))
    out = set()
    try:
        for part in text.replace(" ", "").split(","):
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                out.update(range(int(a) - 1, int(b)))
            else:
                out.add(int(part) - 1)
    except ValueError:
        return None
    picked = sorted(i for i in out if 0 <= i < n)
    return picked or None


def xlabel_for(axis: str) -> str:
    return "step" if axis == "step" else "wall-clock time (s)"


def apply_scale(ax, scale: str):
    if scale == "log":
        ax.set_yscale("log")
    elif scale == "symlog":
        ax.set_yscale("symlog", linthresh=1e-8)
    else:
        ax.set_yscale("linear")


def linestyle_for(run) -> str:
    if "proj" in run.name.lower():
        return ":"
    elif "sto" in run.name.lower():
        return "--"
    return "-"


def _sampled(cmap, n=8, hi=0.92):
    from matplotlib.colors import to_hex
    return [to_hex(c) for c in plt.get_cmap(cmap)(np.linspace(0.0, hi, n))]


PALETTES = {
    "okabe-ito": OKABE_ITO,
    "tab10": ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
              "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"],
    "petroff": ["#3f90da", "#ffa90e", "#bd1f01", "#94a4a2", "#832db6",
                "#a96b59", "#e76300", "#b9ac70", "#717581", "#92dadd"],
    "viridis": _sampled("viridis"),
    "plasma": _sampled("plasma"),
    "grays": ["#000000", "#6e6e6e", "#a8a8a8", "#3a3a3a", "#8c8c8c", "#c4c4c4"],
}
LINESTYLES = {"solid": "-", "dashed": "--", "dotted": ":", "dashdot": "-."}
MARKERS = ("o", "s", "^", "v", "D", "x", "+", "*", ".")
FIELD_CMAPS = ("auto", "RdBu_r", "coolwarm", "seismic", "viridis", "plasma", "cividis", "gray")
ERR_CMAPS = ("magma", "inferno", "viridis", "hot", "gray_r")

VIEW = {"cmap_field": "auto", "cmap_err": "magma", "styles": {}}


def begin_build(spec: dict):
    from matplotlib.colors import is_color_like
    pal = PALETTES.get(str(spec.get("palette") or "okabe-ito"), OKABE_ITO)
    plt.rcParams["axes.prop_cycle"] = cycler(color=pal)
    cf = str(spec.get("cmap_field") or "auto")
    ce = str(spec.get("cmap_err") or "magma")
    VIEW["cmap_field"] = cf if (cf == "auto" or cf in plt.colormaps) else "auto"
    VIEW["cmap_err"] = ce if ce in plt.colormaps else "magma"
    styles = spec.get("styles") if isinstance(spec.get("styles"), dict) else {}
    clean = {}
    for rid, st in styles.items():
        if not isinstance(st, dict):
            continue
        s = {}
        if st.get("color") and is_color_like(st["color"]):
            s["color"] = str(st["color"])
        if st.get("ls") in LINESTYLES:
            s["ls"] = st["ls"]
        if st.get("marker") in MARKERS:
            s["marker"] = st["marker"]
        lw = _f(st.get("lw"))
        if lw and lw > 0:
            s["lw"] = lw
        if str(st.get("label") or "").strip():
            s["label"] = str(st["label"]).strip()
        if st.get("hide"):
            s["hide"] = True
        if st.get("hard") in HARD_MODES:
            s["hard"] = st["hard"]
        clean[str(rid)] = s
    VIEW["styles"] = clean


def palette():
    return plt.rcParams["axes.prop_cycle"].by_key()["color"]


def _col(i):
    p = palette()
    return p[i % len(p)]


def _style_of(run) -> dict:
    return VIEW["styles"].get(str(run.rel)) or {}


def run_hidden(run) -> bool:
    return bool(_style_of(run).get("hide"))


def run_label(run) -> str:
    return tex(_style_of(run).get("label") or run.label)


def style_kw(run, color, i_metric=0, n_metrics=1, **defaults):
    st = _style_of(run)
    kw = dict(defaults)
    kw["color"] = st.get("color") or color
    if st.get("ls") in LINESTYLES:
        kw["linestyle"] = LINESTYLES[st["ls"]]
    elif st.get("color") and n_metrics > 1:
        kw["linestyle"] = ["-", "--", ":", "-."][i_metric % 4]
    else:
        kw["linestyle"] = linestyle_for(run)
    if st.get("lw"):
        kw["linewidth"] = st["lw"]
    if st.get("marker"):
        kw["marker"] = st["marker"]
        kw.setdefault("markevery", 0.06)
        kw.setdefault("markersize", 3.5)
    return kw


def field_cmap(default):
    return default if VIEW["cmap_field"] == "auto" else VIEW["cmap_field"]


def err_cmap():
    return VIEW["cmap_err"]


def apply_zoom(fig, zoom):
    if not isinstance(zoom, dict):
        return
    axes = getattr(fig, "_data_axes", None) or fig.get_axes()
    for k, lim in zoom.items():
        try:
            i = int(k)
        except (TypeError, ValueError):
            continue
        if not (0 <= i < len(axes)) or not isinstance(lim, dict):
            continue
        a = axes[i]
        for axis, lo_k, hi_k in (("x", "xmin", "xmax"), ("y", "ymin", "ymax")):
            lo, hi = _f(lim.get(lo_k)), _f(lim.get(hi_k))
            if lo is None or hi is None or lo == hi:
                continue
            lo, hi = min(lo, hi), max(lo, hi)
            if getattr(a, f"get_{axis}scale")() == "log" and lo <= 0:
                continue
            getattr(a, f"set_{axis}lim")(lo, hi)


def axes_geometry(fig, dpi):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    try:
        tb = fig.get_tightbbox(r).padded(plt.rcParams["savefig.pad_inches"])
    except Exception:
        return []
    if not tb.width or not tb.height:
        return []
    out = []
    for a in getattr(fig, "_data_axes", None) or fig.get_axes():
        if not a.get_visible():
            continue
        wb = a.get_window_extent(r)
        x0, x1 = wb.x0 / fig.dpi, wb.x1 / fig.dpi
        y0, y1 = wb.y0 / fig.dpi, wb.y1 / fig.dpi
        out.append({"x0": float((x0 - tb.x0) / tb.width), "x1": float((x1 - tb.x0) / tb.width),
                    "y0": float((tb.y1 - y1) / tb.height), "y1": float((tb.y1 - y0) / tb.height),
                    "xlim": [float(v) for v in a.get_xlim()],
                    "ylim": [float(v) for v in a.get_ylim()],
                    "xscale": a.get_xscale(), "yscale": a.get_yscale()})
    return out


NOTES: list = []


def note(msg: str):
    NOTES.append(msg)
    print(f"    note: {msg}")


def _solid_handles(leg):
    if leg is None:
        return
    for h in getattr(leg, "legend_handles", None) or getattr(leg, "legendHandles", []) or []:
        if h is not None:
            try:
                h.set_alpha(1)
            except Exception:
                pass


def _covers_data(ax, leg) -> bool:
    try:
        ax.figure.canvas.draw()
        box = leg.get_window_extent().padded(2)
    except Exception:
        return False
    pts_sets = []
    for ln in ax.get_lines():
        xy = ln.get_xydata()
        if len(xy):
            pts_sets.append(ax.transData.transform(xy))
    for coll in ax.collections:
        off = np.asarray(coll.get_offsets())
        if off.size:
            pts_sets.append(ax.transData.transform(off))
    for pts in pts_sets:
        p = pts[np.isfinite(pts).all(axis=1)]
        if p.size and ((p[:, 0] >= box.x0) & (p[:, 0] <= box.x1) &
                       (p[:, 1] >= box.y0) & (p[:, 1] <= box.y1)).any():
            return True
    return False


def _top_legend(fig, ax, handles, labels, **kw):
    fig.canvas.draw()
    avail = (ax if ax is not None else fig).get_window_extent().width
    leg = None
    for ncol in range(min(len(handles), 4), 0, -1):
        if ax is not None:
            leg = ax.legend(handles, labels, loc="lower center",
                            bbox_to_anchor=(0.5, 1.01), ncol=ncol,
                            borderaxespad=0.0, **kw)
        else:
            leg = fig.legend(handles, labels, loc="lower center",
                             bbox_to_anchor=(0.5, 1.0), ncol=ncol, **kw)
        fig.canvas.draw()
        if ncol == 1 or leg.get_window_extent().width <= 1.02 * avail:
            break
        leg.remove()
    if ax is not None and ax.get_title():
        frac = leg.get_window_extent().height / ax.get_window_extent().height
        ax.set_title(ax.get_title(), y=1.0 + frac + 0.04)
    return leg


def place_legend(fig, placement=None, size=None):
    placement = (placement or getattr(fig, "_legend_placement", "auto")).lower()
    size = size if size is not None else getattr(fig, "_legend_size", None)
    fig._legend_placement, fig._legend_size = placement, size
    handles, labels = getattr(fig, "_hl", ([], []))
    for l in list(fig.legends):
        l.remove()
    axes = getattr(fig, "_data_axes", None) or fig.get_axes()
    for a in axes:
        if a.get_legend():
            a.get_legend().remove()
    if not axes:
        return
    ax = axes[0]
    if ax.get_title():
        ax.set_title(ax.get_title())
    if placement == "off" or not handles:
        return
    kw = {"fontsize": size} if size is not None else {}
    multi = len(axes) > 1
    if placement in ("out", "top") or (placement == "auto" and multi):
        leg = _top_legend(fig, None if multi else ax, handles, labels, **kw)
    elif placement == "right":
        if multi:
            leg = fig.legend(handles, labels, loc="center left",
                             bbox_to_anchor=(1.0, 0.5), **kw)
        else:
            leg = ax.legend(handles, labels, loc="center left",
                            bbox_to_anchor=(1.02, 0.5), borderaxespad=0.0, **kw)
    else:
        loc = "best" if placement in ("auto", "best") else placement
        try:
            leg = ax.legend(handles, labels, loc=loc, **kw)
        except ValueError:
            print(f"    unknown legend position '{placement}' — using 'best'")
            fig._legend_placement = "auto"
            leg = ax.legend(handles, labels, loc="best", **kw)
        if placement == "auto" and _covers_data(ax, leg):
            leg.remove()
            leg = _top_legend(fig, ax, handles, labels, **kw)
    _solid_handles(leg)


def plot_scalars(runs, metrics, mode, axis, scale, width):
    if mode == "overlay" or len(metrics) == 1:
        fig, ax = plt.subplots(figsize=(width, ASPECT * width))
        ci = 0
        for run in runs:
            for j, m in enumerate(metrics):
                xs, ys = run.scalar_series(m, axis)
                if xs.size == 0:
                    note(f"no '{m}' data in {run.label}")
                    continue
                lbl = run_label(run) if len(metrics) == 1 else f"{run_label(run)}: {tex(m)}"
                ax.plot(xs, ys, label=lbl, **style_kw(run, _col(ci), j, len(metrics)))
                ci += 1
        ax.set_xlabel(xlabel_for(axis))
        ax.set_ylabel(" / ".join(tex(m) for m in metrics))
        apply_scale(ax, scale)
        fig._data_axes = [ax]
        fig._hl = ax.get_legend_handles_labels()
        fig.tight_layout()
        place_legend(fig, "auto")
        return [fig]

    n = len(metrics)
    ncols = max(1, min(n, int(width // 2.0), 3))
    nrows = -(-n // ncols)
    pw = width / ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, 0.95 * pw * nrows),
                             sharex=True, squeeze=False)
    for k, m in enumerate(metrics):
        ax = axes[k // ncols][k % ncols]
        plotted = False
        for i, run in enumerate(runs):
            xs, ys = run.scalar_series(m, axis)
            if xs.size:
                ax.plot(xs, ys, label=run_label(run), **style_kw(run, _col(i)))
                plotted = True
        if not plotted:
            note(f"no data for '{m}' in any selected run")
        ax.set_title(tex(m))
        ax.set_xlabel(xlabel_for(axis))
        apply_scale(ax, scale)
    for k in range(n, nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")
    fig._data_axes = [axes[k // ncols][k % ncols] for k in range(n)]
    for a in fig._data_axes:
        fig._hl = a.get_legend_handles_labels()
        if fig._hl[0]:
            break
    fig.tight_layout()
    place_legend(fig, "auto")
    return [fig]


def plot_list_metric(runs, metric, view, axis, scale, width):
    data = []
    for run in runs:
        xs, arr = run.list_series(metric, axis)
        if arr.size:
            data.append((run, xs, arr))
        else:
            note(f"no '{metric}' data in {run.label}")
    if not data:
        return []

    if view == "scatter":
        fig, ax = plt.subplots(figsize=(width, ASPECT * width))
        dropped = 0
        for ri, (run, xs, arr) in enumerate(data):
            X = np.repeat(xs, arr.shape[1])
            Y = arr.ravel()
            m = ~np.isnan(Y)
            X, Y = X[m], Y[m]
            if scale == "log":
                dropped += int(np.sum(Y <= 0))
            ax.scatter(X, Y, s=8, alpha=0.55, edgecolors="none",
                       color=_style_of(run).get("color") or _col(ri), label=run_label(run))
        if dropped:
            note(f"{dropped} nonpositive values are hidden by the log scale "
                 "(switch to 'linear' or 'symlog' to see them)")
        ax.set_xlabel(xlabel_for(axis))
        ax.set_ylabel(tex(metric))
        ax.set_title(f"{tex(metric)} {mdash()} one point per list entry")
        apply_scale(ax, scale)
        fig._data_axes = [ax]
        fig._hl = ax.get_legend_handles_labels()
        fig.tight_layout()
        place_legend(fig, "auto")
        return [fig]

    if view == "spectrum":
        fig, ax = plt.subplots(figsize=(width, ASPECT * width))
        for i, (run, xs, arr) in enumerate(data):
            row = arr[-1]
            vals = row[~np.isnan(row)]
            kw = style_kw(run, _col(i), marker="o")
            kw.pop("markevery", None)
            ax.plot(np.arange(vals.size), vals,
                    label=f"{run_label(run)} ({xlabel_for(axis)}={xs[-1]:g})", **kw)
        ax.set_xlabel("component index")
        ax.set_ylabel(tex(metric))
        ax.set_title(f"{tex(metric)} {mdash()} spectrum at last logged point")
        apply_scale(ax, scale)
        fig._data_axes = [ax]
        fig._hl = ax.get_legend_handles_labels()
        fig.tight_layout()
        place_legend(fig, "auto")
        return [fig]

    n = len(data)
    ncols = max(1, min(n, int(width // 2.0), 3))
    nrows = -(-n // ncols)
    pw = width / ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, 0.85 * pw * nrows),
                             sharex=True, sharey=True, squeeze=False,
                             constrained_layout=True)
    ncomp = max(arr.shape[1] for _, _, arr in data)
    cmap = plt.cm.viridis
    for k, (run, xs, arr) in enumerate(data):
        ax = axes[k // ncols][k % ncols]
        for j in range(arr.shape[1]):
            ax.plot(xs, arr[:, j], color=cmap(j / max(ncomp - 1, 1)), lw=0.9)
        ax.set_title(run_label(run))
        ax.set_xlabel(xlabel_for(axis))
        apply_scale(ax, scale)
    for k in range(n, nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, max(ncomp - 1, 1)))
    sm.set_array([])
    fig.colorbar(sm, ax=[a for row in axes for a in row],
                 label="component index", shrink=0.85)
    fig.suptitle(tex(metric))
    fig._data_axes = [axes[k // ncols][k % ncols] for k in range(n)]
    fig._hl = ([], [])
    return [fig]


def _view(path) -> str:
    try:
        subprocess.run(shlex.split(VIEWER) + [str(path)], check=False)
        return "ok"
    except FileNotFoundError:
        print(f"  viewer command '{VIEWER}' not found — set $PLOT_VIEWER or pass "
              "--viewer (e.g. --viewer imgcat, --viewer 'kitty +kitten icat')")
        return "missing"
    except KeyboardInterrupt:
        print("\n  (viewing interrupted)")
        return "stop"


RASTER = {".png", ".jpg", ".jpeg"}


def show_figs(figs, saved_paths=None):
    if saved_paths and all(p.suffix.lower() in RASTER for p in saved_paths):
        for p in saved_paths:
            if _view(p) != "ok":
                return
        return
    for tag, fig in figs:
        fd, tmp = tempfile.mkstemp(prefix=f"plotbuf_{tag}_", suffix=".png")
        os.close(fd)
        try:
            fig.savefig(tmp, dpi=200)
            status = _view(tmp)
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        if status == "missing":
            plt.show()
            return
        if status == "stop":
            return


def save_figs(figs, base):
    p = Path(base).expanduser()
    if not p.suffix:
        p = p.with_suffix(".pdf")
    out_paths = []
    for tag, f in figs:
        out = p if len(figs) == 1 else p.with_name(f"{p.stem}_{tag}{p.suffix}")
        f.savefig(out)
        out_paths.append(out)
        print(f"  saved {out}")
    return out_paths


TWEAK_HELP = """\
  legend POS   off | out (above the axes) | right | best | upper right | ...
  lsize N      legend font size (pt)          fsize N     label/tick font size
  title TEXT   set the title ('title off' removes it)
  xlabel TEXT  / ylabel TEXT                  lw N        line width
  xlim A B     / ylim A B   ('xlim auto' rescales)
  scale S      log | linear | symlog          grid on|off
  size W [H]   figure size in inches (height keeps the aspect if omitted)
  save NAME    save (extension sets the format, default .pdf)
  show         view again                     blank/done  finish"""


def _floats(text, n=None):
    try:
        vals = [float(x) for x in text.split()]
    except ValueError:
        return None
    if not vals or (n is not None and len(vals) != n):
        return None
    return vals


def tweak_flow(figs):
    saved = []
    print("Adjust the figure(s)? Type a command ('?' lists them), blank when done.")
    while True:
        raw = ask("  tweak> ")
        if not raw or raw.lower() in ("done", "q", "quit", "exit"):
            break
        op, _, rest = raw.partition(" ")
        op, rest = op.lower(), rest.strip()
        changed = True
        if op in ("?", "h", "help"):
            print(TWEAK_HELP)
            changed = False
        elif op == "show":
            pass
        elif op == "legend":
            for _, f in figs:
                place_legend(f, rest or "auto")
        elif op in ("lsize", "legendsize"):
            v = _floats(rest, 1)
            if v is None:
                print("Usage: lsize N   (points)")
                changed = False
            else:
                for _, f in figs:
                    place_legend(f, size=v[0])
        elif op in ("fsize", "fontsize"):
            v = _floats(rest, 1)
            if v is None:
                print("Usage: fsize N   (points)")
                changed = False
            else:
                for _, f in figs:
                    for a in f._data_axes:
                        a.xaxis.label.set_size(v[0])
                        a.yaxis.label.set_size(v[0])
                        a.title.set_size(v[0])
                        a.tick_params(labelsize=max(v[0] - 1, 4))
                    st = getattr(f, "_suptitle", None)
                    if st is not None:
                        st.set_size(v[0] + 1)
        elif op == "title":
            for _, f in figs:
                if len(f._data_axes) == 1:
                    f._data_axes[0].set_title("" if rest.lower() == "off" else tex(rest))
                    place_legend(f)
                else:
                    f.suptitle("" if rest.lower() == "off" else tex(rest))
        elif op in ("xlabel", "ylabel"):
            for _, f in figs:
                for a in f._data_axes:
                    getattr(a, f"set_{op}")("" if rest.lower() == "off" else tex(rest))
        elif op in ("xlim", "ylim"):
            setter = "set_xlim" if op == "xlim" else "set_ylim"
            if rest.lower() in ("", "auto"):
                for _, f in figs:
                    for a in f._data_axes:
                        getattr(a, setter)(auto=True)
                        a.relim()
                        a.autoscale(axis=op[0])
            else:
                v = _floats(rest, 2)
                if v is None:
                    print(f"Usage: {op} LOW HIGH   (or '{op} auto')")
                    changed = False
                else:
                    for _, f in figs:
                        for a in f._data_axes:
                            getattr(a, setter)(v[0], v[1])
        elif op == "scale":
            if rest not in ("log", "linear", "symlog"):
                print("Usage: scale log|linear|symlog")
                changed = False
            else:
                for _, f in figs:
                    for a in f._data_axes:
                        apply_scale(a, rest)
        elif op == "grid":
            for _, f in figs:
                for a in f._data_axes:
                    a.grid(rest != "off")
        elif op == "lw":
            v = _floats(rest, 1)
            if v is None:
                print("Usage: lw N")
                changed = False
            else:
                for _, f in figs:
                    for a in f._data_axes:
                        for ln in a.get_lines():
                            ln.set_linewidth(v[0])
        elif op == "size":
            v = _floats(rest)
            if not v or len(v) > 2:
                print("Usage: size WIDTH [HEIGHT]   (inches)")
                changed = False
            else:
                for _, f in figs:
                    cw, ch = f.get_size_inches()
                    w = v[0]
                    h = v[1] if len(v) == 2 else w * ch / cw
                    f.set_size_inches(w, h)
                    eng = f.get_layout_engine()
                    if eng is None or type(eng).__name__ == "TightLayoutEngine":
                        f.tight_layout()
                    place_legend(f)
        elif op == "save":
            if not rest:
                print("Usage: save NAME")
            else:
                saved = save_figs(figs, rest)
            changed = False
        else:
            print(f"Unknown tweak '{op}' — type '?' for the list.")
            changed = False
        if changed:
            show_figs(figs)
    return saved


def metric_table(sel_runs):
    info: dict = {}
    for run in sel_runs:
        for k, t in run.metric_types().items():
            if k not in info:
                info[k] = {"type": t, "count": 1}
            else:
                info[k]["count"] += 1
                if t == "list":
                    info[k]["type"] = "list"
    keys = list(info)
    if not keys:
        print("No numeric metrics found in the selected runs.")
        return [], {}
    print("\nMetrics available in the selection:")
    for i, k in enumerate(keys, 1):
        t = info[k]
        kind = "list  " if t["type"] == "list" else "scalar"
        print(f"  {i:2d}. {k:<22s} {kind}  (present in {t['count']}/{len(sel_runs)} runs)")
    return keys, info


def plot_flow(sel_runs):
    if not sel_runs:
        print("No runs selected — use 's' first (e.g. 's 1,2' or 's all').")
        return
    keys, info = metric_table(sel_runs)
    if not keys:
        return
    picked = parse_selection(ask("Metrics to plot (e.g. 1,3-4 or 'all'): "), len(keys))
    if not picked:
        print("Nothing selected.")
        return
    chosen = [keys[i] for i in picked]
    scalars = [k for k in chosen if info[k]["type"] == "scalar"]
    lists = [k for k in chosen if info[k]["type"] == "list"]

    axis = "time" if ask("x-axis — [s]tep / [t]ime  [s]: ").lower().startswith("t") else "step"
    scale = ask("y-scale — log / linear / symlog  [log]: ", "log").lower()
    if scale not in ("log", "linear", "symlog"):
        scale = "log"
    a = ask("Figure width — full [t]ext width (6 in, JMLR \\textwidth) / [w]ide "
            "0.8 text width (4.8 in) / [h]alf width (2.9 in, two side by side)  [t]: ",
            "t").lower()
    width = HALF_W if a.startswith("h") else WIDE_W if a.startswith("w") else TEXT_W

    figs = []
    if scalars:
        mode = "overlay"
        if len(scalars) > 1:
            a = ask("Scalar layout — combine on [o]ne shared axes / combined [g]rid / "
                    "se[p]arate figures  [g]: ", "g").lower()
            if a.startswith("o"):
                mode = "overlay"
            elif a.startswith(("p", "s")):
                mode = "separate"
            else:
                mode = "grid"
        if mode == "separate":
            for m in scalars:
                figs += [(m, f)
                         for f in plot_scalars(sel_runs, [m], "overlay", axis, scale, width)]
        else:
            figs += [("_".join(scalars)[:40] or "scalars", f)
                     for f in plot_scalars(sel_runs, scalars, mode, axis, scale, width)]
    for lm in lists:
        d = "c" if ("selected" in lm.lower() or "indices" in lm.lower()) else "t"
        v = ask(f"'{lm}' is a list — [t]rajectories / s[c]atter / [s]pectrum at last point  [{d}]: ",
                d).lower()
        if v.startswith(("c", "sc")):
            view = "scatter"
        elif v.startswith("s"):
            view = "spectrum"
        else:
            view = "traj"
        figs += [(lm, f) for f in plot_list_metric(sel_runs, lm, view, axis, scale, width)]

    if not figs:
        print("Nothing to plot.")
        return
    show_figs(figs)
    saved = tweak_flow(figs)
    if not saved:
        base = ask("Save to file? (base name, blank = don't save; extension sets "
                   "the format, default .pdf): ")
        if base:
            save_figs(figs, base)
    plt.close("all")


def list_runs(runs, selected):
    if not runs:
        print("No run files found. Use 'r PATH' to scan a different directory.")
        return
    print()
    for i, r in enumerate(runs, 1):
        mark = "●" if (i - 1) in selected else " "
        last = r.history[-1] if r.history else {}
        loss = last.get("loss")
        loss_s = f"{loss:.3e}" if isinstance(loss, (int, float)) and not isinstance(loss, bool) else "—"
        step = last.get("step", len(r.history))
        print(f" {mark} {i:2d}. {r.label:<42s} {len(r.history):4d} pts   "
              f"last step {step!s:>7}   loss {loss_s:>10}   {r.rel}")


def show_config(run):
    print(f"\n# {run.label}  ({run.rel})")
    print(json.dumps(run.config, indent=2))


def diff_configs(runs):
    if len(runs) < 2:
        print("Select at least two runs to diff.")
        return
    keys = sorted({k for r in runs for k in r.config})
    rows = []
    for k in keys:
        vals = [json.dumps(r.config[k]) if k in r.config else "(missing)" for r in runs]
        if len(set(vals)) > 1:
            rows.append((k, vals))
    if not rows:
        print("Configs are identical across the selected runs.")
        return
    heads = [r.label[:24] for r in runs]
    kw = max(len("key"), max(len(k) for k, _ in rows))
    ws = [max(len(h), max(len(v[j]) for _, v in rows)) for j, h in enumerate(heads)]
    print("\n" + "key".ljust(kw) + "  " + "  ".join(h.ljust(w) for h, w in zip(heads, ws)))
    print("-" * (kw + 2 + sum(ws) + 2 * len(ws)))
    for k, vals in rows:
        print(k.ljust(kw) + "  " + "  ".join(v.ljust(w) for v, w in zip(vals, ws)))
    print()


HELP = """
Commands:
  l           list runs (● = selected)
  s SPEC      select runs — 's 1,3-5', 's all'; 's +6' adds, 's -2' removes
  m           show metrics available in the current selection
  p           plot (guided prompts), view, then a tweak prompt (legend,
              fonts, titles, limits, line width, size, save)
  c N         print the full config of run N
  d           show config differences between the selected runs
  r [PATH]    rescan, optionally switching to a new root directory
  h           this help
  q           quit
"""


def cli_main(args):
    root = Path(args.root).expanduser() if args.root else None
    while root is None or not root.is_dir():
        if root is not None:
            print(f"Not a directory: {root}")
        root = Path(ask("Directory to scan: ", ".")).expanduser()

    runs = scan(root)
    print(f"Scanned {root.resolve()} — found {len(runs)} run file(s).")
    print(HELP)
    selected: list = []

    while True:
        try:
            cmd = input(f"[{len(selected)}/{len(runs)} selected] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not cmd:
            continue
        op, _, rest = cmd.partition(" ")
        op, rest = op.lower(), rest.strip()

        if op == "q":
            break
        elif op == "h":
            print(HELP)
        elif op == "l":
            list_runs(runs, set(selected))
        elif op == "s":
            if not rest:
                list_runs(runs, set(selected))
                rest = ask("Select which runs? (e.g. 1,3-5 or all): ")
            if rest.startswith(("+", "-")):
                pick = parse_selection(rest[1:], len(runs))
                if pick is None:
                    print("Could not parse that selection.")
                    continue
                cur = set(selected)
                cur = cur | set(pick) if rest[0] == "+" else cur - set(pick)
                selected = sorted(cur)
            else:
                pick = parse_selection(rest, len(runs))
                if pick is None:
                    print("Could not parse that selection.")
                    continue
                selected = pick
            names = ", ".join(runs[i].label for i in selected)
            print("Selected: " + (names or "none"))
        elif op == "m":
            if not selected:
                print("No runs selected — use 's' first.")
            else:
                metric_table([runs[i] for i in selected])
        elif op == "p":
            plot_flow([runs[i] for i in selected])
        elif op == "c":
            pick = parse_selection(rest, len(runs)) if rest else None
            if not pick:
                print("Usage: c N   (run number from 'l')")
            else:
                for i in pick:
                    show_config(runs[i])
        elif op == "d":
            diff_configs([runs[i] for i in selected])
        elif op == "r":
            new_root = Path(rest).expanduser() if rest else root
            if not new_root.is_dir():
                print(f"Not a directory: {new_root}")
                continue
            root = new_root
            runs = scan(root)
            selected = []
            print(f"Rescanned {root.resolve()} — found {len(runs)} run file(s).")
        else:
            print(f"Unknown command '{op}' — type 'h' for help.")


class SolutionError(Exception):
    pass


CKPT_EXTS = (".npz", ".pt", ".pth", ".ckpt")


def find_checkpoint(run):
    for key in ("checkpoint", "model_path", "ckpt"):
        v = run.config.get(key)
        if v:
            p = Path(v)
            if not p.is_absolute():
                p = run.path.parent / p
            if p.exists():
                return p
            raise SolutionError(f"config['{key}'] = {v!r} but that file doesn't exist")
    stem = run.path.with_suffix("")
    cands = [stem.with_suffix(e) for e in CKPT_EXTS]
    cands += [Path(str(stem) + "_model" + e) for e in CKPT_EXTS]
    for base in ("model", "checkpoint", "final", "best"):
        cands += [stem / (base + e) for e in CKPT_EXTS]
    if len(list(run.path.parent.glob("*.json"))) == 1:
        for base in ("model", "checkpoint", "weights", "final", "best", "net"):
            cands += [run.path.parent / (base + e) for e in CKPT_EXTS]
    for p in cands:
        if p.exists():
            return p
    raise SolutionError(
        "no checkpoint found (looked for "
        f"{run.path.stem}(.npz|.pt|.pth|.ckpt), {run.path.stem}_model.*, "
        f"{run.path.stem}/model.*, and -- since this is the only run in its "
        "folder -- model/checkpoint/weights/final/best/net.* next to the "
        "JSON; or set config['checkpoint'])")


def _extract_layers(mapping):
    items = [(k, np.asarray(v)) for k, v in mapping.items()]
    pairs = []
    for k, v in items:
        if v.ndim != 2:
            continue
        if k.endswith(".weight"):
            bk = k[:-7] + ".bias"
        elif k.lower().startswith(("w", "weight")):
            bk = "b" + k[1:] if k.lower().startswith("w") else k.replace("weight", "bias")
        else:
            continue
        b = dict(items).get(bk)
        if b is not None and np.asarray(b).ndim == 1:
            pairs.append((k, v.astype(np.float64), np.asarray(b).astype(np.float64)))
    if not pairs:
        raise SolutionError("no dense (weight, bias) pairs found in checkpoint")
    layers = []
    for k, W, b in pairs:
        if W.shape[0] == b.shape[0]:
            W = W.T
        elif W.shape[1] != b.shape[0]:
            raise SolutionError(f"layer {k}: weight {W.shape} doesn't match bias {b.shape}")
        layers.append((W, b))
    for i in range(1, len(layers)):
        if layers[i - 1][0].shape[1] != layers[i][0].shape[0]:
            raise SolutionError(
                "layer sizes don't chain into a plain MLP "
                f"({[tuple(W.shape) for W, _ in layers]}); if your model isn't a "
                "simple feed-forward net, define it in solutions.py")
    return layers


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _gelu_parts(z):
    c, a = np.sqrt(2 / np.pi), 0.044715
    T = np.tanh(c * (z + a * z ** 3))
    return T, 1 - T * T, c * (1 + 3 * a * z * z), 6 * a * c * z


def _gelu(z):
    return 0.5 * z * (1 + _gelu_parts(z)[0])


def _gelu_d1(z):
    T, S, s1, _ = _gelu_parts(z)
    return 0.5 * (1 + T) + 0.5 * z * S * s1


def _gelu_d2(z):
    T, S, s1, s2 = _gelu_parts(z)
    return S * s1 + 0.5 * z * S * (s2 - 2 * T * s1 * s1)


def _silu_d1(z):
    s = _sigmoid(z)
    return s * (1 + z * (1 - s))


def _silu_d2(z):
    s = _sigmoid(z)
    return s * (1 - s) * (2 + z * (1 - 2 * s))


_ACT_DERIVS = {
    "tanh": (np.tanh,
             lambda z: 1 - np.tanh(z) ** 2,
             lambda z: -2 * np.tanh(z) * (1 - np.tanh(z) ** 2)),
    "relu": (lambda z: np.maximum(z, 0.0),
             lambda z: (z > 0).astype(np.float64),
             lambda z: np.zeros_like(z)),
    "gelu": (_gelu, _gelu_d1, _gelu_d2),
    "silu": (lambda z: z * _sigmoid(z), _silu_d1, _silu_d2),
    "sigmoid": (_sigmoid,
                lambda z: _sigmoid(z) * (1 - _sigmoid(z)),
                lambda z: _sigmoid(z) * (1 - _sigmoid(z)) * (1 - 2 * _sigmoid(z))),
    "sin": (np.sin, np.cos, lambda z: -np.sin(z)),
}
_ACT_DERIVS["swish"] = _ACT_DERIVS["silu"]
_ACT_DERIVS["sine"] = _ACT_DERIVS["sin"]
_ACTS = {k: v[0] for k, v in _ACT_DERIVS.items()}


def load_checkpoint_layers(path):
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as z:
            return _extract_layers({k: z[k] for k in z.files})
    try:
        import torch
    except ImportError:
        raise SolutionError(
            f"{path.name} needs PyTorch to read — pip install torch (or "
            "module load a pytorch module), or export weights to .npz")
    def _load():
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            return torch.load(path, map_location="cpu", weights_only=False)
    try:
        obj = _load()
    except (ModuleNotFoundError, AttributeError):
        sys.path.insert(0, str(path.parent))
        try:
            obj = _load()
        finally:
            sys.path.remove(str(path.parent))
    if hasattr(obj, "state_dict"):
        obj = obj.state_dict()
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model", "net", "params"):
            if key in obj and isinstance(obj[key], dict):
                obj = obj[key]
                break
    if not isinstance(obj, dict):
        raise SolutionError(f"don't know how to read {type(obj).__name__} from {path.name}")
    return _extract_layers({k: v.detach().cpu().numpy() if hasattr(v, "detach") else v
                            for k, v in obj.items()})


def mlp_predictor(layers, activation="tanh"):
    act = _ACTS.get("tanh", np.tanh)

    def f(X):
        Z = np.asarray(X, dtype=np.float64)
        one_d = Z.ndim == 1
        if one_d:
            Z = Z[:, None]
        for i, (W, b) in enumerate(layers):
            Z = Z @ W + b
            if i < len(layers) - 1:
                Z = act(Z)
        return Z[:, 0] if Z.shape[1] == 1 else Z

    return f


def mlp_derivatives(layers, activation="tanh"):
    act, act1, act2 = _ACT_DERIVS.get("tanh", _ACT_DERIVS["tanh"])

    def d(X, v):
        A = np.asarray(X, dtype=np.float64)
        if A.ndim == 1:
            A = A[:, None]
        A1 = np.broadcast_to(np.asarray(v, dtype=np.float64), A.shape).copy()
        A2 = np.zeros_like(A)
        last = len(layers) - 1
        for i, (W, b) in enumerate(layers):
            Z, Z1, Z2 = A @ W + b, A1 @ W, A2 @ W
            if i < last:
                s1 = act1(Z)
                A, A1, A2 = act(Z), s1 * Z1, act2(Z) * Z1 * Z1 + s1 * Z2
            else:
                A, A1, A2 = Z, Z1, Z2
        if A.shape[1] != 1:
            raise SolutionError("PDE residuals need a scalar-output net "
                                f"(this one has {A.shape[1]} outputs)")
        return A[:, 0], A1[:, 0], A2[:, 0]

    return d


def describe_layers(layers, activation):
    dims = [layers[0][0].shape[0]] + [W.shape[1] for W, _ in layers]
    return "MLP " + "-".join(map(str, dims)) + f" {activation}"


def exact_burgers(x, t, nu):
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    X, T = np.broadcast_arrays(x, t)
    out = np.empty_like(X)
    z, w = np.polynomial.hermite.hermgauss(200)
    small = T <= 1e-12
    out[small] = -np.sin(np.pi * X[small])
    idx = ~small
    if idx.any():
        Xf, Tf = X[idx][:, None], T[idx][:, None]
        a = np.sqrt(4 * nu * Tf) * z[None, :]
        y = Xf - a
        f = np.exp(-np.cos(np.pi * y) / (2 * np.pi * nu))
        top = -np.sum(w * np.sin(np.pi * y) * f, axis=1)
        bot = np.sum(w * f, axis=1)
        out[idx] = top / bot
    return out


def exact_poisson1d(x):
    return np.sin(np.pi * np.asarray(x))


def exact_poisson2d(x, y):
    return np.sin(np.pi * np.asarray(x)) * np.sin(np.pi * np.asarray(y))


def exact_helmholtz2d(x, y, a1=1, a2=4):
    return np.sin(a1 * np.pi * np.asarray(x)) * np.sin(a2 * np.pi * np.asarray(y))


def exact_heat1d(x, t, alpha=0.1):
    return np.sin(np.pi * np.asarray(x)) * np.exp(-np.pi ** 2 * alpha * np.asarray(t))


def exact_wave1d(x, t, c=1.0):
    return np.sin(np.pi * np.asarray(x)) * np.cos(np.pi * c * np.asarray(t))


def _residual_poisson1d(pts, d):
    _, _, uxx = d(pts, (1.0,))
    return uxx + np.pi ** 2 * np.sin(np.pi * pts[:, 0])


def _residual_poisson2d(pts, d):
    _, _, uxx = d(pts, (1.0, 0.0))
    _, _, uyy = d(pts, (0.0, 1.0))
    return uxx + uyy + 2 * np.pi ** 2 * np.sin(np.pi * pts[:, 0]) * np.sin(np.pi * pts[:, 1])


def _residual_helmholtz2d(pts, d, a1, a2, k):
    u, _, uxx = d(pts, (1.0, 0.0))
    _, _, uyy = d(pts, (0.0, 1.0))
    q = ((k ** 2 - (a1 ** 2 + a2 ** 2) * np.pi ** 2)
         * np.sin(a1 * np.pi * pts[:, 0]) * np.sin(a2 * np.pi * pts[:, 1]))
    return uxx + uyy + k ** 2 * u - q


def _residual_heat1d(pts, d, alpha):
    _, _, uxx = d(pts, (1.0, 0.0))
    _, ut, _ = d(pts, (0.0, 1.0))
    return ut - alpha * uxx


def _residual_wave1d(pts, d, c):
    _, _, uxx = d(pts, (1.0, 0.0))
    _, _, utt = d(pts, (0.0, 1.0))
    return utt - c ** 2 * uxx


def _residual_burgers1d(pts, d, nu):
    u, ux, uxx = d(pts, (1.0, 0.0))
    _, ut, _ = d(pts, (0.0, 1.0))
    return ut + u * ux - nu * uxx


def _num(cfg, keys, default):
    for k in keys:
        if k in cfg:
            try:
                return float(cfg[k])
            except (TypeError, ValueError):
                pass
    return float(default)


def detect_problem(run):
    name = (" ".join(str(run.config.get(k, "")) for k in
                     ("problem", "pde", "pde_class", "pde_name", "equation",
                      "run_name")).lower() + " " + run.name.lower())
    for problem, keys in (("burgers1d", ("burger",)),
                          ("helmholtz2d", ("helmholtz",)),
                          ("wave1d", ("wave",)),
                          ("heat1d", ("heat",)),
                          ("poisson2d", ("poisson2d", "poisson_2d", "poisson 2d")),
                          ("poisson1d", ("poisson",))):
        if any(k in name for k in keys):
            return problem
    return None


def _domain(cfg, keys, default):
    for k in keys:
        v = cfg.get(k)
        if isinstance(v, (list, tuple)) and len(v) == 2:
            return float(v[0]), float(v[1])
    lo = next((cfg[k] for k in ("x_min", "xmin") if k in cfg), None)
    hi = next((cfg[k] for k in ("x_max", "xmax") if k in cfg), None)
    if lo is not None and hi is not None:
        return float(lo), float(hi)
    return default


HARD_MODES = ("none", "boundary", "initial", "both")
HARD_OVERRIDES: dict = {}


def hard_mode_of(run) -> str:
    v = _style_of(run).get("hard")
    if v is None:
        for key, mode in HARD_OVERRIDES.items():
            if key in run.name or key in str(run.rel):
                v = mode
                break
    if v is None:
        v = run.config.get("hard_constraints", "none")
    if isinstance(v, bool):
        v = "both" if v else "none"
    v = str(v).strip().lower()
    if v not in HARD_MODES:
        note(f"{run.label}: unknown hard_constraints value {v!r} -- treated as none")
        return "none"
    return v


def _jet_product(factors, X, v):
    P, P1, P2 = np.ones(len(X)), np.zeros(len(X)), np.zeros(len(X))
    for i, fac in enumerate(factors):
        if fac is None:
            continue
        f, f1, f2 = fac
        xi = X[:, i]
        a, b, c = f(xi), f1(xi) * v[i], f2(xi) * v[i] * v[i]
        P, P1, P2 = P * a, P1 * a + P * b, P2 * a + 2 * P1 * b + P * c
    return P, P1, P2


def _jet_sum(terms, X, v):
    S, S1, S2 = np.zeros(len(X)), np.zeros(len(X)), np.zeros(len(X))
    for factors in terms:
        a, b, c = _jet_product(factors, X, v)
        S, S1, S2 = S + a, S1 + b, S2 + c
    return S, S1, S2


def _bump(lo, hi):
    w = float(hi - lo)
    return (lambda x: 4 * (x - lo) / w * (1 - (x - lo) / w),
            lambda x: 4 * (1 - 2 * (x - lo) / w) / w,
            lambda x: np.full_like(x, -8.0 / (w * w)))


def _tau(t0, t1, power=1):
    w = float(t1 - t0)
    if power == 1:
        return (lambda t: (t - t0) / w, lambda t: np.full_like(t, 1.0 / w),
                lambda t: np.zeros_like(t))
    return (lambda t: ((t - t0) / w) ** 2, lambda t: 2 * (t - t0) / (w * w),
            lambda t: np.full_like(t, 2.0 / (w * w)))


def _elapsed(t0):
    return (lambda t: t - t0, lambda t: np.ones_like(t), lambda t: np.zeros_like(t))


def _sin_pi(scale=1.0):
    return (lambda x: scale * np.sin(np.pi * x),
            lambda x: scale * np.pi * np.cos(np.pi * x),
            lambda x: -scale * np.pi ** 2 * np.sin(np.pi * x))


def hard_ansatz(mode, spatial, time=None, u0=None, v0=None, velocity=False):
    d = len(spatial)
    dim = d + (1 if time else 0)
    terms = {"none": (), "boundary": ("boundary",), "initial": ("initial",),
             "both": ("boundary", "initial")}[mode]
    if time is None:
        terms = tuple(t for t in terms if t != "initial")
    if not terms:
        return None
    lift, dist = [], [None] * dim
    if "initial" in terms:
        if u0 is None:
            raise SolutionError("hard initial condition without an initial state (u0)")
        lift.append(list(u0) + [None])
        if velocity and v0 is not None:
            lift.append(list(v0) + [_elapsed(time[0])])
        dist[-1] = _tau(*time, power=2 if velocity else 1)
    if "boundary" in terms:
        for i, (lo, hi) in enumerate(spatial):
            dist[i] = _bump(lo, hi)
    return lift, dist


def harden(net, deriv, ansatz):
    if ansatz is None:
        return net, deriv
    lift, dist = ansatz

    def _pts(X):
        X = np.asarray(X, dtype=np.float64)
        return X[:, None] if X.ndim == 1 else X

    def net_h(X):
        X = _pts(X)
        N = net(X)
        if N.ndim != 1:
            raise SolutionError("hard constraints need a scalar-output net "
                                f"(this one has {N.shape[1]} outputs)")
        zero = np.zeros(X.shape[1])
        return _jet_sum(lift, X, zero)[0] + _jet_product(dist, X, zero)[0] * N

    def d_h(X, v):
        X = _pts(X)
        v = np.asarray(v, dtype=np.float64)
        n, n1, n2 = deriv(X, v)
        L, L1, L2 = _jet_sum(lift, X, v)
        D, D1, D2 = _jet_product(dist, X, v)
        return (L + D * n, L1 + D1 * n + D * n1,
                L2 + D2 * n + 2 * D1 * n1 + D * n2)

    return net_h, d_h


HELPERS = None


def _load_solutions_module():
    import importlib.util
    for cand in ([Path(os.environ["COMPARE_RUNS_SOLUTIONS"])] if os.environ.get("COMPARE_RUNS_SOLUTIONS") else []) \
            + ([APP["root"] / "solutions.py"] if APP.get("root") else []) \
            + [Path(__file__).resolve().parent / "solutions.py"]:
        if cand and cand.exists():
            spec = importlib.util.spec_from_file_location("compare_runs_solutions", cand)
            mod = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(mod)
            except Exception as exc:
                raise SolutionError(f"error importing {cand.name}: {exc}")
            mod.__solutions_path__ = str(cand)
            return mod
    return None


def get_solution_bundle(run, resolution=0, times=None):
    mod = APP.get("_solutions_mod")
    if mod is None:
        mod = _load_solutions_module() or False
        APP["_solutions_mod"] = mod
    if mod and hasattr(mod, "get_solution"):
        b = mod.get_solution(run, HELPERS)
        if b is not None:
            return _finish_bundle(run, b)

    problem = detect_problem(run)
    if problem is None:
        raise SolutionError(
            "couldn't tell which PDE this run solves (looked at config "
            "problem/pde/equation/run_name) — add a get_solution() in solutions.py")
    ckpt = find_checkpoint(run)
    layers = load_checkpoint_layers(ckpt)
    act = run.config.get("activation", "tanh")
    if str(act).lower() not in _ACTS:
        note(f"{run.label}: unknown activation {act!r} — evaluating with tanh")
    net = mlp_predictor(layers, act)
    deriv = mlp_derivatives(layers, act)
    din = layers[0][0].shape[0]
    mode = hard_mode_of(run)
    desc = f"{describe_layers(layers, act)} · {ckpt.name}"
    if mode != "none":
        desc += f" · hard {mode}"
    cfg = run.config

    def want(d, what):
        if din != d:
            raise SolutionError(f"{problem} expects a {d}-input net ({what}); "
                                f"checkpoint has {din}")

    def residual_on(pts, res_fn, d):
        try:
            return res_fn(pts, d)
        except SolutionError as exc:
            note(f"{run.label}: residual skipped — {exc}")
            return None

    def xt_bundle(exact_fn, res_fn, xdom, tdom, ansatz):
        want(2, "x, t — time last, per the PDE convention")
        x0, x1 = _domain(cfg, ("x_domain", "domain_x", "domain"), xdom)
        t0, t1 = _domain(cfg, ("t_domain", "domain_t"), tdom)
        f, d = harden(net, deriv, ansatz(x0, x1, t0, t1))
        nx = resolution or 256
        nt = max(2, int((resolution or 256) * 0.8))
        x, t = np.linspace(x0, x1, nx), np.linspace(t0, t1, nt)
        XX, TT = np.meshgrid(x, t)
        pts = np.column_stack([XX.ravel(), TT.ravel()])
        P = f(pts).reshape(nt, nx)
        E = exact_fn(XX, TT)
        R = residual_on(pts, res_fn, d)
        snap_t = times or [t0 + fr * (t1 - t0) for fr in (0.0, 0.25, 0.5, 0.75, 1.0)]
        snaps = []
        for tv in snap_t:
            tv = min(max(float(tv), t0), t1)
            snaps.append((tv, f(np.column_stack([x, np.full_like(x, tv)])),
                          exact_fn(x, np.full_like(x, tv))))
        return _finish_bundle(run, {"kind": "xt", "x": x, "t": t, "pred": P,
                                    "exact": E, "snapshots": snaps,
                                    "residual": None if R is None else R.reshape(nt, nx),
                                    "model_desc": desc, "clabel": "u(x,t)"})

    def bundle_2d(exact_fn, res_fn, xdom, ydom=None):
        want(2, "x, y")
        x0, x1 = _domain(cfg, ("x_domain", "domain_x", "domain"), xdom)
        y0, y1 = _domain(cfg, ("y_domain", "domain_y"), ydom or (x0, x1))
        f, d = harden(net, deriv, hard_ansatz(mode, [(x0, x1), (y0, y1)]))
        n = resolution or 200
        x, y = np.linspace(x0, x1, n), np.linspace(y0, y1, n)
        XX, YY = np.meshgrid(x, y)
        pts = np.column_stack([XX.ravel(), YY.ravel()])
        P = f(pts).reshape(n, n)
        R = residual_on(pts, res_fn, d)
        return _finish_bundle(run, {"kind": "2d", "x": x, "y": y, "pred": P,
                                    "exact": exact_fn(XX, YY),
                                    "residual": None if R is None else R.reshape(n, n),
                                    "model_desc": desc, "clabel": "u(x,y)"})

    if problem == "burgers1d":
        nu = _num(cfg, ("nu", "viscosity"), 0.01 / np.pi)
        return xt_bundle(lambda X, T: exact_burgers(X, T, nu),
                         lambda p, d: _residual_burgers1d(p, d, nu),
                         (-1.0, 1.0), (0.0, 1.0),
                         lambda x0, x1, t0, t1: hard_ansatz(
                             mode, [(x0, x1)], (t0, t1), u0=[_sin_pi(-1.0)]))
    if problem == "heat1d":
        alpha = _num(cfg, ("alpha", "diffusivity"), 0.1)
        t_f = _num(cfg, ("t_final", "T", "t_max", "tmax"), 1.0)
        return xt_bundle(lambda X, T: exact_heat1d(X, T, alpha),
                         lambda p, d: _residual_heat1d(p, d, alpha),
                         (0.0, 1.0), (0.0, t_f),
                         lambda x0, x1, t0, t1: hard_ansatz(
                             mode, [(x0, x1)], (t0, t1), u0=[_sin_pi()]))
    if problem == "wave1d":
        c = _num(cfg, ("c", "wave_speed", "speed"), 1.0)
        t_f = _num(cfg, ("t_final", "T", "t_max", "tmax"), 1.0)
        return xt_bundle(lambda X, T: exact_wave1d(X, T, c),
                         lambda p, d: _residual_wave1d(p, d, c),
                         (0.0, 1.0), (0.0, t_f),
                         lambda x0, x1, t0, t1: hard_ansatz(
                             mode, [(x0, x1)], (t0, t1), u0=[_sin_pi()], velocity=True))
    if problem == "helmholtz2d":
        a1 = _num(cfg, ("a1",), 1)
        a2 = _num(cfg, ("a2",), 4)
        k = _num(cfg, ("k", "wavenumber"), 1)
        return bundle_2d(lambda X, Y: exact_helmholtz2d(X, Y, a1, a2),
                         lambda p, d: _residual_helmholtz2d(p, d, a1, a2, k),
                         (-1.0, 1.0), (-1.0, 1.0))
    if problem == "poisson2d":
        return bundle_2d(exact_poisson2d, _residual_poisson2d, (0.0, 1.0))
    want(1, "x")
    x0, x1 = _domain(cfg, ("x_domain", "domain_x", "domain"), (-1.0, 1.0))
    x = np.linspace(x0, x1, resolution or 512)
    f, d = harden(net, deriv, hard_ansatz(mode, [(x0, x1)]))
    return _finish_bundle(run, {"kind": "1d", "x": x, "pred": f(x[:, None]),
                                "exact": exact_poisson1d(x),
                                "residual": residual_on(x[:, None], _residual_poisson1d, d),
                                "model_desc": desc})


def _rms(a):
    a = np.asarray(a, dtype=np.float64)
    return float(np.sqrt(np.mean(a * a))) if a.size else 0.0


def _grid_axes(b):
    if b.get("kind") == "1d":
        return [np.asarray(b["x"], dtype=np.float64)]
    return [np.asarray(b.get("t", b.get("y")), dtype=np.float64),
            np.asarray(b["x"], dtype=np.float64)]


def _rel_h1(D, E, axes):
    gD = np.gradient(D, *axes) if D.ndim > 1 else [np.gradient(D, axes[0])]
    gE = np.gradient(E, *axes) if E.ndim > 1 else [np.gradient(E, axes[0])]
    num = np.sqrt(sum(float(np.sum(g * g)) for g in gD))
    den = np.sqrt(sum(float(np.sum(g * g)) for g in gE))
    return float(num / max(den, 1e-300))


def _edge_errors(D, kind):
    A = np.abs(D)
    if kind == "1d":
        return float(max(A[0], A[-1])), None
    if kind == "xt":
        return float(max(A[:, 0].max(), A[:, -1].max())), float(A[0, :].max())
    return float(max(A[0, :].max(), A[-1, :].max(), A[:, 0].max(), A[:, -1].max())), None


def _finish_bundle(run, b):
    b.setdefault("model_desc", "model")
    b["run"] = run
    if b.get("exact") is not None:
        P = np.asarray(b["pred"], dtype=np.float64)
        E = np.asarray(b["exact"], dtype=np.float64)
        D = P - E
        A = np.abs(D)
        b["rel_l2"] = float(np.linalg.norm(D) / max(np.linalg.norm(E), 1e-300))
        b["rel_l1"] = float(A.sum() / max(np.abs(E).sum(), 1e-300))
        b["max_err"] = float(A.max())
        b["rel_linf"] = float(b["max_err"] / max(np.abs(E).max(), 1e-300))
        b["rmse"] = _rms(D)
        try:
            b["rel_h1"] = _rel_h1(D, E, _grid_axes(b))
        except Exception:
            pass
        try:
            b["bc_err"], b["ic_err"] = _edge_errors(D, b.get("kind"))
        except Exception:
            pass
        if b.get("kind") == "xt" and D.ndim == 2:
            b["slice_l2"] = np.sqrt(np.mean(D * D, axis=1)) / max(_rms(E), 1e-300)
            b["slice_max"] = A.max(axis=1)
    R = b.get("residual")
    if R is not None:
        R = np.asarray(R, dtype=np.float64)
        P = np.asarray(b["pred"], dtype=np.float64)
        if R.shape != P.shape and R.size == P.size:
            R = R.reshape(P.shape)
        b["residual"] = R
        b["res_rms"] = _rms(R)
        b["res_max"] = float(np.abs(R).max())
        if b.get("kind") == "xt" and R.ndim == 2:
            b["slice_res"] = np.sqrt(np.mean(R * R, axis=1))
    return b


def _new_sol_fig(width, height, ncols=1):
    fig, axes = plt.subplots(1, ncols, figsize=(width, height),
                             constrained_layout=True, squeeze=False)
    axes = list(axes[0])
    fig._data_axes = axes
    fig._hl = ([], [])
    return fig, axes


def _panels(width, n):
    if width >= 5:
        return _new_sol_fig(width, max(1.8, 0.66 * width / n), n)
    fig, axes = plt.subplots(n, 1, figsize=(width, n * 0.5 * width),
                             constrained_layout=True, squeeze=False)
    axes = [a[0] for a in axes]
    fig._data_axes = axes
    fig._hl = ([], [])
    return fig, axes


RES_LABEL = r"$|\mathcal{R}[u_{\mathrm{pred}}]|$"


def fig_solution_1d(bundles, width, show_res=True):
    has_res = show_res and any(b.get("residual") is not None for b in bundles)
    fig, axes = _panels(width, 3 if has_res else 2)
    ax, axe = axes[0], axes[1]
    axr = axes[2] if has_res else None
    ref = bundles[0]
    ax.plot(ref["x"], ref["exact"], color="black", ls=(0, (4, 2)), lw=1.1,
            label="exact", zorder=5)
    for i, b in enumerate(bundles):
        r = b["run"]
        c = b.get("color") or _col(i)
        if not np.allclose(b["exact"], ref["exact"], atol=1e-12) or \
           not np.array_equal(b["x"], ref["x"]):
            ax.plot(b["x"], b["exact"], color=c, ls=(0, (4, 2)), lw=0.9, alpha=0.7)
        ax.plot(b["x"], b["pred"], label=run_label(r), **style_kw(r, c, linewidth=1.3))
        axe.semilogy(b["x"], np.abs(b["pred"] - b["exact"]) + 1e-300,
                     **style_kw(r, c, linewidth=1.1))
        if axr is not None and b.get("residual") is not None:
            axr.semilogy(b["x"], np.abs(b["residual"]) + 1e-300,
                         **style_kw(r, c, linewidth=1.1))
    ax.set_xlabel("$x$"); ax.set_ylabel("$u(x)$")
    axe.set_xlabel("$x$"); axe.set_ylabel(r"$|u_{\mathrm{pred}} - u|$")
    if axr is not None:
        axr.set_xlabel("$x$"); axr.set_ylabel(RES_LABEL)
    fig._hl = ax.get_legend_handles_labels()
    place_legend(fig, "auto")
    return fig


def _lab(s):
    return s if "$" in str(s) else tex(s)


def _panel_row(width, x, yv, fields, xlab, ylab, cmaps, norms, clabels):
    n = len(fields[0])
    ncols = n if (width >= 5 or n <= 3) else 2
    nrows = -(-n // ncols)
    h = max(1.9, width / ncols * 0.92) * nrows
    fig, axgrid = plt.subplots(nrows, ncols, figsize=(width, h),
                               constrained_layout=True, squeeze=False)
    axes = [a for row in axgrid for a in row]
    fig._data_axes = axes[:n]
    fig._hl = ([], [])
    for k, (ax, F, cm, nm, cl, ttl) in enumerate(zip(axes, fields[0], cmaps, norms,
                                                    clabels, fields[1])):
        im = ax.pcolormesh(x, yv, F, cmap=cm, norm=nm, rasterized=True, shading="auto")
        ax.set_title(_lab(ttl), fontsize=plt.rcParams["font.size"])
        ax.set_xlabel(_lab(xlab))
        cb = fig.colorbar(im, ax=ax, fraction=0.052, pad=0.03)
        cb.ax.tick_params(labelsize=max(plt.rcParams["xtick.labelsize"] - 1, MIN_PT))
        cb.outline.set_linewidth(0.6)
        if k % ncols == 0:
            ax.set_ylabel(_lab(ylab))
        else:
            ax.set_yticklabels([])
    for ax in axes[n:]:
        ax.axis("off")
    return fig


def _log_range(F):
    fmax = max(float(F.max()), 1e-16)
    fmin = max(fmax * 1e-4, float(F[F > 0].min()) if (F > 0).any() else fmax * 1e-4)
    return fmin, fmax


def fig_field_triptych(b, width, xlab, ylab, show_res=True):
    from matplotlib.colors import Normalize, LogNorm
    P, E = b["pred"], b["exact"]
    yv = b.get("t", b.get("y"))
    vmax = float(max(np.abs(E).max(), np.abs(P).max()))
    signed = E.min() < -0.05 * vmax
    if signed:
        n0 = Normalize(vmin=-vmax, vmax=vmax)
        cm0 = field_cmap("RdBu_r")
    else:
        n0 = Normalize(vmin=min(E.min(), P.min()), vmax=vmax)
        cm0 = field_cmap("viridis")
    err = np.abs(P - E)
    emin, emax = _log_range(err)
    fields = [E, P, np.clip(err, emin, None)]
    titles = ["exact", "prediction", r"$|u_{\mathrm{pred}} - u|$"]
    cmaps = [cm0, cm0, err_cmap()]
    norms = [n0, n0, LogNorm(vmin=emin, vmax=emax)]
    if show_res and b.get("residual") is not None:
        R = np.abs(b["residual"])
        rmin, rmax = _log_range(R)
        fields.append(np.clip(R, rmin, None))
        titles.append(RES_LABEL)
        cmaps.append(err_cmap())
        norms.append(LogNorm(vmin=rmin, vmax=rmax))
    return _panel_row(width, b["x"], yv, (fields, titles), xlab, ylab,
                      cmaps, norms, [b.get("clabel", "u")] * len(fields))


def fig_burgers_snapshots(b, width):
    from matplotlib.lines import Line2D
    h = 0.62 * width if width < 5 else 0.5 * width * 0.62
    fig, axes = _new_sol_fig(width, max(h, 1.9), 1)
    ax = axes[0]
    handles, labels = [], []
    for i, (tv, up, ue) in enumerate(b["snapshots"]):
        c = _col(i)
        ax.plot(b["x"], ue, color=c, ls=(0, (4, 2)), lw=1.0, alpha=0.85)
        ax.plot(b["x"], up, color=c, ls="-", lw=1.3)
        handles.append(Line2D([], [], color=c, lw=1.3))
        labels.append(f"$t = {tv:g}$")
    handles += [Line2D([], [], color="black", lw=1.3, ls="-"),
                Line2D([], [], color="black", lw=1.0, ls=(0, (4, 2)))]
    labels += [tex("prediction"), tex("exact")]
    ax.set_xlabel("$x$"); ax.set_ylabel("$u(x, t)$")
    fig._hl = (handles, labels)
    place_legend(fig, "auto")
    return fig


def _shared_field_norm(E):
    from matplotlib.colors import Normalize
    vmax = float(np.abs(E).max())
    if E.min() < -0.05 * vmax:
        return Normalize(-vmax, vmax), field_cmap("RdBu_r")
    return Normalize(float(E.min()), float(E.max())), field_cmap("viridis")


def _compare_grids_ok(bundles):
    ref = bundles[0]
    for b in bundles[1:]:
        for k in ("x", "t", "y"):
            a, c = ref.get(k), b.get(k)
            if (a is None) != (c is None):
                return False
            if a is not None and (len(a) != len(c) or not np.allclose(a, c)):
                return False
    return True


def fig_fields_compare(bundles, width, xlab, ylab):
    E = bundles[0]["exact"]
    x = bundles[0]["x"]
    yv = bundles[0].get("t", bundles[0].get("y"))
    norm, cmap = _shared_field_norm(E)
    fields = [("exact", E)] + [(run_label(b["run"]), b["pred"]) for b in bundles]
    n = len(fields)
    h = max(1.7, (width / n) * 1.02)
    fig, axes = _new_sol_fig(width, h, n)
    im = None
    for ax, (ttl, F) in zip(axes, fields):
        im = ax.pcolormesh(x, yv, F, cmap=cmap, norm=norm, rasterized=True,
                           shading="auto")
        ax.set_title(ttl if ttl != "exact" else tex(ttl), fontsize=TICK_PT)
        ax.set_xlabel(_lab(xlab))
    axes[0].set_ylabel(_lab(ylab))
    for ax in axes[1:]:
        ax.set_yticklabels([])
    cb = fig.colorbar(im, ax=axes, fraction=0.05 / n * 3, pad=0.015)
    cb.ax.tick_params(labelsize=MIN_PT)
    cb.outline.set_linewidth(0.6)
    return fig


def fig_errors_compare(bundles, width, xlab, ylab, field="error"):
    from matplotlib.colors import LogNorm
    if field == "residual":
        bundles = [b for b in bundles if b.get("residual") is not None]
        if not bundles:
            return None
        errs = [np.abs(b["residual"]) for b in bundles]
        cb_title = RES_LABEL
    else:
        errs = [np.abs(b["pred"] - b["exact"]) for b in bundles]
        cb_title = r"$|u_{\mathrm{pred}} - u|$"
    emax = max(float(e.max()) for e in errs)
    emax = max(emax, 1e-16)
    pos = [e[e > 0] for e in errs]
    emin = min((float(p.min()) for p in pos if p.size), default=emax * 1e-4)
    emin = max(emin, emax * 1e-5)
    norm = LogNorm(vmin=emin, vmax=emax)
    x = bundles[0]["x"]
    yv = bundles[0].get("t", bundles[0].get("y"))
    n = len(bundles)
    h = max(1.7, (width / max(n, 2)) * 1.02)
    fig, axes = _new_sol_fig(width, h, n)
    im = None
    for ax, b, e in zip(axes, bundles, errs):
        im = ax.pcolormesh(x, yv, np.clip(e, emin, None), cmap=err_cmap(),
                           norm=norm, rasterized=True, shading="auto")
        ax.set_title(run_label(b["run"]), fontsize=TICK_PT)
        ax.set_xlabel(_lab(xlab))
    axes[0].set_ylabel(_lab(ylab))
    for ax in axes[1:]:
        ax.set_yticklabels([])
    cb = fig.colorbar(im, ax=axes, fraction=0.05 / max(n, 1) * 3, pad=0.015)
    cb.ax.set_title(_lab(cb_title), fontsize=TICK_PT)
    cb.ax.tick_params(labelsize=MIN_PT)
    cb.outline.set_linewidth(0.6)
    return fig


def fig_error_vs_time(bundles, width, show_res=True):
    bundles = [b for b in bundles if b.get("slice_l2") is not None]
    if not bundles:
        return None
    has_res = show_res and any(b.get("slice_res") is not None for b in bundles)
    fig, axes = _panels(width, 3 if has_res else 2)
    for i, b in enumerate(bundles):
        kw = style_kw(b["run"], b.get("color") or _col(i))
        axes[0].semilogy(b["t"], b["slice_l2"] + 1e-300, label=run_label(b["run"]), **kw)
        axes[1].semilogy(b["t"], b["slice_max"] + 1e-300, **kw)
        if has_res and b.get("slice_res") is not None:
            axes[2].semilogy(b["t"], b["slice_res"] + 1e-300, **kw)
    axes[0].set_ylabel(r"$\mathrm{rms}_x(u_{\mathrm{pred}} - u)\,/\,\mathrm{rms}_{x,t}(u)$")
    axes[1].set_ylabel(r"$\max_x |u_{\mathrm{pred}} - u|$")
    if has_res:
        axes[2].set_ylabel(r"$\mathrm{rms}_x\,\mathcal{R}[u_{\mathrm{pred}}]$")
    for a in axes:
        a.set_xlabel("$t$")
    fig._hl = axes[0].get_legend_handles_labels()
    place_legend(fig, "auto")
    return fig


_ERR_KEYS = ("l2_error", "rel_l2", "rel_l2_error", "l2", "error", "err", "test_error")


def _history_error_key(run):
    types = run.metric_types()
    for k in _ERR_KEYS:
        if types.get(k) == "scalar":
            return k
    for k, t in types.items():
        kl = k.lower()
        if t == "scalar" and ("l2" in kl or "err" in kl):
            return k
    return None


def fig_error_history(bundles, width):
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(width, ASPECT * width))
    drawn = False
    for i, b in enumerate(bundles):
        r = b["run"]
        key = _history_error_key(r)
        if key is None:
            note(f"{r.label}: no error metric in the history (l2_error, ...) — "
                 "left out of the error-history figure")
            continue
        xs, ys = r.scalar_series(key)
        if xs.size == 0:
            continue
        c = b.get("color") or _col(i)
        kw = style_kw(r, c)
        kw.pop("marker", None); kw.pop("markevery", None); kw.pop("markersize", None)
        ax.plot(xs, ys, label=f"{run_label(r)}: {tex(key)}", **kw)
        if b.get("rel_l2") is not None:
            ax.plot([xs[-1]], [b["rel_l2"]], color=kw["color"], marker="o", mfc="none",
                    ms=5, ls="none", zorder=6)
        drawn = True
    if not drawn:
        plt.close(fig)
        return None
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color="black", marker="o", mfc="none", ms=5, ls="none"))
    labels.append(r"rel. $L^2$ recomputed on the evaluation grid")
    ax.set_xlabel("step")
    ax.set_ylabel("logged error")
    ax.set_yscale("log")
    fig._data_axes = [ax]
    fig._hl = (handles, labels)
    fig.tight_layout()
    place_legend(fig, "auto")
    return fig


_CONV_NORMS = (("rel_l2", r"rel. $L^2$"), ("rel_linf", r"rel. $L^\infty$"),
               ("rel_h1", r"rel. $H^1$ semi."), ("res_rms", r"residual rms"))


def _varying_numeric_keys(runs):
    if not runs:
        return []
    keys = set.intersection(*(set(r.config) for r in runs))
    out = []
    for k in sorted(keys):
        vals = []
        for r in runs:
            v = r.config[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                v = _f(v) if isinstance(v, str) else None
            if v is None:
                break
            vals.append(float(v))
        else:
            if len(set(vals)) > 1:
                out.append(k)
    return out


def fig_convergence(bundles, key, width, problem):
    pts = []
    for b in bundles:
        raw = b["run"].config.get(key)
        v = _f(raw)
        if v is None or v <= 0:
            note(f"{b['run'].label}: config[{key!r}] = {raw!r} is not a positive "
                 "number — left out of the convergence plot")
            continue
        pts.append((v, b))
    if len({v for v, _ in pts}) < 2:
        note(f"{problem}: need at least two distinct values of config[{key!r}] "
             "for a convergence plot")
        return None
    fig, ax = plt.subplots(figsize=(width, ASPECT * width))
    markers = ["o", "s", "^", "D"]
    drawn = False
    for j, (nk, lab) in enumerate(_CONV_NORMS):
        data = [(v, b[nk]) for v, b in pts
                if isinstance(b.get(nk), (int, float)) and b[nk] > 0]
        if len({v for v, _ in data}) < 2:
            continue
        vx = np.array([v for v, _ in data])
        vy = np.array([e for _, e in data])
        slope = np.polyfit(np.log(vx), np.log(vy), 1)[0]
        ux = np.array(sorted(set(vx)))
        uy = np.array([np.exp(np.mean(np.log(vy[vx == u]))) for u in ux])
        c = _col(j)
        ax.plot(ux, uy, color=c, lw=1.0, alpha=0.8)
        ax.plot(vx, vy, color=c, ls="none", marker=markers[j % len(markers)],
                ms=4, label=f"{lab} (slope ${slope:+.2f}$)")
        drawn = True
    if not drawn:
        plt.close(fig)
        note(f"{problem}: no error norm available for a convergence plot")
        return None
    ax.set_xscale("log")
    ax.set_yscale("log")
    values = sorted({v for v, _ in pts})
    if len(values) <= 8:
        from matplotlib.ticker import NullFormatter
        ax.set_xticks(values)
        ax.set_xticklabels([f"{v:g}" for v in values])
        ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(tex(key))
    ax.set_ylabel("error at the end of training")
    fig._data_axes = [ax]
    fig._hl = ax.get_legend_handles_labels()
    fig.tight_layout()
    place_legend(fig, "auto")
    return fig


def fig_snapshots_compare(bundles, width):
    from matplotlib.lines import Line2D
    times = [t for t, _, _ in bundles[0]["snapshots"]]
    ncols = min(len(times), 3)
    rows = (len(times) + ncols - 1) // ncols
    pw = width / ncols
    fig, axgrid = plt.subplots(rows, ncols, figsize=(width, rows * 0.7 * pw),
                               sharex=True, sharey=True, squeeze=False)
    axes = [a for row in axgrid for a in row]
    for k, ax in enumerate(axes):
        if k >= len(times):
            ax.set_visible(False)
            continue
        tv, _, ue = bundles[0]["snapshots"][k]
        ax.plot(bundles[0]["x"], ue, color="black", ls=(0, (4, 2)), lw=1.0,
                zorder=5)
        for i, b in enumerate(bundles):
            ax.plot(b["x"], b["snapshots"][k][1],
                    **style_kw(b["run"], b.get("color") or _col(i), linewidth=1.2))
        ax.set_title(f"$t = {tv:g}$", fontsize=plt.rcParams["font.size"] - 1)
        if k % ncols == 0:
            ax.set_ylabel("$u$")
        if k // ncols == rows - 1:
            ax.set_xlabel("$x$")
    fig.tight_layout()
    handles = [Line2D([], [], color="black", lw=1.0, ls=(0, (4, 2)))]
    labels = ["exact"]
    for i, b in enumerate(bundles):
        kw = style_kw(b["run"], b.get("color") or _col(i), linewidth=1.2)
        kw.pop("markevery", None)
        handles.append(Line2D([], [], **kw))
        labels.append(run_label(b["run"]))
    fig._data_axes = [a for a in axes if a.get_visible()]
    fig._hl = (handles, labels)
    place_legend(fig, "auto")
    return fig


b_ok = _compare_grids_ok


STATS: list = []

STAT_COLS = (("rel_l2", "rel L2"), ("rel_linf", "rel Linf"), ("rel_l1", "rel L1"),
             ("rel_h1", "rel H1 semi"), ("max_err", "max |err|"), ("rmse", "rmse"),
             ("bc_err", "BC max |err|"), ("ic_err", "IC max |err|"),
             ("res_rms", "residual rms"), ("res_max", "residual max"))


def _stat_row(b, problem):
    row = {"run": b["run"].label, "problem": problem,
           "model": b.get("model_desc", "model")}
    for k, _ in STAT_COLS:
        v = b.get(k)
        row[k] = float(v) if isinstance(v, (int, float, np.floating)) and np.isfinite(v) else None
    return row


def stats_csv(stats) -> str:
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["run", "problem", "model"] + [k for k, _ in STAT_COLS])
    for s in stats:
        w.writerow([s.get("run", ""), s.get("problem", ""), s.get("model", "")]
                   + ["" if s.get(k) is None else f"{s[k]:.6e}" for k, _ in STAT_COLS])
    return out.getvalue()


def _flag(spec, key, default=True) -> bool:
    v = spec.get(key)
    if v is None or v == "":
        return default
    if isinstance(v, str):
        return v.strip().lower() not in ("0", "false", "off", "no")
    return bool(v)


def build_solution_figs(sel_runs, spec: dict):
    NOTES.clear()
    STATS.clear()
    begin_build(spec)
    sel_runs = [r for r in sel_runs if not run_hidden(r)]
    res = int(_f(spec.get("resolution")) or 0)
    times = None
    raw_times = str(spec.get("times") or "").strip()
    if raw_times:
        try:
            times = [float(s) for s in raw_times.replace(";", ",").split(",") if s.strip()]
        except ValueError:
            note(f"couldn't parse times {raw_times!r}; using defaults")
    width = _f(spec.get("width_in")) or TEXT_W
    compare = spec.get("sol_layout") == "compare"
    show_res = _flag(spec, "sol_residual", True)
    show_errt = _flag(spec, "sol_err_t", True)
    show_hist = _flag(spec, "sol_history", True)
    conv_key = str(spec.get("conv_key") or "off").strip() or "off"
    figs, oned, groups, order = [], [], {}, []
    by_problem: dict = {}
    every = []
    for run in sel_runs:
        try:
            b = get_solution_bundle(run, res, times)
        except SolutionError as exc:
            note(f"{run.label}: {exc}")
            continue
        except Exception as exc:
            note(f"{run.label}: {type(exc).__name__}: {exc}")
            continue
        problem = detect_problem(run) or "custom"
        b["color"] = _style_of(run).get("color") or _col(len(every))
        STATS.append(_stat_row(b, problem))
        by_problem.setdefault(problem, []).append(b)
        every.append(b)
        parts = [f"{k} {b[nk]:.2e}" for nk, k in
                 (("rel_l2", "rel L2"), ("rel_linf", "rel Linf"), ("rel_h1", "rel H1"),
                  ("max_err", "max|err|"), ("bc_err", "BC"), ("res_rms", "residual rms"))
                 if isinstance(b.get(nk), (int, float))]
        note(f"{run.label}: {b.get('model_desc', 'model')}"
             + (" · " + " · ".join(parts) if parts else ""))
        if b["kind"] == "1d":
            oned.append(b)
        elif b["kind"] in ("2d", "xt"):
            key = (problem, b["kind"])
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(b)
        else:
            note(f"{run.label}: unknown bundle kind {b['kind']!r}")

    def per_run_figs(b):
        run = b["run"]
        if b["kind"] == "2d":
            return [(f"{run.name}_solution2d",
                     fig_field_triptych(b, width, "$x$", "$y$", show_res))]
        return [(f"{run.name}_spacetime",
                 fig_field_triptych(b, width, "$x$", "$t$", show_res)),
                (f"{run.name}_snapshots", fig_burgers_snapshots(b, width))]

    for key in order:
        problem, kind = key
        bunch = groups[key]
        xlab, ylab = ("$x$", "$t$") if kind == "xt" else ("$x$", "$y$")
        if compare and len(bunch) >= 2 and b_ok(bunch):
            figs.append((f"{problem}_fields", fig_fields_compare(bunch, width, xlab, ylab)))
            figs.append((f"{problem}_errors", fig_errors_compare(bunch, width, xlab, ylab)))
            if show_res:
                f = fig_errors_compare(bunch, width, xlab, ylab, field="residual")
                if f is not None:
                    figs.append((f"{problem}_residuals", f))
            if kind == "xt":
                figs.append((f"{problem}_snapshots", fig_snapshots_compare(bunch, width)))
        else:
            if compare and len(bunch) >= 2:
                note(f"{problem}: grids/domains differ across the selected runs — "
                     "showing one figure per run instead")
            for b in bunch:
                figs.extend(per_run_figs(b))
        if show_errt and kind == "xt":
            f = fig_error_vs_time(bunch, width, show_res)
            if f is not None:
                figs.append((f"{problem}_error_vs_t", f))
    if oned:
        figs.insert(0, ("solution_1d", fig_solution_1d(oned, width, show_res)))

    if show_hist and every:
        f = fig_error_history(every, width)
        if f is not None:
            figs.append(("error_history", f))

    if conv_key != "off":
        for problem, bunch in by_problem.items():
            if len(bunch) < 2:
                note(f"{problem}: a convergence plot needs at least two runs of the "
                     "same problem")
                continue
            key = conv_key
            if key == "auto":
                cands = _varying_numeric_keys([b["run"] for b in bunch])
                if len(cands) == 1:
                    key = cands[0]
                elif not cands:
                    note(f"{problem}: no numeric config key varies across the selected "
                         "runs — nothing to plot convergence against")
                    continue
                else:
                    note(f"{problem}: several config keys vary ({', '.join(cands)}) — "
                         "pick one under 'convergence vs'")
                    continue
            f = fig_convergence(bunch, key, width, problem)
            if f is not None:
                figs.append((f"{problem}_convergence_vs_{key}", f))

    zoom = spec.get("zoom") if isinstance(spec.get("zoom"), dict) else {}
    for tag, f in figs:
        apply_adjustments(f, spec)
        apply_zoom(f, zoom.get(tag))
    return figs


HELPERS = {
    "find_checkpoint": find_checkpoint,
    "load_checkpoint_layers": load_checkpoint_layers,
    "mlp_predictor": mlp_predictor,
    "mlp_derivatives": mlp_derivatives,
    "describe_layers": describe_layers,
    "exact_burgers": exact_burgers,
    "exact_poisson1d": exact_poisson1d,
    "exact_poisson2d": exact_poisson2d,
    "exact_helmholtz2d": exact_helmholtz2d,
    "exact_heat1d": exact_heat1d,
    "exact_wave1d": exact_wave1d,
    "hard_mode_of": hard_mode_of,
    "hard_ansatz": hard_ansatz,
    "harden": harden,
    "SolutionError": SolutionError,
    "np": np,
}

SOLUTIONS_TEMPLATE = '''"""Custom model loading / exact solutions for compare_runs.py.

Define get_solution(run, helpers) below. Return None to fall back to the
built-in handling (auto-detected Poisson/Burgers benchmarks with a plain-MLP
checkpoint next to the run JSON); return a bundle dict to take over:

  1D steady:        {"kind": "1d", "x": x, "pred": u, "exact": u_ex}
  space-time (x,t): {"kind": "xt", "x": x, "t": t, "pred": U, "exact": U_ex,
                     "snapshots": [(t_k, u_pred_k, u_exact_k), ...]}
  2D steady (x,y):  {"kind": "2d", "x": x, "y": y, "pred": U, "exact": U_ex}

Optionally add "residual": R (same shape as "pred") — the PDE residual of
your model on the grid — and the Solution view will plot it and report its
rms/max alongside the error norms. For a plain MLP,
h["mlp_derivatives"](layers, activation) gives d(pts, direction) ->
(u, u_v, u_vv) with exact derivatives, e.g. u_xx = d(pts, (1, 0))[2].

run has .path, .name, .label, .config, .history. helpers gives you the
built-ins: find_checkpoint, load_checkpoint_layers, mlp_predictor,
mlp_derivatives, exact_burgers(x, t, nu), exact_poisson1d(x),
exact_poisson2d(x, y), exact_helmholtz2d, exact_heat1d, exact_wave1d, np.
"""


def get_solution(run, h):
    np = h["np"]

    # Example: a Poisson 1D problem with a different forcing than the default
    # if run.config.get("problem") == "poisson1d_cos":
    #     layers = h["load_checkpoint_layers"](h["find_checkpoint"](run))
    #     net = h["mlp_predictor"](layers, run.config.get("activation", "tanh"))
    #     x = np.linspace(0, 1, 512)
    #     return {"kind": "1d", "x": x, "pred": net(x[:, None]),
    #             "exact": np.cos(np.pi * x)}  # <- your exact solution

    # Example: a custom problem trained with hard constraints (train.py
    # hard_constraints=...): the checkpoint is the bare network, so wrap it,
    # u = lift + distance * net. hard_ansatz takes the spatial box, the time
    # interval and the initial state as (f, f', f'') factors; harden applies
    # it to the predictor and the differentiator (residuals stay exact).
    # if run.config.get("problem") == "heat_cos":
    #     layers = h["load_checkpoint_layers"](h["find_checkpoint"](run))
    #     net, d = h["harden"](h["mlp_predictor"](layers), h["mlp_derivatives"](layers),
    #                          h["hard_ansatz"](h["hard_mode_of"](run), [(0, 1)], (0, 1),
    #                                           u0=[(np.cos, lambda x: -np.sin(x), lambda x: -np.cos(x))]))
    #     ...evaluate net / d on a grid and return a bundle...

    # Example: a model that is not a plain MLP — build it yourself:
    # if run.config.get("projection"):
    #     import torch
    #     model = MyProjectedModel(**run.config)
    #     model.load_state_dict(torch.load(h["find_checkpoint"](run),
    #                                      map_location="cpu"))
    #     ...evaluate on a grid and return a bundle...

    return None
'''


def write_solutions_template(root):
    dest = Path(root) / "solutions.py"
    if dest.exists():
        sys.exit(f"{dest} already exists — not overwriting.")
    dest.write_text(SOLUTIONS_TEMPLATE)
    print(f"Wrote {dest} — edit it to match your models and PDEs.")


APP = {"root": None, "runs": []}
RENDER_LOCK = threading.Lock()


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def apply_adjustments(fig, spec: dict):
    axes = fig._data_axes
    h = _f(spec.get("height_in"))
    if h:
        fig.set_size_inches(fig.get_size_inches()[0], h)
        eng = fig.get_layout_engine()
        if eng is None or type(eng).__name__ == "TightLayoutEngine":
            fig.tight_layout()
    v = spec.get("title")
    if v not in (None, ""):
        s = "" if str(v).strip() == "-" else tex(v)
        if len(axes) == 1:
            axes[0].set_title(s)
        else:
            fig.suptitle(s)
    for key, meth in (("xlabel", "set_xlabel"), ("ylabel", "set_ylabel")):
        v = spec.get(key)
        if v not in (None, ""):
            s = "" if str(v).strip() == "-" else tex(v)
            for a in axes:
                getattr(a, meth)(s)
    xmin, xmax = _f(spec.get("xmin")), _f(spec.get("xmax"))
    ymin, ymax = _f(spec.get("ymin")), _f(spec.get("ymax"))
    for a in axes:
        if xmin is not None or xmax is not None:
            lo, hi = a.get_xlim()
            a.set_xlim(xmin if xmin is not None else lo,
                       xmax if xmax is not None else hi)
        if ymin is not None or ymax is not None:
            lo, hi = a.get_ylim()
            a.set_ylim(ymin if ymin is not None else lo,
                       ymax if ymax is not None else hi)
    lw = _f(spec.get("line_width"))
    if lw:
        for a in axes:
            for ln in a.get_lines():
                ln.set_linewidth(lw)
    g = spec.get("grid")
    if g in ("on", "off"):
        for a in axes:
            a.grid(g == "on")
    fs = _f(spec.get("font_size"))
    if fs:
        if fs - 1 < MIN_PT and not getattr(fig, "_size_noted", False):
            fig._size_noted = True
            note(f"font size {fs:g} pt puts tick labels at {max(fs - 1, 4):g} pt, below "
                 f"\\scriptsize ({MIN_PT:g} pt) on JMLR's 11 pt page")
        for a in axes:
            a.xaxis.label.set_size(fs)
            a.yaxis.label.set_size(fs)
            a.title.set_size(fs)
            a.tick_params(labelsize=max(fs - 1, 4))
        st = getattr(fig, "_suptitle", None)
        if st is not None:
            st.set_size(fs + 1)
    ls = _f(spec.get("legend_size"))
    if ls and ls < MIN_PT and not getattr(fig, "_lsize_noted", False):
        fig._lsize_noted = True
        note(f"legend size {ls:g} pt is below \\scriptsize ({MIN_PT:g} pt) on JMLR's 11 pt page")
    place_legend(fig, spec.get("legend") or "auto", ls)


def build_figs(sel_runs, spec: dict):
    NOTES.clear()
    begin_build(spec)
    sel_runs = [r for r in sel_runs if not run_hidden(r)]
    types: dict = {}
    for r in sel_runs:
        for k, t in r.metric_types().items():
            types[k] = "list" if (t == "list" or types.get(k) == "list") else "scalar"
    metrics = [m for m in (spec.get("metrics") or []) if m in types]
    scalars = [m for m in metrics if types[m] == "scalar"]
    lists = [m for m in metrics if types[m] == "list"]
    axis = "time" if spec.get("xaxis") == "time" else "step"
    scale = spec.get("yscale") if spec.get("yscale") in ("log", "linear", "symlog") else "log"
    width = _f(spec.get("width_in")) or TEXT_W
    layout = spec.get("layout") or "grid"
    figs = []
    if scalars:
        if layout == "separate" and len(scalars) > 1:
            for m in scalars:
                figs += [(m, f)
                         for f in plot_scalars(sel_runs, [m], "overlay", axis, scale, width)]
        else:
            mode = "overlay" if (layout == "overlay" or len(scalars) == 1) else "grid"
            tag = "_".join(scalars)[:40] or "scalars"
            figs += [(tag, f)
                     for f in plot_scalars(sel_runs, scalars, mode, axis, scale, width)]
    for lm in lists:
        v = spec.get("list_view") or "auto"
        if v not in ("traj", "scatter", "spectrum"):
            v = "scatter" if ("selected" in lm.lower() or "indices" in lm.lower()) else "traj"
        figs += [(lm, f) for f in plot_list_metric(sel_runs, lm, v, axis, scale, width)]
    zoom = spec.get("zoom") if isinstance(spec.get("zoom"), dict) else {}
    for tag, f in figs:
        apply_adjustments(f, spec)
        apply_zoom(f, zoom.get(tag))
    return figs


def state_payload():
    runs_js = []
    for r in APP["runs"]:
        last = r.history[-1] if r.history else {}
        loss = last.get("loss")
        runs_js.append({
            "id": str(r.rel), "name": r.name, "label": r.label, "rel": str(r.rel),
            "points": len(r.history), "last_step": last.get("step"),
            "last_loss": loss if isinstance(loss, (int, float)) and not isinstance(loss, bool) else None,
            "mtime": r.path.stat().st_mtime if r.path.exists() else 0,
            "config": r.config, "metrics": r.metric_types(),
        })
    return {"root": str(APP["root"].resolve()), "use_tex": USE_TEX, "text_font": TEXT_FONT,
            "runs": runs_js,
            "palettes": PALETTES, "field_cmaps": list(FIELD_CMAPS), "err_cmaps": list(ERR_CMAPS)}


def _select(ids):
    ids = set(ids or [])
    return [r for r in APP["runs"] if str(r.rel) in ids]


class AppHandler(BaseHTTPRequestHandler):
    server_version = "compare-runs/3.0"

    def log_message(self, fmt, *args):
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _bytes(self, data, ctype, fname=None):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        if fname:
            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._bytes(PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/api/state":
            self._json(state_payload())
        elif self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        try:
            body = self._body()
        except Exception as exc:
            return self._json({"error": f"bad request: {exc}"}, 400)
        try:
            if self.path == "/api/rescan":
                new_root = Path(body.get("root") or APP["root"]).expanduser()
                if not new_root.is_dir():
                    return self._json({"error": f"not a directory: {new_root}"})
                with RENDER_LOCK:
                    APP["root"] = new_root
                    APP["runs"] = scan(new_root)
                    APP.pop("_solutions_mod", None)
                return self._json(state_payload())

            if self.path in ("/api/plot", "/api/solution"):
                solution = self.path == "/api/solution"
                sel = _select(body.get("ids"))
                if not sel or (not solution and not body.get("metrics")):
                    return self._json({"figures": [], "notes": []})
                with RENDER_LOCK:
                    try:
                        figs = (build_solution_figs if solution else build_figs)(sel, body)
                        dpi = min(max(int(_f(body.get("preview_dpi")) or 160), 60), 300)
                        out = []
                        for tag, f in figs:
                            buf = io.BytesIO()
                            f.savefig(buf, format="png", dpi=dpi)
                            out.append({"tag": tag,
                                        "png": "data:image/png;base64,"
                                               + base64.b64encode(buf.getvalue()).decode(),
                                        "axes": axes_geometry(f, dpi)})
                        notes = list(NOTES)
                        stats = list(STATS) if solution else []
                    finally:
                        plt.close("all")
                return self._json({"figures": out, "notes": notes, "stats": stats})

            if self.path == "/api/export":
                solution = body.get("mode") == "solution"
                sel = _select(body.get("ids"))
                if not sel or (not solution and not body.get("metrics")):
                    return self._json({"error": "select runs (and a metric) first"})
                fmt = body.get("fmt") if body.get("fmt") in ("pdf", "png", "svg") else "pdf"
                base = "".join(c for c in str(body.get("filename") or "figure")
                               if c.isalnum() or c in "-_.") or "figure"
                with RENDER_LOCK:
                    try:
                        figs = (build_solution_figs if solution else build_figs)(sel, body)
                        if not figs:
                            return self._json({"error": "nothing to plot"})
                        if len(figs) == 1:
                            buf = io.BytesIO()
                            figs[0][1].savefig(buf, format=fmt)
                            data, fname = buf.getvalue(), f"{base}.{fmt}"
                            ctype = {"pdf": "application/pdf", "png": "image/png",
                                     "svg": "image/svg+xml"}[fmt]
                        else:
                            zbuf = io.BytesIO()
                            with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
                                for tag, f in figs:
                                    b = io.BytesIO()
                                    f.savefig(b, format=fmt)
                                    z.writestr(f"{base}_{tag}.{fmt}", b.getvalue())
                                if solution and STATS:
                                    z.writestr(f"{base}_error_norms.csv", stats_csv(STATS))
                            data, fname, ctype = zbuf.getvalue(), f"{base}.zip", "application/zip"
                    finally:
                        plt.close("all")
                return self._bytes(data, ctype, fname)

            self._json({"error": "not found"}, 404)
        except BrokenPipeError:
            pass
        except Exception as exc:
            try:
                self._json({"error": f"{type(exc).__name__}: {exc}"})
            except Exception:
                pass


def run_server(args):
    root = Path(args.root or ".").expanduser()
    if not root.is_dir():
        sys.exit(f"Not a directory: {root}")
    APP["root"] = root
    APP["runs"] = scan(root)
    srv = ThreadingHTTPServer((args.host, args.port), AppHandler)
    srv.daemon_threads = True
    shown_host = "localhost" if args.host in ("0.0.0.0", "127.0.0.1") else args.host
    url = f"http://{shown_host}:{args.port}"
    print(f"Scanned {root.resolve()} — found {len(APP['runs'])} run file(s).")
    print(f"Run browser: {url}   (Ctrl+C to stop; use --cli for the terminal mode)")
    if args.host in ("127.0.0.1", "localhost"):
        print(f"  on a cluster, forward the port first:  ssh -L {args.port}:localhost:{args.port} user@host")
    else:
        print("  note: bound to a non-local address — anyone who can reach it can see your runs")
    if not args.no_browser and args.host in ("127.0.0.1", "localhost"):
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


def main():
    global VIEWER
    ap = argparse.ArgumentParser(
        description="Browse, filter, plot, and export training-run JSON logs "
                    "(browser app by default; --cli for the terminal prompt).")
    ap.add_argument("root", nargs="?", default=".",
                    help="directory to scan (default: current directory)")
    ap.add_argument("--cli", action="store_true",
                    help="use the original terminal prompt instead of the browser app")
    ap.add_argument("--host", default="127.0.0.1",
                    help="app bind address (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8000, help="app port (default: 8000)")
    ap.add_argument("--no-browser", action="store_true",
                    help="don't auto-open the browser")
    ap.add_argument("--init-solutions", action="store_true",
                    help="write a solutions.py template next to ROOT and exit")
    ap.add_argument("--viewer", default=VIEWER,
                    help="(--cli) command run on a PNG to display it in the terminal "
                         "(default: 'see', or $PLOT_VIEWER)")
    ap.add_argument("--no-tex", action="store_true",
                    help="skip real LaTeX text rendering even if latex is installed")
    ap.add_argument("--hard", action="append", default=[], metavar="RUN[=MODE]",
                    help="(Solution view) evaluate every run whose name or path contains "
                         "RUN with its boundary/initial conditions built into the model, "
                         "u = lift + distance * net, as trained with train.py "
                         "hard_constraints; MODE is both (default), boundary, initial or "
                         "none. Runs whose config records hard_constraints need no flag; "
                         "the Series table can override either per run. Repeatable.")
    args = ap.parse_args()
    for item in args.hard:
        key, _, mode = item.partition("=")
        mode = (mode or "both").strip().lower()
        if not key.strip() or mode not in HARD_MODES:
            sys.exit(f"--hard {item!r}: expected RUN or RUN=MODE with MODE one of "
                     f"{', '.join(HARD_MODES)}")
        HARD_OVERRIDES[key.strip()] = mode
    if args.init_solutions:
        write_solutions_template(Path(args.root).expanduser())
        return
    VIEWER = args.viewer
    setup_style(want_tex=not args.no_tex)
    if args.cli:
        cli_main(args)
    else:
        run_server(args)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>compare runs</title>
<style>
:root{--acc:#0072B2;--bd:#dfe3e8;--mut:#6b7280}
*{box-sizing:border-box}
body{margin:0;font:14px/1.45 -apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;background:#f4f6f8;color:#1f2937}
#app{display:flex;min-height:100vh}
aside{width:370px;min-width:310px;background:#fff;border-right:1px solid var(--bd);padding:14px;overflow-y:auto;height:100vh;position:sticky;top:0}
main{flex:1;padding:16px 20px;max-width:1150px}
h1{font-size:17px;margin:0 0 10px;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.badge{font-size:11px;padding:2px 7px;border-radius:9px;background:#e8f1f8;color:var(--acc);font-weight:600}
.badge.warn{background:#fdf3e7;color:#b45309}
input,select,button{font:inherit}
input[type=text],input[type=number],select{border:1px solid var(--bd);border-radius:6px;padding:5px 8px;background:#fff;width:100%}
button{border:1px solid var(--bd);background:#fff;border-radius:6px;padding:5px 10px;cursor:pointer;white-space:nowrap}
button:hover{border-color:var(--acc);color:var(--acc)}
button.pri{background:var(--acc);border-color:var(--acc);color:#fff}
button.pri:hover{color:#fff;filter:brightness(1.07)}
.row{display:flex;gap:6px;margin:8px 0}
.row>*{flex:1}
.small{font-size:12px;color:var(--mut)}
#count{font-size:12px;color:var(--mut);margin:6px 0 2px}
#runlist{margin-top:6px}
.run{display:flex;gap:8px;padding:7px 8px;border:1px solid var(--bd);border-radius:8px;margin-bottom:6px;background:#fff;align-items:flex-start}
.run.on{border-color:var(--acc);background:#f4f9fd}
.run input{margin-top:3px}
.rname{font-weight:600;cursor:pointer;word-break:break-all}
.rname:hover{color:var(--acc);text-decoration:underline}
.rmeta{font-size:11.5px;color:var(--mut);font-family:ui-monospace,Menlo,Consolas,monospace;word-break:break-all}
fieldset{border:1px solid var(--bd);border-radius:10px;background:#fff;margin:0 0 14px;padding:10px 12px}
legend{font-size:12px;font-weight:700;color:var(--mut);text-transform:uppercase;letter-spacing:.04em;padding:0 4px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px 12px}
.grid label{display:block;font-size:11.5px;color:var(--mut);margin-bottom:2px}
.mchip{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--bd);border-radius:16px;padding:4px 10px;margin:0 6px 6px 0;cursor:pointer;background:#fff;user-select:none}
.mchip.on{border-color:var(--acc);background:#e8f1f8;color:#0b5687}
.tt{font-size:10px;border-radius:8px;padding:1px 6px;background:#eef1f4;color:var(--mut)}
.mchip.on .tt{background:#d7e7f4}
.fig{background:#fff;border:1px solid var(--bd);border-radius:10px;padding:10px;margin-bottom:14px}
.fig img{max-width:100%;height:auto;display:block;margin:auto}
.fig .cap{font-size:12px;color:var(--mut);font-family:ui-monospace,Menlo,Consolas,monospace;margin-bottom:6px}
#notes{color:#b45309;font-size:13px;white-space:pre-line;margin:6px 0}
#status{font-size:12.5px;color:var(--mut)}
dialog{border:1px solid var(--bd);border-radius:10px;max-width:820px;width:92%;padding:0}
dialog::backdrop{background:rgba(15,23,42,.35)}
.mhead{display:flex;justify-content:space-between;align-items:center;padding:10px 14px;border-bottom:1px solid var(--bd)}
#mbody{padding:12px 14px;max-height:70vh;overflow:auto}
#mbody pre{font:12px ui-monospace,Menlo,Consolas,monospace;white-space:pre-wrap;margin:0}
table.diff{border-collapse:collapse;font-size:12.5px;width:100%}
table.diff th,table.diff td{border:1px solid var(--bd);padding:4px 8px;text-align:left;font-family:ui-monospace,Menlo,Consolas,monospace;vertical-align:top}
table.diff th{background:#f4f6f8}
.hint{color:var(--mut);padding:36px 20px;text-align:center;border:1px dashed var(--bd);border-radius:10px;background:#fff}
.fl{margin:6px 0}
.fl label{font-size:11.5px;color:var(--mut);display:block}
.foot{margin-top:14px;font-size:11.5px;color:var(--mut)}
.row.wrap{flex-wrap:wrap;gap:6px 18px}
table.ser{border-collapse:collapse;font-size:12.5px;width:100%}
table.ser th,table.ser td{border-bottom:1px solid var(--bd);padding:3px 6px;text-align:left;vertical-align:middle}
table.ser th{font-weight:600;color:var(--mut);font-size:11.5px}
table.ser td.rlab{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px;word-break:break-all;max-width:220px}
table.ser input[type=color]{width:34px;height:22px;padding:0;border:1px solid var(--bd);border-radius:4px;background:none;cursor:pointer}
table.ser input[type=number]{width:64px}
table.ser input[type=text]{min-width:120px}
table.ser select{width:auto}
table.ser button.s-reset{padding:1px 6px;font-size:12px}
.swatches{display:inline-flex;gap:3px;vertical-align:middle;margin-left:8px}
.sw{width:14px;height:14px;border-radius:3px;border:1px solid rgba(0,0,0,.15);display:inline-block}
.imgwrap{position:relative;cursor:crosshair;user-select:none}
.zoombox{position:absolute;border:1px dashed var(--acc);background:rgba(0,114,178,.12);display:none;pointer-events:none}
.fig .cap{display:flex;gap:14px;align-items:baseline;flex-wrap:wrap}
.fig .cap .coord{color:#0b5687;min-width:200px}
.fig .cap .zhint{margin-left:auto;font-family:-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif}
.fig .cap a{color:var(--acc);text-decoration:none}
.fig .cap a:hover{text-decoration:underline}
.fig .cap .zoomed{color:#b45309}
.row.wrap>*{flex:0 0 auto}
label.chk{display:inline-flex;align-items:center;gap:6px;font-size:12.5px;cursor:pointer}
#stats{margin:6px 0 14px}
#stats .stathead{display:flex;justify-content:space-between;align-items:center;margin:0 0 6px;font-size:12.5px}
#stats table.diff{background:#fff}
#stats td.num{text-align:right;white-space:nowrap}
</style>
</head>
<body>
<div id="app">
<aside>
  <h1>compare runs <span id="texbadge" class="badge">…</span></h1>
  <div class="row"><input type="text" id="root" title="root directory"><button id="rescan">Rescan</button></div>
  <input type="text" id="search" placeholder="search name or path…">
  <div id="filters"></div>
  <div class="row">
    <select id="sort">
      <option value="name">sort: name</option>
      <option value="path">sort: path</option>
      <option value="loss">sort: last loss ↑</option>
      <option value="points">sort: points ↓</option>
      <option value="mtime">sort: modified ↓</option>
    </select>
  </div>
  <div class="row"><button id="btnAll">All shown</button><button id="btnNone">None</button><button id="btnInv">Invert</button></div>
  <div id="count"></div>
  <div id="runlist"></div>
  <button id="btnDiff" style="width:100%">Diff selected configs</button>
  <div class="foot">Over SSH: <code>ssh -L 8000:localhost:8000 user@host</code>, then open localhost:8000. Click a run name for its full config.</div>
</aside>
<main>
  <div class="row" style="margin:0 0 12px;max-width:340px">
    <button id="tabMetrics" class="pri">Metrics</button>
    <button id="tabSolution">Solution</button>
  </div>
  <fieldset id="metbox"><legend>Metrics</legend><div id="metrics"><span class="small">select runs on the left</span></div></fieldset>
  <fieldset><legend>Plot</legend>
    <div class="grid">
      <div id="xwrap"><label>x-axis</label><select id="xaxis"><option value="step">step</option><option value="time">wall-clock time</option></select></div>
      <div id="ywrap"><label>y-scale</label><select id="yscale"><option value="log">log</option><option value="linear">linear</option><option value="symlog">symlog</option></select></div>
      <div id="layoutwrap"><label>scalar layout</label><select id="layout"><option value="grid">panel grid</option><option value="overlay">one shared axes</option><option value="separate">separate figures</option></select></div>
      <div id="lviewwrap"><label>list metric view</label><select id="lview"><option value="auto">auto</option><option value="traj">trajectories</option><option value="scatter">scatter</option><option value="spectrum">spectrum</option></select></div>
      <div><label>figure width (JMLR)</label><select id="wsel"><option value="6">text width · 6.0 in</option><option value="4.8">0.8 text width · 4.8 in</option><option value="2.9">half width · 2.9 in (two side by side)</option><option value="custom">custom…</option></select></div>
      <div id="wcwrap" style="display:none"><label>custom width (in)</label><input type="number" id="wcustom" step="0.1" value="6"></div>
      <div><label>height (in)</label><input type="number" id="hin" step="0.1" placeholder="auto"></div>
    </div>
  </fieldset>
  <fieldset id="solbox" style="display:none"><legend>Solution</legend>
    <div class="grid">
      <div><label>runs</label><select id="slayout"><option value="per_run">one figure per run</option><option value="compare">side by side + shared exact</option></select></div>
      <div><label>grid resolution</label><input type="number" id="sres" placeholder="auto"></div>
      <div><label>snapshot times</label><input type="text" id="stimes" placeholder="auto · e.g. 0, .25, .5, .75, 1"></div>
      <div><label>convergence vs</label><select id="convkey"><option value="off">off</option><option value="auto">auto</option></select></div>
      <div><label>field colormap</label><select id="cmapf"></select></div>
      <div><label>error / residual colormap</label><select id="cmape"></select></div>
    </div>
    <div class="row wrap">
      <label class="chk"><input type="checkbox" id="sresid" checked> PDE residual panels</label>
      <label class="chk"><input type="checkbox" id="serrt" checked> error vs time (x–t problems)</label>
      <label class="chk"><input type="checkbox" id="shist" checked> logged error history</label>
    </div>
    <div class="small">Loads each selected run's trained model (same-stem checkpoint next to the run JSON, or model/checkpoint/best.* in the run&#39;s own folder, or config["checkpoint"]) and plots prediction vs exact: overlaid curves + pointwise error + PDE residual for 1D, space–time field + shock snapshots for Burgers, exact/prediction/error/residual heatmaps for 2D. The <b>residual</b> is the PDE operator applied to the trained net with exact derivatives (no finite differences), so it shows where the equation itself is violated. The <b>error-norm table</b> (rel L², L¹, L∞, discrete H¹ seminorm, max |err|, rmse, boundary/initial-condition errors, residual rms/max) appears under the notes and goes into the export zip as CSV. <b>Error vs time</b> shows the per-slice error growing (or not) through the dynamics; <b>error history</b> is the logged l2_error-type metric vs step with the recomputed value marked at the end. <b>Convergence vs</b> plots the final norms against a numeric config key that differs between the selected runs (collocation points, width, epochs, …) on log–log axes with fitted slopes — the observed convergence order; <i>auto</i> uses the key if exactly one varies. Custom problems/models: run <code>--init-solutions</code> and edit solutions.py (return "residual" in the bundle to get residual diagnostics).</div>
  </fieldset>
  <fieldset id="serbox"><legend>Series</legend>
    <div class="row" style="align-items:center;margin-top:2px">
      <div style="flex:0 0 auto"><label class="small">palette</label></div>
      <div style="flex:0 0 160px"><select id="palette"></select></div>
      <div style="flex:1"><span id="swatches" class="swatches"></span></div>
      <div style="flex:0 0 auto"><button id="btnStyleReset">reset all styles</button></div>
    </div>
    <div id="series"></div>
    <div class="small">Per run: show/hide, colour, line style (auto = solid, dashed for "sto" runs, dotted for "proj" runs), width, marker, the legend label, and — for the Solution view — <b>hard constraints</b>: the boundary/initial conditions built into that run's model, evaluated as u = lift + distance · net. <i>auto</i> follows the run's config (train.py <code>hard_constraints</code>, or a <code>--hard</code> flag); pick a mode to force it for one run. Untouched colours follow the palette; the ↺ button returns one run to its defaults.</div>
  </fieldset>
  <fieldset><legend>Adjust</legend>
    <div class="grid">
      <div><label>legend</label><select id="legend">
        <option value="auto">auto (never on data)</option><option value="out">above the axes</option>
        <option value="right">outside right</option><option value="best">best (inside)</option>
        <option value="upper right">upper right</option><option value="upper left">upper left</option>
        <option value="lower right">lower right</option><option value="lower left">lower left</option>
        <option value="center left">center left</option><option value="center right">center right</option>
        <option value="off">off</option></select></div>
      <div><label>legend size (pt)</label><input type="number" id="lsize" step="0.5" placeholder="9"></div>
      <div><label>font size (pt)</label><input type="number" id="fsize" step="0.5" placeholder="10"></div>
      <div><label>line width</label><input type="number" id="lw" step="0.1" placeholder="1.3"></div>
      <div><label>grid</label><select id="gridsel"><option value="">default</option><option value="on">on</option><option value="off">off</option></select></div>
      <div><label>title</label><input type="text" id="title" placeholder='default · "-" clears'></div>
      <div><label>x label</label><input type="text" id="xlabel" placeholder='default · "-" clears'></div>
      <div><label>y label</label><input type="text" id="ylabel" placeholder='default · "-" clears'></div>
      <div><label>x min</label><input type="number" id="xmin" step="any" placeholder="auto"></div>
      <div><label>x max</label><input type="number" id="xmax" step="any" placeholder="auto"></div>
      <div><label>y min</label><input type="number" id="ymin" step="any" placeholder="auto"></div>
      <div><label>y max</label><input type="number" id="ymax" step="any" placeholder="auto"></div>
      <div><label>zoom</label><button id="btnZoom" style="width:100%" disabled>no panel zoomed</button></div>
    </div>
    <div class="small">Defaults follow JMLR's 11 pt page: 10 pt labels, 9 pt ticks and legend; going below 8 pt is flagged in the notes. Limits above apply to every panel. For one panel, <b>drag a box on the preview</b> to zoom it (double-click the panel to undo, or reset here); the caption shows the data coordinates under the cursor.</div>
  </fieldset>
  <fieldset><legend>Export</legend>
    <div class="row" style="align-items:center">
      <input type="text" id="fname" value="figure" style="max-width:240px">
      <button class="pri" id="btnPdf">PDF</button>
      <button id="btnPng">PNG</button>
      <button id="btnSvg">SVG</button>
      <span id="status"></span>
    </div>
    <div class="small">Exports the exact camera-ready file (vector PDF/SVG, 300 dpi PNG). Several figures download as a zip. Figures are drawn at their final JMLR width, so include them at that width and the fonts land at the size shown here: <code>\includegraphics[width=\textwidth]{figure.pdf}</code> for 6.0 in, <code>width=0.8\textwidth</code> for 4.8 in, <code>width=0.48\textwidth</code> for 2.9 in (side by side).</div>
  </fieldset>
  <div id="notes"></div>
  <div id="stats"></div>
  <div id="figs"><div class="hint">Select at least one run and one metric — the preview renders automatically.</div></div>
</main>
</div>
<dialog id="modal"><div class="mhead"><b id="mtitle"></b><button id="mclose">close</button></div><div id="mbody"></div></dialog>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let S={runs:[],sel:new Set(),metrics:new Set(),filters:{},view:'metrics',stats:[],styles:{},zoom:{},palettes:{}};
let timer=null;

async function getState(){const r=await fetch('/api/state');apply(await r.json());}
function apply(st){
  S.root=st.root;S.runs=st.runs;S.use_tex=st.use_tex;
  S.sel=new Set([...S.sel].filter(id=>st.runs.some(r=>r.id===id)));
  $('root').value=st.root;
  const b=$('texbadge');
  b.textContent=st.use_tex?'LaTeX · Computer Modern':((st.text_font||'fallback')+' · no LaTeX');
  b.className='badge'+(st.use_tex?'':' warn');
  S.palettes=st.palettes||{};
  fillSelect($('palette'),Object.keys(S.palettes),'okabe-ito');
  fillSelect($('cmapf'),st.field_cmaps||['auto'],'auto');
  fillSelect($('cmape'),st.err_cmaps||['magma'],'magma');
  drawSwatches();
  buildFilters();drawRuns();drawMetrics();schedule();
}
function fillSelect(sel,opts,dflt){
  const cur=sel.value;sel.innerHTML='';
  for(const o of opts)sel.appendChild(new Option(o,o));
  sel.value=opts.includes(cur)?cur:dflt;
}
function drawSwatches(){
  const pal=S.palettes[$('palette').value]||[];
  $('swatches').innerHTML=pal.map(c=>'<span class="sw" style="background:'+esc(c)+'" title="'+esc(c)+'"></span>').join('');
}

function buildFilters(){
  const box=$('filters');box.innerHTML='';S.filters={};
  const vals={};
  for(const r of S.runs)for(const[k,v]of Object.entries(r.config||{})){
    const s=JSON.stringify(v);(vals[k]=vals[k]||new Set()).add(s);
  }
  const keys=Object.keys(vals).filter(k=>vals[k].size>=2&&vals[k].size<=10).sort().slice(0,10);
  for(const k of keys){
    const d=document.createElement('div');d.className='fl';
    const lab=document.createElement('label');lab.textContent=k;d.appendChild(lab);
    const sel=document.createElement('select');
    sel.appendChild(new Option('any',''));
    for(const v of [...vals[k]].sort())sel.appendChild(new Option(v,v));
    sel.onchange=()=>{if(sel.value)S.filters[k]=sel.value;else delete S.filters[k];drawRuns();};
    d.appendChild(sel);box.appendChild(d);
  }
  if(!keys.length){box.innerHTML='<div class="small">no varying config keys to filter on</div>';}
}

function visible(){
  const q=$('search').value.trim().toLowerCase();
  let rs=S.runs.filter(r=>{
    if(q&&!((r.label+' '+r.rel).toLowerCase().includes(q)))return false;
    for(const[k,v]of Object.entries(S.filters))
      if(JSON.stringify((r.config||{})[k])!==v)return false;
    return true;
  });
  const s=$('sort').value;
  const key={name:r=>r.label.toLowerCase(),path:r=>r.rel,
             loss:r=>r.last_loss==null?Infinity:r.last_loss,
             points:r=>-r.points,mtime:r=>-r.mtime}[s];
  rs.sort((a,b)=>{const x=key(a),y=key(b);return x<y?-1:x>y?1:0;});
  return rs;
}

function drawRuns(){
  const rs=visible();const box=$('runlist');box.innerHTML='';
  for(const r of rs){
    const d=document.createElement('div');d.className='run'+(S.sel.has(r.id)?' on':'');
    const cb=document.createElement('input');cb.type='checkbox';cb.checked=S.sel.has(r.id);
    cb.onchange=()=>{if(cb.checked)S.sel.add(r.id);else S.sel.delete(r.id);
      d.className='run'+(cb.checked?' on':'');drawMetrics();updCount(rs.length);schedule();};
    const info=document.createElement('div');
    const loss=r.last_loss==null?'—':Number(r.last_loss).toExponential(2);
    info.innerHTML='<div class="rname">'+esc(r.label)+'</div>'
      +'<div class="rmeta">'+r.points+' pts · step '+(r.last_step==null?'—':r.last_step)
      +' · loss '+loss+'<br>'+esc(r.rel)+'</div>';
    info.querySelector('.rname').onclick=()=>showConfig(r);
    d.append(cb,info);box.appendChild(d);
  }
  updCount(rs.length);
}
function updCount(shown){$('count').textContent=S.sel.size+' selected · '+shown+' shown · '+S.runs.length+' total';}
function selRuns(){return S.runs.filter(r=>S.sel.has(r.id));}

function drawSeries(){
  const box=$('series');const runs=selRuns();
  for(const id of Object.keys(S.styles))if(!runs.some(r=>r.id===id))delete S.styles[id];
  if(!runs.length){box.innerHTML='<span class="small">select runs on the left to style their lines</span>';return;}
  const pal=S.palettes[$('palette').value]||S.palettes['okabe-ito']||['#0072B2'];
  const opt=(list,cur)=>list.map(o=>'<option value="'+o+'"'+(o===cur?' selected':'')+'>'+o+'</option>').join('');
  const hardOf=r=>{const v=(r.config||{}).hard_constraints;return v===true?'both':(v==null||v===false)?'none':String(v);};
  let h='<table class="ser"><tr><th title="show / hide">show</th><th>run</th><th>colour</th><th>line</th><th>width</th><th>marker</th><th>legend label</th><th title="Solution view: conditions built into the model (u = lift + distance * net)">hard constraints</th><th></th></tr>';
  runs.forEach((r,i)=>{
    const st=S.styles[r.id]||{};
    const hardOpts=[['auto','auto → '+hardOf(r)],['none','none'],['boundary','boundary'],['initial','initial'],['both','both']]
      .map(o=>'<option value="'+o[0]+'"'+(o[0]===(st.hard||'auto')?' selected':'')+'>'+o[1]+'</option>').join('');
    h+='<tr data-id="'+esc(r.id)+'">'
      +'<td><input type="checkbox" class="s-show"'+(st.hide?'':' checked')+'></td>'
      +'<td class="rlab" title="'+esc(r.rel)+'">'+esc(r.label)+'</td>'
      +'<td><input type="color" class="s-color" value="'+esc(st.color||pal[i%pal.length])+'"'+(st.color?' data-set="1"':'')+' title="'+(st.color?'custom':'palette default')+'"></td>'
      +'<td><select class="s-ls">'+opt(['auto','solid','dashed','dotted','dashdot'],st.ls||'auto')+'</select></td>'
      +'<td><input type="number" class="s-lw" step="0.1" min="0.1" placeholder="default" value="'+esc(st.lw||'')+'"></td>'
      +'<td><select class="s-marker">'+opt(['none','o','s','^','v','D','x','+','*','.'],st.marker||'none')+'</select></td>'
      +'<td><input type="text" class="s-label" placeholder="'+esc(r.label)+'" value="'+esc(st.label||'')+'"></td>'
      +'<td><select class="s-hard">'+hardOpts+'</select></td>'
      +'<td><button class="s-reset" title="back to defaults">&#8635;</button></td></tr>';
  });
  box.innerHTML=h+'</table>';
  box.querySelectorAll('tr[data-id]').forEach(tr=>{
    const id=tr.dataset.id;
    const read=()=>{
      const st=S.styles[id]||{};
      st.hide=!tr.querySelector('.s-show').checked;
      const ls=tr.querySelector('.s-ls').value;st.ls=ls==='auto'?'':ls;
      st.lw=tr.querySelector('.s-lw').value||'';
      const m=tr.querySelector('.s-marker').value;st.marker=m==='none'?'':m;
      st.label=tr.querySelector('.s-label').value;
      const hd=tr.querySelector('.s-hard').value;st.hard=hd==='auto'?'':hd;
      const col=tr.querySelector('.s-color');if(col.dataset.set)st.color=col.value;
      S.styles[id]=st;schedule();
    };
    tr.querySelectorAll('input:not(.s-color),select').forEach(el=>{el.addEventListener('input',read);el.addEventListener('change',read);});
    const col=tr.querySelector('.s-color');
    const setCol=()=>{col.dataset.set='1';col.title='custom';read();};
    col.addEventListener('input',setCol);col.addEventListener('change',setCol);
    tr.querySelector('.s-reset').onclick=()=>{delete S.styles[id];drawSeries();schedule();};
  });
}

function drawMetrics(){
  drawConvKeys();drawSeries();
  const box=$('metrics');const runs=selRuns();
  if(!runs.length){box.innerHTML='<span class="small">select runs on the left to see their metrics</span>';
    S.metrics.clear();toggleCtl();return;}
  const info={};
  for(const r of runs)for(const[k,t]of Object.entries(r.metrics||{})){
    info[k]=info[k]||{type:t,count:0};info[k].count++;if(t==='list')info[k].type='list';
  }
  for(const m of[...S.metrics])if(!(m in info))S.metrics.delete(m);
  if(!S.metrics.size){
    const pick=('loss'in info)?'loss':Object.keys(info).find(k=>info[k].type==='scalar');
    if(pick)S.metrics.add(pick);
  }
  box.innerHTML='';
  for(const[k,v]of Object.entries(info)){
    const c=document.createElement('span');c.className='mchip'+(S.metrics.has(k)?' on':'');
    c.innerHTML=esc(k)+' <span class="tt">'+v.type+'</span> <span class="tt">'+v.count+'/'+runs.length+'</span>';
    c.onclick=()=>{if(S.metrics.has(k))S.metrics.delete(k);else S.metrics.add(k);
      c.classList.toggle('on');toggleCtl();schedule();};
    box.appendChild(c);
  }
  toggleCtl();
}

function numeric(v){
  if(typeof v==='boolean')return null;
  const n=typeof v==='number'?v:(typeof v==='string'&&v.trim()!==''?Number(v):NaN);
  return Number.isFinite(n)?n:null;
}
function drawConvKeys(){
  // config keys that are numeric in every selected run and not constant
  const sel=$('convkey');const cur=sel.value||'off';const runs=selRuns();const keys=[];
  if(runs.length>=2){
    const common=Object.keys(runs[0].config||{}).filter(k=>runs.every(r=>k in (r.config||{})));
    for(const k of common.sort()){
      const vals=runs.map(r=>numeric(r.config[k]));
      if(vals.every(v=>v!==null)&&new Set(vals).size>1)keys.push(k);
    }
  }
  sel.innerHTML='';
  sel.appendChild(new Option('off','off'));
  sel.appendChild(new Option(keys.length===1?('auto → '+keys[0]):(keys.length?'auto ('+keys.length+' keys vary)':'auto (nothing varies)'),'auto'));
  for(const k of keys)sel.appendChild(new Option(k,k));
  sel.value=[...sel.options].some(o=>o.value===cur)?cur:'off';
}
const STAT_COLS=[['run','run'],['problem','problem'],['model','model'],['rel_l2','rel L²'],['rel_linf','rel L∞'],['rel_l1','rel L¹'],['rel_h1','rel H¹ semi'],['max_err','max |err|'],['rmse','rmse'],['bc_err','BC max |err|'],['ic_err','IC max |err|'],['res_rms','residual rms'],['res_max','residual max']];
function drawStats(stats){
  const box=$('stats');S.stats=stats||[];
  if(!S.stats.length){box.innerHTML='';return;}
  const fmt=v=>v==null?'—':(typeof v==='number'?v.toExponential(2):esc(v));
  let h='<div class="stathead"><b>Error norms of the trained models on the evaluation grid</b><button id="btnCsv">download CSV</button></div>';
  h+='<table class="diff"><tr>'+STAT_COLS.map(c=>'<th>'+c[1]+'</th>').join('')+'</tr>';
  for(const s of S.stats)h+='<tr>'+STAT_COLS.map(c=>'<td'+(typeof s[c[0]]==='number'?' class="num"':'')+'>'+fmt(s[c[0]])+'</td>').join('')+'</tr>';
  box.innerHTML=h+'</table>';
  $('btnCsv').onclick=downloadCsv;
}
function downloadCsv(){
  const q=v=>'"'+String(v).replace(/"/g,'""')+'"';
  const lines=[STAT_COLS.map(c=>c[0]).join(',')];
  for(const s of S.stats)lines.push(STAT_COLS.map(c=>{const v=s[c[0]];return v==null?'':(typeof v==='number'?v.toExponential(6):q(v));}).join(','));
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([lines.join('\n')+'\n'],{type:'text/csv'}));
  a.download=(($('fname').value||'figure').replace(/[^\w.-]+/g,'_'))+'_error_norms.csv';
  document.body.appendChild(a);a.click();a.remove();
}

function toggleCtl(){
  const m=S.view==='metrics';
  const runs=selRuns();const t={};
  for(const r of runs)for(const[k,v]of Object.entries(r.metrics||{}))
    t[k]=(v==='list'||t[k]==='list')?'list':'scalar';
  let sc=0,li=0;
  for(const mt of S.metrics){if(t[mt]==='list')li++;else if(t[mt]==='scalar')sc++;}
  $('layoutwrap').style.display=(m&&sc>1)?'':'none';
  $('lviewwrap').style.display=(m&&li>0)?'':'none';
}
function updView(){
  const m=S.view==='metrics';
  $('tabMetrics').className=m?'pri':'';
  $('tabSolution').className=m?'':'pri';
  $('metbox').style.display=m?'':'none';
  $('solbox').style.display=m?'none':'';
  $('xwrap').style.display=m?'':'none';
  $('ywrap').style.display=m?'':'none';
  toggleCtl();schedule();
}

function spec(){
  const wsel=$('wsel').value;
  const w=wsel==='custom'?(parseFloat($('wcustom').value)||6):parseFloat(wsel);
  return{ids:[...S.sel],metrics:[...S.metrics],
    xaxis:$('xaxis').value,yscale:$('yscale').value,layout:$('layout').value,
    list_view:$('lview').value,width_in:w,height_in:$('hin').value||null,
    legend:$('legend').value,legend_size:$('lsize').value||null,
    font_size:$('fsize').value||null,line_width:$('lw').value||null,
    grid:$('gridsel').value,title:$('title').value,
    xlabel:$('xlabel').value,ylabel:$('ylabel').value,
    xmin:$('xmin').value,xmax:$('xmax').value,ymin:$('ymin').value,ymax:$('ymax').value,
    mode:S.view,sol_layout:$('slayout').value,resolution:$('sres').value||null,times:$('stimes').value,
    sol_residual:$('sresid').checked,sol_err_t:$('serrt').checked,sol_history:$('shist').checked,conv_key:$('convkey').value,
    palette:$('palette').value,styles:S.styles,zoom:S.zoom,cmap_field:$('cmapf').value,cmap_err:$('cmape').value,
    preview_dpi:170,filename:$('fname').value};
}

function schedule(){clearTimeout(timer);timer=setTimeout(render,350);}

async function render(){
  const sp=spec();const figbox=$('figs');
  if(!sp.ids.length||(S.view==='metrics'&&!sp.metrics.length)){
    figbox.innerHTML='<div class="hint">Select at least one run'+(S.view==='metrics'?' and one metric':'')+' — the preview renders automatically.</div>';
    $('notes').textContent='';drawStats(null);return;
  }
  $('status').textContent='rendering…';
  try{
    const ep=S.view==='solution'?'/api/solution':'/api/plot';
    const r=await fetch(ep,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(sp)});
    const d=await r.json();
    if(d.error){$('status').textContent='';$('notes').textContent=d.error;return;}
    $('notes').textContent=(d.notes||[]).join('\n');
    drawStats(S.view==='solution'?d.stats:null);
    figbox.innerHTML='';
    for(const f of d.figures){
      const c=document.createElement('div');c.className='fig';
      const z=S.zoom[f.tag]?Object.keys(S.zoom[f.tag]).length:0;
      c.innerHTML='<div class="cap"><span>'+esc(f.tag)+'</span><span class="coord"></span>'
        +(z?'<span class="zoomed">'+z+' panel'+(z>1?'s':'')+' zoomed</span>':'')
        +'<a class="save" download="'+esc(f.tag)+'.png" title="save this preview PNG (use Export for the camera-ready file)">save preview</a>'
        +'<span class="zhint">drag to zoom · double-click to reset</span></div>';
      c.querySelector('a.save').href=f.png;
      const wrap=document.createElement('div');wrap.className='imgwrap';
      const img=new Image();img.src=f.png;img.draggable=false;wrap.appendChild(img);
      const zb=document.createElement('div');zb.className='zoombox';wrap.appendChild(zb);
      c.appendChild(wrap);figbox.appendChild(c);
      attachZoom(wrap,img,zb,c.querySelector('.coord'),f.tag,f.axes||[]);
    }
    updZoomBtn();
    if(!d.figures.length)figbox.innerHTML='<div class="hint">Nothing to plot for this combination.</div>';
    $('status').textContent='';
  }catch(e){$('status').textContent='';$('notes').textContent='render failed: '+e;}
}

function attachZoom(wrap,img,box,coord,tag,axes){
  let start=null;
  const frac=e=>{const r=img.getBoundingClientRect();return{fx:(e.clientX-r.left)/r.width,fy:(e.clientY-r.top)/r.height};};
  const hit=(fx,fy)=>axes.findIndex(a=>fx>=a.x0&&fx<=a.x1&&fy>=a.y0&&fy<=a.y1);
  const map=(t,lim,sc)=>sc==='log'?Math.exp(Math.log(lim[0])+t*(Math.log(lim[1])-Math.log(lim[0]))):lim[0]+t*(lim[1]-lim[0]);
  const toData=(a,fx,fy)=>{
    const tx=Math.min(1,Math.max(0,(fx-a.x0)/(a.x1-a.x0)));
    const ty=Math.min(1,Math.max(0,(a.y1-fy)/(a.y1-a.y0)));
    return{x:map(tx,a.xlim,a.xscale),y:map(ty,a.ylim,a.yscale)};
  };
  const tidy=v=>+v.toPrecision(6);
  const fmt=(v,lim)=>{if(Math.abs(v)<Math.abs(lim[1]-lim[0])*1e-6)v=0;const a=Math.abs(v);return(v!==0&&(a<1e-3||a>=1e5))?v.toExponential(2):(+v.toPrecision(4)).toString();};
  const drawBox=(a,b)=>{
    const r=img.getBoundingClientRect(),w=wrap.getBoundingClientRect();
    const x0=r.left-w.left+Math.min(a.fx,b.fx)*r.width,y0=r.top-w.top+Math.min(a.fy,b.fy)*r.height;
    box.style.left=x0+'px';box.style.top=y0+'px';
    box.style.width=Math.abs(a.fx-b.fx)*r.width+'px';box.style.height=Math.abs(a.fy-b.fy)*r.height+'px';
    box.style.display='block';
  };
  wrap.addEventListener('mousemove',e=>{
    const f=frac(e);const k=start?start.k:hit(f.fx,f.fy);
    if(k<0){coord.textContent='';}else{const d=toData(axes[k],f.fx,f.fy);coord.textContent='panel '+(k+1)+':  x = '+fmt(d.x,axes[k].xlim)+'   y = '+fmt(d.y,axes[k].ylim);}
    if(start)drawBox(start,f);
  });
  wrap.addEventListener('mousedown',e=>{
    if(e.button!==0)return;const f=frac(e);const k=hit(f.fx,f.fy);if(k<0)return;
    start={fx:f.fx,fy:f.fy,k};e.preventDefault();
  });
  const finish=e=>{
    if(!start)return;const f=frac(e);const st=start;start=null;box.style.display='none';
    if(Math.abs(f.fx-st.fx)<0.01&&Math.abs(f.fy-st.fy)<0.01)return;
    const a=axes[st.k];const p=toData(a,st.fx,st.fy),q=toData(a,f.fx,f.fy);
    (S.zoom[tag]=S.zoom[tag]||{})[st.k]={xmin:tidy(Math.min(p.x,q.x)),xmax:tidy(Math.max(p.x,q.x)),ymin:tidy(Math.min(p.y,q.y)),ymax:tidy(Math.max(p.y,q.y))};
    updZoomBtn();schedule();
  };
  wrap.addEventListener('mouseup',finish);
  wrap.addEventListener('mouseleave',()=>{start=null;box.style.display='none';coord.textContent='';});
  wrap.addEventListener('dblclick',e=>{
    const f=frac(e);const k=hit(f.fx,f.fy);if(k<0||!S.zoom[tag])return;
    delete S.zoom[tag][k];if(!Object.keys(S.zoom[tag]).length)delete S.zoom[tag];
    updZoomBtn();schedule();
  });
}
function updZoomBtn(){
  const n=Object.values(S.zoom).reduce((a,z)=>a+Object.keys(z).length,0);
  const b=$('btnZoom');b.disabled=!n;b.textContent=n?('reset zoom ('+n+' panel'+(n>1?'s':'')+')'):'no panel zoomed';
}

async function doExport(fmt){
  const sp=spec();sp.fmt=fmt;
  if(!sp.ids.length||(S.view==='metrics'&&!sp.metrics.length)){$('notes').textContent='Select runs first.';return;}
  $('status').textContent='exporting…';
  const r=await fetch('/api/export',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(sp)});
  const ct=r.headers.get('Content-Type')||'';
  if(ct.includes('application/json')){
    const d=await r.json();$('status').textContent='';$('notes').textContent=d.error||'export failed';return;
  }
  const blob=await r.blob();
  const cd=r.headers.get('Content-Disposition')||'';
  const m=cd.match(/filename="([^"]+)"/);
  const a=document.createElement('a');
  a.href=URL.createObjectURL(blob);a.download=m?m[1]:('figure.'+fmt);
  document.body.appendChild(a);a.click();a.remove();
  $('status').textContent='saved '+a.download;
}

function showConfig(r){
  $('mtitle').textContent=r.label;
  $('mbody').innerHTML='<div class="small" style="margin-bottom:8px">'+esc(r.rel)+' · '+r.points+' points</div>'
    +'<pre>'+esc(JSON.stringify(r.config,null,2))+'</pre>';
  $('modal').showModal();
}

function showDiff(){
  const runs=selRuns();
  if(runs.length<2){
    $('mtitle').textContent='Config diff';
    $('mbody').innerHTML='<div class="small">Select at least two runs.</div>';
    $('modal').showModal();return;
  }
  const keys=new Set();
  for(const r of runs)Object.keys(r.config||{}).forEach(k=>keys.add(k));
  const rows=[];
  for(const k of[...keys].sort()){
    const vs=runs.map(r=>(k in (r.config||{}))?JSON.stringify(r.config[k]):'(missing)');
    if(new Set(vs).size>1)rows.push([k,...vs]);
  }
  let html;
  if(!rows.length)html='<div class="small">Configs are identical across the selection.</div>';
  else html='<table class="diff"><tr><th>key</th>'
    +runs.map(r=>'<th>'+esc(r.label)+'</th>').join('')+'</tr>'
    +rows.map(row=>'<tr>'+row.map(c=>'<td>'+esc(c)+'</td>').join('')+'</tr>').join('')+'</table>';
  $('mtitle').textContent='Config differences';$('mbody').innerHTML=html;$('modal').showModal();
}

async function rescan(){
  const r=await fetch('/api/rescan',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({root:$('root').value})});
  const d=await r.json();
  if(d.error){$('notes').textContent=d.error;return;}
  apply(d);
}

function selAll(mode){
  const ids=visible().map(r=>r.id);
  if(mode==='all')ids.forEach(id=>S.sel.add(id));
  else if(mode==='none')S.sel.clear();
  else ids.forEach(id=>{if(S.sel.has(id))S.sel.delete(id);else S.sel.add(id);});
  drawRuns();drawMetrics();schedule();
}

window.addEventListener('DOMContentLoaded',()=>{
  getState();
  $('search').addEventListener('input',drawRuns);
  $('sort').addEventListener('change',drawRuns);
  $('rescan').onclick=rescan;
  $('btnAll').onclick=()=>selAll('all');
  $('btnNone').onclick=()=>selAll('none');
  $('btnInv').onclick=()=>selAll('inv');
  $('btnDiff').onclick=showDiff;
  $('mclose').onclick=()=>$('modal').close();
  $('wsel').addEventListener('change',()=>{$('wcwrap').style.display=$('wsel').value==='custom'?'':'none';});
  const ids=['xaxis','yscale','layout','lview','wsel','wcustom','hin','legend','lsize','fsize','lw','gridsel','title','xlabel','ylabel','xmin','xmax','ymin','ymax','slayout','sres','stimes','convkey','sresid','serrt','shist'];
  for(const id of ids){$(id).addEventListener('input',schedule);$(id).addEventListener('change',schedule);}
  $('palette').addEventListener('change',()=>{drawSwatches();drawSeries();schedule();});
  for(const id of ['cmapf','cmape']){$(id).addEventListener('change',schedule);}
  $('btnStyleReset').onclick=()=>{S.styles={};drawSeries();schedule();};
  $('btnZoom').onclick=()=>{S.zoom={};updZoomBtn();schedule();};
  $('tabMetrics').onclick=()=>{S.view='metrics';updView();};
  $('tabSolution').onclick=()=>{S.view='solution';updView();};
  $('btnPdf').onclick=()=>doExport('pdf');
  $('btnPng').onclick=()=>doExport('png');
  $('btnSvg').onclick=()=>doExport('svg');
});
</script>
</body>
</html>"""


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
