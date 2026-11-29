"""Figures from saved runs: training curves, PDE solution maps, spectral diagnostics of
projected runs, and confusion matrices.

    python plots.py [x=seconds] RUN.json [RUN.json ...]   training curves
    python plots.py solution RUN.json [...]                solution maps
    python plots.py spectral RUN.json [...]                spectral diagnostics
"""
from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import train


def load_run(path: str) -> dict:
    with open(path) as handle:
        run = json.load(handle)
    run["path"] = path
    return run


def label(run: dict) -> str:
    config = run["config"]
    search = config.get("line_search", "auto")
    suffix = {"backtracking": " +bt", "wolfe": " +wolfe",
              "trust_region": " +tr"}.get(search, "")
    return config["run_name"] or f"{config['optimizer']}{suffix}"


def load_model(run: dict):
    valid = {field.name for field in __import__("dataclasses").fields(train.Config)}
    config = train.Config(**{key: value for key, value in run["config"].items()
                             if key in valid})
    train.setup(config)
    import os
    model_path = os.path.join(os.path.dirname(run["path"]), "model.pt")
    if not os.path.exists(model_path):
        model_path = run["path"].replace(".json", ".pt")
    pde = None
    if config.task in ("cifar", "mnist"):
        activation = {"relu": torch.nn.ReLU,
                      "tanh": torch.nn.Tanh}[config.activation]
        if config.task == "mnist":
            from models import MNISTMLP
            model = MNISTMLP(config.width, config.depth, config.size, activation)
        else:
            from models import CIFAR10MLP
            model = CIFAR10MLP(config.width, config.depth, config.size,
                               config.gray, activation)
    else:
        pde = train.PDES[config.task]()
        model = train.build_pinn(config, pde)
    state = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state)
    return model, pde


def curves(*runs: dict, x: str = "auto", save: str = "curves.png"):
    is_pde = "step" in runs[0]["history"][0]
    x_key = "seconds" if x == "seconds" else ("step" if is_pde else "epoch")
    loss_key = "loss" if is_pde else "train_loss"
    if is_pde and any(entry.get("full_loss") is not None
                      for run in runs for entry in run["history"]):
        loss_key = "full_loss"
    metric_key = "l2_error" if is_pde else "test_accuracy"
    metric_name = "relative L2 error" if is_pde else "test accuracy"

    panels = [(loss_key, "loss", True), (metric_key, metric_name, is_pde)]
    if loss_key == "full_loss":
        for run in runs:
            for entry in run["history"]:
                if entry.get("full_loss") is None:
                    entry["full_loss"] = entry.get("loss")
    if any(entry.get("step_size") for run in runs for entry in run["history"]):
        panels.append(("step_size", "step size taken", True))

    figure, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.6))
    for axis, (key, name, log_scale) in zip(axes, panels):
        for run in runs:
            points = [(entry[x_key], entry[key]) for entry in run["history"]
                      if entry.get(key) is not None
                      and not (log_scale and entry[key] <= 0)]
            if points:
                axis.plot(*zip(*points), label=label(run), alpha=0.85)
        axis.set_xlabel(x_key)
        axis.set_title(name)
        if log_scale:
            axis.set_yscale("log")
        axis.grid(alpha=0.3)
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(save, dpi=150)
    print("wrote", save)
    return figure


def _grid(pde, resolution: int):
    axes = [torch.linspace(low, high, resolution)
            for low, high in pde.all_bounds()]
    mesh = torch.meshgrid(*axes, indexing="ij")
    return axes, torch.stack([m.reshape(-1) for m in mesh], dim=1)


def pde_solution(model, pde, resolution: int = 128, save: str = "solution.png"):
    if pde.input_dim > 2:
        raise NotImplementedError("plotting covers 1D and 2D inputs only")
    axes_1d, points = _grid(pde, resolution)
    parameter = next(model.parameters())
    points = points.to(parameter.device, parameter.dtype)
    with torch.no_grad():
        predicted = model(points)[:, 0].cpu()
    exact = pde.exact_solution(points)
    exact = None if exact is None else exact.detach().cpu()
    residual = pde.residual(model, points.clone().requires_grad_(True))
    residual = residual.detach()[:, 0].cpu()

    if pde.input_dim == 1:
        figure, (top, bottom) = plt.subplots(2, 1, figsize=(6, 6), sharex=True)
        x = axes_1d[0]
        top.plot(x, predicted, label="PINN")
        if exact is not None:
            top.plot(x, exact[:, 0], "--", label="exact")
            bottom.plot(x, (predicted - exact[:, 0]).abs(), label="|error|")
        bottom.plot(x, residual.abs(), label="|residual|")
        bottom.set_yscale("log")
        top.set_ylabel("u")
        bottom.set_xlabel("x")
        for axis in (top, bottom):
            axis.legend()
            axis.grid(alpha=0.3)
    else:
        second_axis = "t" if pde.time_dependent else "y"
        shape = (resolution, resolution)
        fields = [("PINN u", predicted.reshape(shape))]
        if exact is not None:
            fields.append(("exact u", exact[:, 0].reshape(shape)))
            fields.append(("|error|", (predicted - exact[:, 0]).abs().reshape(shape)))
        fields.append(("|residual|", residual.abs().reshape(shape)))
        figure, axes = plt.subplots(1, len(fields), figsize=(4.2 * len(fields), 3.6))
        extent = [axes_1d[1][0], axes_1d[1][-1], axes_1d[0][0], axes_1d[0][-1]]
        for axis, (name, values) in zip(axes, fields):
            image = axis.imshow(values, origin="lower", aspect="auto",
                                extent=extent, cmap="viridis")
            figure.colorbar(image, ax=axis, shrink=0.85)
            axis.set_title(name)
            axis.set_xlabel(second_axis)
            axis.set_ylabel("x")
    figure.suptitle(type(pde).__name__)
    figure.tight_layout()
    figure.savefig(save, dpi=150)
    print("wrote", save)
    return figure


def _x_key(run: dict) -> str:
    return "step" if "step" in run["history"][0] else "epoch"


def _spectral_entries(run: dict):
    key = _x_key(run)
    return [(entry[key], entry) for entry in run["history"]
            if entry.get("eigenvalues")]


def eigenvalue_trajectories(run: dict, save: str = "eigenvalues.png"):
    entries = _spectral_entries(run)
    if not entries:
        print("no eigenvalue history in", run["path"])
        return None
    steps = [x for x, _ in entries]
    values = torch.tensor([entry["eigenvalues"] for _, entry in entries])
    figure, axis = plt.subplots(figsize=(7, 4.2))
    colors = plt.cm.viridis(torch.linspace(0, 1, values.shape[1]).numpy())
    for column in range(values.shape[1]):
        axis.plot(steps, values[:, column], color=colors[column],
                  linewidth=0.7, alpha=0.7)
    selected_x, selected_y = [], []
    for x, entry in entries:
        for index in entry.get("selected_indices") or []:
            selected_x.append(x)
            selected_y.append(entry["eigenvalues"][index])
    if selected_x:
        axis.scatter(selected_x, selected_y, s=6, color="red", zorder=3,
                     label="selected (spectrum of $B^T H B$)")
        axis.legend()
    lr = run["config"].get("lr")
    if lr:
        axis.axhline(2.0 / lr, color="black", linestyle="--", linewidth=1,
                     label="2 / lr")
        axis.legend()
    axis.set_yscale("symlog", linthresh=1e-2)
    axis.set_xlabel(_x_key(run))
    axis.set_ylabel("eigenvalue (symlog)")
    axis.set_title(f"Hessian-pool eigenvalues -- {label(run)}")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(save, dpi=150)
    print("wrote", save)
    return figure


def subspace_size(run: dict, save: str = "subspace_size.png"):
    key = _x_key(run)
    points = [(entry[key], entry["subspace_dim"]) for entry in run["history"]
              if entry.get("subspace_dim") is not None]
    if not points:
        print("no subspace history in", run["path"])
        return None
    figure, axis = plt.subplots(figsize=(7, 3.2))
    axis.plot(*zip(*points))
    axis.set_xlabel(key)
    axis.set_ylabel("subspace dimension")
    axis.set_title(f"subspace size -- {label(run)}")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(save, dpi=150)
    print("wrote", save)
    return figure


def selection_map(run: dict, save: str = "selection.png"):
    entries = [(x, entry) for x, entry in _spectral_entries(run)
               if entry.get("selected_indices")]
    if not entries:
        print("no selection history in", run["path"])
        return None
    xs, ranks, energies = [], [], []
    for x, entry in entries:
        eigenvalues = entry["eigenvalues"]
        order = sorted(range(len(eigenvalues)),
                       key=lambda i: eigenvalues[i], reverse=True)
        rank_of = {index: position + 1 for position, index in enumerate(order)}
        for index, energy in zip(entry["selected_indices"],
                                 entry["selected_energies"]):
            xs.append(x)
            ranks.append(rank_of[index])
            energies.append(energy)
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    scatter = axis.scatter(xs, ranks, c=energies, cmap="viridis", s=9,
                           vmin=0.0, vmax=max(energies))
    figure.colorbar(scatter, ax=axis, label="gradient energy fraction")
    axis.set_xlabel(_x_key(run))
    axis.set_ylabel("eigenvalue rank (1 = largest)")
    axis.invert_yaxis()
    axis.set_title(f"selected eigenvectors -- {label(run)}")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(save, dpi=150)
    print("wrote", save)
    return figure


def aligned_condition(run: dict, save: str = "condition.png"):
    key = _x_key(run)
    points = []
    for x, entry in _spectral_entries(run):
        if entry.get("aligned_condition") is not None:
            points.append((x, entry["aligned_condition"]))
            continue
        indices = entry.get("selected_indices")
        if not indices:
            continue
        magnitudes = [abs(entry["eigenvalues"][index]) for index in indices]
        points.append((x, max(magnitudes) / max(min(magnitudes), 1e-30)))
    if not points:
        print("no selection history in", run["path"])
        return None
    figure, axis = plt.subplots(figsize=(7, 3.6))
    axis.plot(*zip(*points))
    axis.set_yscale("log")
    axis.set_xlabel(key)
    axis.set_ylabel("cond(B^T H B)")
    axis.set_title(f"aligned condition number (AAC) -- {label(run)}")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(save, dpi=150)
    print("wrote", save)
    return figure


def top_rank_of(run: dict) -> int:
    config = run.get("config", {})
    return config.get("top_k") or config.get("projection_rank", 20) or 20


def top_alignment_points(run: dict) -> list[tuple[float, float]]:
    key = _x_key(run)
    rank = top_rank_of(run)
    points = []
    for entry in run["history"]:
        value = entry.get("top_alignment")
        if value is None and entry.get("top_energy") is not None:
            value = max(entry["top_energy"], 0.0) ** 0.5
        if value is None and entry.get("pool_energies") and entry.get("eigenvalues"):
            order = sorted(range(len(entry["eigenvalues"])),
                           key=lambda i: entry["eigenvalues"][i], reverse=True)
            value = max(sum(entry["pool_energies"][i] for i in order[:rank]),
                        0.0) ** 0.5
        if value is not None:
            points.append((entry[key], value))
    return points


def top_alignment(run: dict, save: str = "top_alignment.png"):
    points = top_alignment_points(run)
    if not points:
        print("no top-alignment history in", run["path"])
        return None
    rank = top_rank_of(run)
    figure, axis = plt.subplots(figsize=(7, 3.4))
    axis.plot(*zip(*points), color="darkgreen")
    axis.set_xlabel(_x_key(run))
    axis.set_ylabel(rf"$\chi_{{{rank}}}$ of batch gradient")
    axis.set_ylim(-0.02, 1.05)
    axis.set_title(f"batch-gradient alignment with the top-{rank} eigenvectors "
                   f"-- {label(run)}")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(save, dpi=150)
    print("wrote", save)
    return figure


def alignment(run: dict, save: str = "alignment.png"):
    key = _x_key(run)
    rank = top_rank_of(run)
    series = {"grad_cosine": [], "proj_grad_cosine": [],
              "curvature ratio E(S)": [],
              rf"$\chi_{{{rank}}}$ (full grad)": [],
              rf"$\chi_{{{rank}}}$ (batch grad)": []}
    for entry in run["history"]:
        x = entry[key]
        for name, label_ in (("grad_cosine", "grad_cosine"),
                             ("proj_grad_cosine", "proj_grad_cosine"),
                             ("curvature_ratio", "curvature ratio E(S)"),
                             ("full_top_alignment",
                              rf"$\chi_{{{rank}}}$ (full grad)")):
            value = entry.get(name)
            if value is not None and value == value:
                series[label_].append((x, value))
    series[rf"$\chi_{{{rank}}}$ (batch grad)"] = top_alignment_points(run)
    if not any(series.values()):
        print("no alignment history in", run["path"])
        return None
    figure, axis = plt.subplots(figsize=(7, 3.8))
    for name, points in series.items():
        if points:
            axis.plot(*zip(*points), label=name)
    axis.set_xlabel(key)
    axis.set_ylabel("cosine / fraction of gradient norm")
    values = [v for points in series.values() for _, v in points]
    axis.set_ylim(min(-0.05, min(values) - 0.05), max(1.05, max(values) + 0.05))
    axis.set_title(f"gradient alignment -- {label(run)}")
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(save, dpi=150)
    print("wrote", save)
    return figure


def spectral_diagnostics(run: dict, directory: str | None = None):
    import os
    directory = directory or os.path.dirname(run["path"])
    eigenvalue_trajectories(run, os.path.join(directory, "eigenvalues.png"))
    subspace_size(run, os.path.join(directory, "subspace_size.png"))
    selection_map(run, os.path.join(directory, "selection.png"))
    aligned_condition(run, os.path.join(directory, "condition.png"))
    alignment(run, os.path.join(directory, "alignment.png"))
    top_alignment(run, os.path.join(directory, "top_alignment.png"))


@torch.no_grad()
def cifar_confusion(model, loader, save: str = "confusion.png",
                    title: str = "CIFAR-10 confusion matrix"):
    counts = torch.zeros(10, 10, dtype=torch.long)
    parameter = next(model.parameters())
    for images, labels in loader:
        images = images.to(parameter.device, parameter.dtype)
        predictions = model(images).argmax(1).cpu()
        for true, predicted in zip(labels, predictions):
            counts[true, predicted] += 1
    figure, axis = plt.subplots(figsize=(5.5, 5))
    axis.imshow(counts, cmap="Blues")
    for row in range(10):
        for column in range(10):
            axis.text(column, row, counts[row, column].item(),
                      ha="center", va="center", fontsize=7)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(save, dpi=150)
    print("wrote", save)
    return figure


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if arguments and arguments[0] == "solution":
        import os
        for path in arguments[1:]:
            run = load_run(path)
            model, pde = load_model(run)
            if pde is None:
                raise SystemExit(f"{path} is a CIFAR run; 'solution' is for PDEs")
            pde_solution(model, pde,
                         save=os.path.join(os.path.dirname(path) or ".",
                                           "solution.png"))
    elif arguments and arguments[0] == "spectral":
        for path in arguments[1:]:
            spectral_diagnostics(load_run(path))
    else:
        x_mode = "auto"
        paths = []
        for argument in arguments:
            if argument.startswith("x="):
                x_mode = argument.partition("=")[2]
            else:
                paths.append(argument)
        if not paths:
            raise SystemExit(__doc__)
        curves(*[load_run(path) for path in paths], x=x_mode)
