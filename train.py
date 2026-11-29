"""Training driver. One Config per run, for the PINN PDEs and the MNIST/CIFAR
classifiers: builds the model, optimizer, and data, trains, logs metrics and spectra,
and saves run.json and model.pt.

    python train.py field=value ...   (e.g. task=heat optimizer=lbfgs line_search=wolfe)
"""
from __future__ import annotations

import ast
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, fields

import torch
from torch.nn import functional as F

import optimizers
import pdes
from models import (PINN, CIFAR10MLP, MNISTMLP, make_cifar10_loaders,
                    make_mnist_loaders)

PDES = {
    "poisson1d": pdes.Poisson1DSin,
    "poisson2d": pdes.Poisson2DSin,
    "helmholtz": pdes.Helmholtz2D,
    "heat": pdes.Heat1D,
    "wave": pdes.Wave1D,
    "burgers": pdes.Burgers1D,
}


@dataclass
class Config:
    task: str = "poisson1d"
    dtype: str = "float64"
    deterministic: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 0
    width: int = 32
    depth: int = 3
    optimizer: str = "adam"
    lr: float | None = None
    line_search: str = "auto"
    trust_radius: float = 1.0
    trust_eta: float = 0.1
    projection: str = "none"
    projection_coverage: float = 0.95
    projection_every: int = 10
    projection_rank: int = 20
    top_k: int | None = None
    top_das: int | None = None
    projection_gradients: int = 1
    projection_iterations: int = 10
    projection_floor: float = 1e-14
    projection_nonnegative: bool | None = None
    projection_source: str = "hessian"
    projection_role: str = "apply"
    gradient_noise: str = "none"
    hessian_batch: str = "full"
    selection_gradient: str = "batch"
    search_gradient: str = "projected"
    momentum: float = 0.0
    betas: tuple = (0.9, 0.999)
    history: int = 10
    newton_absolute: bool = False
    damping: float | None = None
    steps: int = 2000
    log_every: int = 100
    test_scale: int = 4
    n_interior: int | None = None
    n_boundary: int | None = None
    n_initial: int | None = None
    loss_weights: tuple = (1.0, 1.0, 1.0)
    hard_constraints: str = "none"
    resample: bool = False
    batching: str = "full"
    minibatch_fraction: float = 0.25
    minibatch_interior_only: bool = True
    search_loss: str = "batch"
    run_name: str = ""
    save_run: bool = True
    epochs: int = 5
    cifar_loss: str = "mse"
    activation: str = "tanh"
    batch_size: int = 10
    n_train: int = 5000
    size: int = 32
    gray: bool = False


def parse_overrides(argv: list[str]) -> Config:
    config = Config()
    valid = {field.name for field in fields(Config)}
    for argument in argv:
        key, _, raw = argument.partition("=")
        if key not in valid:
            raise SystemExit(f"unknown config field {key!r}; valid: {sorted(valid)}")
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            value = raw
        setattr(config, key, value)
    return config


PHASE_OVERRIDABLE = {
    "lr", "line_search", "damping", "momentum", "betas", "history",
    "trust_radius", "trust_eta", "newton_absolute", "projection_coverage",
    "projection_source", "projection_floor", "projection_nonnegative",
    "top_k", "top_das",
    "projection_every", "projection_role", "search_gradient",
    "selection_gradient",
    "minibatch_fraction",
}


def parse_optimizer_schedule(spec: str, total_steps: int):
    phases = []
    consumed = 0
    parts = [part.strip() for part in spec.split(",") if part.strip()]
    for position, part in enumerate(parts):
        segments = part.split(":")
        name, count, overrides = segments[0], None, {}
        for segment in segments[1:]:
            if "=" in segment:
                key, _, raw = segment.partition("=")
                if key not in PHASE_OVERRIDABLE:
                    raise SystemExit(
                        f"schedule phase '{part}': '{key}' is not a "
                        f"per-phase setting (allowed: "
                        f"{sorted(PHASE_OVERRIDABLE)})")
                try:
                    value = ast.literal_eval(raw)
                except (ValueError, SyntaxError):
                    value = raw
                overrides[key] = value
            else:
                count = int(segment)
        if position == len(parts) - 1 or count is None:
            last = total_steps
        else:
            consumed += count
            last = min(consumed, total_steps)
        phases.append((name, last, overrides))
        if last >= total_steps:
            break
    return phases


def phase_config(config: Config, overrides: dict) -> Config:
    if not overrides:
        return config
    from dataclasses import replace
    return replace(config, **overrides)


def build_optimizer(config: Config, parameters,
                    name: str | None = None) -> optimizers.Optimizer:
    name = name or config.optimizer
    if (config.projection_source != "hessian"
            and name not in ("sgd","gauss_newton", "leaky_gauss_newton", "gauss_newton_lm", "gauss_newton_cg")):
        raise SystemExit("projection_source='gauss_newton' needs a "
                         "gauss-newton-family optimizer (only they have a J)")
    common = {}
    if config.lr is not None:
        common["lr"] = config.lr
    if config.line_search != "auto":
        common["line_search"] = (None if config.line_search in ("none", "")
                                 else config.line_search)
    projection = None if config.projection in (None, "", "none") else config.projection
    common.update(projection=projection,
                  projection_coverage=config.projection_coverage,
                  projection_every=config.projection_every,
                  projection_rank=config.projection_rank,
                  projection_iterations=config.projection_iterations,
                  top_k=config.top_k,
                  top_das=config.top_das,
                  projection_role=config.projection_role,
                  selection_gradient=config.selection_gradient,
                  gradient_noise=config.gradient_noise,
                  search_gradient=config.search_gradient,
                  trust_radius=config.trust_radius, trust_eta=config.trust_eta,
                  projection_floor=config.projection_floor)
    if config.projection_nonnegative is not None:
        common["projection_nonnegative"] = config.projection_nonnegative
    damping = {} if config.damping is None else dict(damping=config.damping)
    extra = {
        "sgd": dict(momentum=config.momentum),
        "sgdHeavy": {},
        "adam": dict(betas=config.betas),
        "lbfgs": dict(history=config.history),
        "bfgs": {},
        "gauss_newton": dict(**damping,
                             projection_source=config.projection_source),
        "gauss_newton_lm": dict(**damping,
                             projection_source=config.projection_source),
        "gauss_newton_cg": dict(**damping,
                             projection_source=config.projection_source),
        "leaky_gauss_newton": dict(**damping,
                                   projection_source=config.projection_source),
        "newton": dict(**damping,
                       absolute=config.newton_absolute),
    }[name]
    return optimizers.OPTIMIZERS[name](parameters, **common, **extra)


def spectral_record(optimizer) -> dict:
    def listed(value, cast):
        return None if value is None else [cast(item) for item in value]
    aligned_condition = None
    if (optimizer.eigenvalues is not None
            and optimizer.last_selected_indices is not None):
        magnitudes = optimizer.eigenvalues[optimizer.last_selected_indices].abs()
        aligned_condition = (magnitudes.max()
                             / magnitudes.min().clamp_min(1e-30)).item()
    return dict(
        aligned_condition=aligned_condition,
        eigenvalues=listed(optimizer.eigenvalues, float),
        selected_indices=listed(optimizer.last_selected_indices, int),
        selected_energies=listed(optimizer.last_selected_energy, float),
        pool_energies=listed(optimizer.last_pool_energy, float),
        curvature_ratio=optimizer.last_curvature_ratio,
    )

def run_name(config: Config) -> str:
    suffix = {"backtracking": "_bt", "wolfe": "_wolfe",
              "trust_region": "_tr"}.get(config.line_search, "")
    if config.batching == "minibatch":
        suffix += "_mb"
        if config.search_loss == "full":
            suffix += "-fls"
    if config.projection not in (None, "", "none"):
        suffix += f"_proj-{config.projection}"
        if config.projection_role == "observe":
            suffix += "-obs"
        elif config.projection_role == "apply_curvature":
            suffix += "-curv"
        if config.top_das is not None:
            suffix += f"-das{config.top_das}"
        if config.selection_gradient == "full":
            suffix += "-fullsel"
        if config.projection_source == "gauss_newton":
            suffix += "-gnpool"
    hard = pdes.hard_mode(config.hard_constraints)
    if hard != "none":
        suffix += {"both": "_hard", "boundary": "_hard-bc",
                   "initial": "_hard-ic"}[hard]
    if config.gradient_noise == "average":
        suffix += "_gavg"
    elif config.gradient_noise == "subtract":
        suffix += "_gsub"
    optimizer_tag = (config.optimizer.replace(":", "").replace(",", "-")
                     .replace("=", ""))
    return config.run_name or f"{config.task}_{optimizer_tag}{suffix}"


def save_run(config: Config, history: list[dict], model) -> None:
    if not config.save_run:
        return
    directory = os.path.join("paper_sisc/paper_section_sgd_heat", run_name(config))
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "run.json"), "w") as handle:
        json.dump({"config": asdict(config), "history": history}, handle, indent=1)
    torch.save(model.state_dict(), os.path.join(directory, "model.pt"))
    print(f"saved {directory}/run.json + model.pt")


def generator_for(config: Config, offset: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(config.seed * 1000 + offset)
    return generator


def setup(config: Config) -> torch.dtype:
    dtype = {"float32": torch.float32, "float64": torch.float64}[config.dtype]
    torch.set_default_dtype(dtype)
    torch.manual_seed(config.seed)
    if config.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return dtype


def build_pinn(config: Config, pde: pdes.PDE) -> torch.nn.Module:
    model = PINN(pde.input_dim, width=config.width, depth=config.depth)
    try:
        terms = pde.hard_terms(config.hard_constraints)
    except ValueError as error:
        raise SystemExit(str(error))
    return pdes.HardConstraint(model, pde, terms) if terms else model


def pde_residual_vector(pde, model, interior, boundary, initial, weights):
    interior = interior.detach().requires_grad_(True)
    hard = getattr(model, "hard_terms", ())
    parts = [(2 * weights[0] / len(interior)) ** 0.5 * pde.residual(model, interior)]
    if "boundary" not in hard:
        parts.append((2 * weights[1] / len(boundary)) ** 0.5
                     * (model(boundary) - pde.boundary_target(boundary)))
    if initial is not None and "initial" not in hard:
        target = pde.initial_target(initial)
        if target is not None:
            parts.append((2 * weights[2] / len(initial)) ** 0.5
                         * (model(initial) - target))
        velocity_target = pde.initial_velocity_target(initial)
        if velocity_target is not None:
            initial = initial.detach().requires_grad_(True)
            velocity = pdes.derivative(model(initial), initial, pde.time_dim)
            parts.append((2 * weights[2] / len(initial)) ** 0.5
                         * (velocity - velocity_target))
    return torch.cat([part.reshape(-1) for part in parts])


def subsample(batch, fraction: float, generator: torch.Generator | None = None,
              interior_only: bool = True):
    parts = []
    for position, points in enumerate(batch):
        if points is None or (interior_only and position > 0):
            parts.append(points)
            continue
        count = max(1, int(round(fraction * len(points))))
        indices = torch.randperm(len(points), generator=generator)[:count]
        parts.append(points[indices.to(points.device)])
    return tuple(parts)


def train_pde(config: Config) -> torch.nn.Module:
    setup(config)
    pde = PDES[config.task]()
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        model = build_pinn(config, pde)
    finally:
        torch.set_default_dtype(previous_dtype)
    model = model.to(config.device, previous_dtype)
    schedule = parse_optimizer_schedule(config.optimizer, config.steps)
    phase_index = 0
    active = phase_config(config, schedule[0][2])
    optimizer = build_optimizer(active, model.parameters(), schedule[0][0])
    gauss_newton = isinstance(optimizer, optimizers.GaussNewton)
    sgd = isinstance(optimizer, optimizers.SGD)
    minibatching = config.batching == "minibatch"
    collocation_rng = generator_for(config, 1)
    evaluation_rng = generator_for(config, 2)
    optimizer.generator = generator_for(config, 3)
    union_rng = generator_for(config, 4)

    default_interior, default_boundary, default_initial = pde.collocation
    n_interior = config.n_interior or default_interior
    n_boundary = config.n_boundary or default_boundary
    n_initial = config.n_initial if config.n_initial is not None else default_initial

    batch = pde.sample_batch(n_interior, n_boundary, n_initial, config.device,
                             collocation_rng)
    test_batch = None
    if config.test_scale:
        test_batch = pde.sample_batch(
            config.test_scale * n_interior, config.test_scale * n_boundary,
            config.test_scale * n_initial, config.device,
            generator_for(config, 5))
    full_residual = None
    if minibatching:
        full_interior, full_boundary, full_initial = batch
        if gauss_newton or sgd:
            full_closure = lambda: 0.5 * pde_residual_vector(
                pde, model, full_interior, full_boundary, full_initial,
                config.loss_weights).square().sum()
        else:
            full_closure = lambda: pde.loss(model, full_interior, full_boundary,
                                            full_initial, config.loss_weights)
        optimizer.hessian_closure = full_closure
        optimizer.hessian_from_batch = config.hessian_batch == "batch"
        if config.search_loss == "full":
            optimizer.search_closure = full_closure
        if gauss_newton or sgd:
            optimizer.full_residual_closure = full_residual
    history = []
    start = time.time()
    if config.gradient_noise == "average" and (config.projection_gradients < 2
                                               or not minibatching):
        raise SystemExit("gradient_noise='average' averages the "
                         "projection_gradients subset gradients: needs "
                         "batching=minibatch and projection_gradients > 1")
    if config.gradient_noise == "subtract" and not minibatching:
        raise SystemExit("gradient_noise='subtract' removes noise against the "
                         "full-batch gradient: needs batching=minibatch")
    if config.search_loss not in ("batch", "full"):
        raise SystemExit(f"search_loss must be 'batch' or 'full', got "
                         f"{config.search_loss!r}")
    if config.hessian_batch not in ("full", "batch"):
        raise SystemExit(f"hessian_batch must be 'full' or 'batch', "
                         f"got {config.hessian_batch!r}")
    if config.hessian_batch == "batch" and not minibatching:
        raise SystemExit("hessian_batch='batch' builds the Hessian from the "
                         "step's minibatch: needs batching=minibatch")
    if config.search_loss == "full" and not minibatching:
        raise SystemExit("search_loss='full' judges the line search on the "
                         "full-batch loss: needs batching=minibatch (full-batch "
                         "runs already search on it)")
    if config.projection_gradients > 1 and not minibatching:
        raise SystemExit("projection_gradients > 1 needs batching=minibatch "
                         "(the union is formed from independent minibatch "
                         "gradients against the full-batch pool)")
    if config.gradient_noise == "subtract":
        extra_count = (config.projection_gradients
                       if config.projection_gradients > 1 else 0)
    elif config.gradient_noise == "average":
        extra_count = config.projection_gradients - 1
    elif config.projection not in (None, "", "none"):
        extra_count = config.projection_gradients - 1
    else:
        extra_count = 0
    for step in range(1, config.steps + 1):
        if step > schedule[phase_index][1]:
            phase_index += 1
            previous = optimizer
            active = phase_config(config, schedule[phase_index][2])
            optimizer = build_optimizer(active, model.parameters(),
                                        schedule[phase_index][0])
            optimizer.generator = previous.generator
            optimizer.hessian_closure = previous.hessian_closure
            optimizer.hessian_from_batch = previous.hessian_from_batch
            optimizer.search_closure = previous.search_closure
            if hasattr(previous, "full_residual_closure"):
                if isinstance(optimizer, optimizers.GaussNewton):
                    optimizer.full_residual_closure = \
                        previous.full_residual_closure
            optimizer.eigenvalues = previous.eigenvalues
            optimizer.eigenvectors = previous.eigenvectors
            optimizer.pool_from_svd = previous.pool_from_svd
            optimizer.step_count = previous.step_count
            gauss_newton = isinstance(optimizer, optimizers.GaussNewton)
            print(f"step {step}: optimizer -> {schedule[phase_index][0]}")
        extra_closures = None
        if minibatching:
            if isinstance(optimizer, optimizers.GaussNewton):
                optimizer.full_residual_closure = (
                    None if active.minibatch_fraction >= 1 else full_residual)
            subsets = [subsample(batch, active.minibatch_fraction, collocation_rng,
                                 config.minibatch_interior_only)]
            subsets += [subsample(batch, active.minibatch_fraction, union_rng,
                                  config.minibatch_interior_only)
                        for _ in range(extra_count)]
            interior, boundary, initial = subsets[0]

            def scalar_closure_for(subset):
                sub_interior, sub_boundary, sub_initial = subset
                return lambda: pde.loss(model, sub_interior, sub_boundary,
                                        sub_initial, config.loss_weights)

            if len(subsets) > 1:
                extra_closures = [scalar_closure_for(subset)
                                  for subset in subsets[1:]]
        else:
            if config.resample:
                batch = pde.sample_batch(n_interior, n_boundary, n_initial,
                                         config.device, collocation_rng)
            interior, boundary, initial = batch
        if gauss_newton:
            closure = lambda: pde_residual_vector(
                pde, model, interior, boundary, initial, config.loss_weights)
        else:
            closure = lambda: pde.loss(model, interior, boundary, initial,
                                       config.loss_weights)
        loss = optimizer.step(closure, extra_closures)

        if step % config.log_every == 0 or step == config.steps:
            terms = pde.loss_terms(model, interior, boundary, initial)
            error = pde.l2_error(model, device=config.device,
                                 generator=evaluation_rng)
            test_loss = None
            if test_batch is not None:
                test_loss = pde.loss(model, *test_batch,
                                     config.loss_weights).item()
            full_loss = grad_cosine = proj_grad_cosine = full_top_alignment = None
            step_gradient = None
            if minibatching or optimizer.last_selection_basis is not None:
                import spectral
                x_trained = optimizer.get_flat()
                if optimizer.previous is not None:
                    optimizer.set_flat(optimizer.previous[0])
                step_gradient = optimizer.last_treated_gradient
                if step_gradient is None:
                    step_gradient = spectral.flat_grad(
                        pde.loss(model, interior, boundary, initial,
                                 config.loss_weights), optimizer.parameters)
                if minibatching:
                    full_value = full_closure()
                    full_gradient = spectral.flat_grad(full_value,
                                                       optimizer.parameters)
                    full_loss = full_value.item()
                optimizer.set_flat(x_trained)
            if minibatching:
                grad_cosine = (step_gradient.dot(full_gradient)
                               / (step_gradient.norm() * full_gradient.norm())
                               .clamp_min(1e-30)).item()
                if optimizer.eigenvalues is not None:
                    top = torch.argsort(optimizer.eigenvalues, descending=True)
                    top = top[: (optimizer.top_k or optimizer.projection_rank)]
                    full_top_alignment = spectral.gradient_energy(
                        full_gradient, optimizer.eigenvectors[:, top]
                    ).sum().sqrt().item()
            if optimizer.last_selection_basis is not None:
                basis = optimizer.last_selection_basis
                projected_gradient = basis @ (basis.T @ step_gradient)
                proj_grad_cosine = (projected_gradient.dot(step_gradient)
                                    / (projected_gradient.norm()
                                       * step_gradient.norm()).clamp_min(1e-30)).item()
            history.append(dict(
                step=step, loss=loss.item(),
                phase=schedule[phase_index][0],
                test_loss=test_loss,
                full_loss=full_loss, grad_cosine=grad_cosine,
                proj_grad_cosine=proj_grad_cosine,
                **{name: term.item() for name, term in terms.items()},
                l2_error=None if error is None else error.item(),
                step_size=optimizer.last_step_size,
                subspace_dim=optimizer.last_subspace_dim,
                top_alignment=optimizer.last_top_alignment,
                full_top_alignment=full_top_alignment,
                **spectral_record(optimizer),
                seconds=time.time() - start))
            error = "n/a" if error is None else f"{error.item():.3e}"
            dim = optimizer.last_subspace_dim
            dim = "" if dim is None else f"  subspace {dim}"
            print(f"step {step:6d}  loss {loss.item():.3e}  "
                  f"rel-L2 {error}{dim}  ({time.time() - start:.1f}s)")
    save_run(config, history, model)
    return model, history


def cifar_loss_fn(kind: str, dtype: torch.dtype):
    if kind == "ce":
        return lambda logits, labels: F.cross_entropy(logits, labels)
    if kind == "mse":
        return lambda logits, labels: F.mse_loss(
            logits, F.one_hot(labels, 10).to(dtype))
    if kind == "squared":
        return lambda logits, labels: 0.5 * (
            logits - F.one_hot(labels, 10).to(dtype)
        ).square().sum() / len(labels)
    raise ValueError(f"cifar_loss must be 'ce', 'mse', or 'squared', got {kind!r}")


@torch.no_grad()
def accuracy(model, loader, device, dtype):
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device, dtype), labels.to(device)
        correct += (model(images).argmax(1) == labels).sum().item()
        total += len(labels)
    return correct / total


def train_cifar(config: Config) -> torch.nn.Module:
    dtype = setup(config)
    activation = {"relu": torch.nn.ReLU,
                  "tanh": torch.nn.Tanh}[config.activation]
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        if config.task == "mnist":
            model = MNISTMLP(config.width, config.depth, config.size,
                             activation)
        else:
            model = CIFAR10MLP(config.width, config.depth, config.size,
                               config.gray, activation)
    finally:
        torch.set_default_dtype(previous_dtype)
    model = model.to(config.device, dtype)
    schedule = parse_optimizer_schedule(config.optimizer, config.steps)
    optimizer = build_optimizer(phase_config(config, schedule[0][2]),
                                model.parameters(), schedule[0][0])
    gauss_newton = isinstance(optimizer, optimizers.GaussNewton)
    if gauss_newton and config.cifar_loss != "mse":
        raise SystemExit("gauss_newton needs residuals: set cifar_loss=mse")
    loss_fn = cifar_loss_fn(config.cifar_loss, dtype)
    if config.task == "mnist":
        train_loader, test_loader = make_mnist_loaders(
            n_train=config.n_train, batch_size=config.batch_size,
            size=config.size)
    else:
        train_loader, test_loader = make_cifar10_loaders(
            n_train=config.n_train, batch_size=config.batch_size,
            size=config.size, gray=config.gray)

    optimizer.generator = generator_for(config, 3)
    projecting = config.projection not in (None, "", "none")
    if config.gradient_noise == "average" and config.projection_gradients < 2:
        raise SystemExit("gradient_noise='average' averages the "
                         "projection_gradients subset gradients: needs "
                         "projection_gradients > 1")
    if config.gradient_noise == "subtract":
        extra_count = (config.projection_gradients
                       if config.projection_gradients > 1 else 0)
    elif config.gradient_noise == "average":
        extra_count = config.projection_gradients - 1
    elif projecting:
        extra_count = config.projection_gradients - 1
    else:
        extra_count = 0
    needs_full = projecting or (config.gradient_noise == "subtract"
                                and config.projection_gradients == 1)
    all_images = all_labels = full_closure = None
    if needs_full or extra_count:
        batches = [(images, labels) for images, labels in train_loader]
        all_images = torch.cat([images for images, _ in batches])
        all_labels = torch.cat([labels for _, labels in batches])
        all_images = all_images.to(config.device, dtype)
        all_labels = all_labels.to(config.device)
    if needs_full:
        full_closure = lambda: loss_fn(model(all_images), all_labels)
        optimizer.hessian_closure = full_closure
    extras_rng = generator_for(config, 4)

    history = []
    start = time.time()
    for epoch in range(1, config.epochs + 1):
        running = count = 0
        for images, labels in train_loader:
            images, labels = images.to(config.device, dtype), labels.to(config.device)
            if gauss_newton:
                closure = lambda: ((2.0 / (len(labels) * 10)) ** 0.5
                                   * (model(images) - F.one_hot(labels, 10).to(dtype)))
            else:
                closure = lambda: loss_fn(model(images), labels)
            extra_closures = None
            if extra_count:
                def subset_closure():
                    index = torch.randperm(len(all_images),
                                           generator=extras_rng)[:config.batch_size]
                    sub_images = all_images[index]
                    sub_labels = all_labels[index]
                    return lambda: loss_fn(model(sub_images), sub_labels)
                extra_closures = [subset_closure() for _ in range(extra_count)]
            running += optimizer.step(closure, extra_closures).item()
            count += 1
        test_accuracy = accuracy(model, test_loader, config.device, dtype)
        record = spectral_record(optimizer)
        full_loss = grad_cosine = proj_grad_cosine = full_top_alignment = None
        if projecting:
            import spectral
            x_trained = optimizer.get_flat()
            if optimizer.previous is not None:
                optimizer.set_flat(optimizer.previous[0])
            if optimizer.projection == "arpack":
                optimizer.refresh_eigenvectors(full_closure)
            step_gradient = optimizer.last_treated_gradient
            if step_gradient is None:
                step_gradient = spectral.flat_grad(
                    loss_fn(model(images), labels), optimizer.parameters)
            full_value = full_closure()
            full_gradient = spectral.flat_grad(full_value, optimizer.parameters)
            full_loss = full_value.item()
            optimizer.set_flat(x_trained)
            grad_cosine = (step_gradient.dot(full_gradient)
                           / (step_gradient.norm() * full_gradient.norm())
                           .clamp_min(1e-30)).item()
            if optimizer.eigenvalues is not None:
                top = torch.argsort(optimizer.eigenvalues, descending=True)
                top = top[: (optimizer.top_k or optimizer.projection_rank)]
                full_top_alignment = spectral.gradient_energy(
                    full_gradient, optimizer.eigenvectors[:, top]
                ).sum().sqrt().item()
            if optimizer.last_selection_basis is not None:
                basis = optimizer.last_selection_basis
                projected = basis @ (basis.T @ step_gradient)
                proj_grad_cosine = (projected.dot(step_gradient)
                                    / (projected.norm() * step_gradient.norm())
                                    .clamp_min(1e-30)).item()
        history.append(dict(
            epoch=epoch, train_loss=running / count, test_accuracy=test_accuracy,
            full_loss=full_loss, grad_cosine=grad_cosine,
            proj_grad_cosine=proj_grad_cosine,
            step_size=optimizer.last_step_size,
            subspace_dim=optimizer.last_subspace_dim,
            top_alignment=optimizer.last_top_alignment,
            full_top_alignment=full_top_alignment,
            **record,
            seconds=time.time() - start))
        print(f"epoch {epoch}  train loss {running / count:.4f}  "
              f"test acc {test_accuracy:.3f}  ({time.time() - start:.1f}s)")
    save_run(config, history, model)
    return model, history


def run(config: Config):
    if config.task in ("cifar", "mnist") and "," in config.optimizer:
        raise SystemExit("optimizer schedules are pde-only for now")
    try:
        pdes.hard_mode(config.hard_constraints)
    except ValueError as error:
        raise SystemExit(str(error))
    print(config)
    return (train_cifar(config) if config.task in ("cifar", "mnist")
            else train_pde(config))


if __name__ == "__main__":
    run(parse_overrides(sys.argv[1:]))
