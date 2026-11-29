"""Named experiments. Each entry of EXPERIMENTS is a list of train.Config runs; running
an experiment trains its runs and writes training curves, solution maps (PDEs) or
confusion matrices (MNIST/CIFAR), and spectral diagnostics.

    python main.py EXPERIMENT OPTIMIZER COVERAGE LINE_SEARCH [LR]
"""
from __future__ import annotations

import copy
import os
import sys

import torch

import plots
import train
from train import Config

EXPERIMENTS: dict[str, list[Config]] = {
    "quickstart": [
        Config(task="poisson1d", optimizer="gauss_newton", width=100,depth=4, dtype="float64",resample = False,
                    batching="minibatch", minibatch_fraction=1,projection_coverage=0.99,
                    steps=10_000, log_every=20, projection="exact", projection_every=1,
                    search_gradient="full",projection_role="apply_gradient"
               ),
    ],

    "optimizers_heat": [
        Config(task="heat", optimizer="adam", dtype="float64",
               steps=1500, log_every=50, run_name="heat_adam"),
        Config(task="heat", optimizer="sgd", momentum=0.9,
               line_search="backtracking", dtype="float64",
               steps=1500, log_every=50, run_name="heat_sgd_bt"),
        Config(task="heat", optimizer="lbfgs", dtype="float64", resample=False,
               steps=400, log_every=20, run_name="heat_lbfgs"),
        Config(task="heat", optimizer="bfgs", dtype="float64", resample=False,
               steps=400, log_every=20, run_name="heat_bfgs"),
        Config(task="heat", optimizer="gauss_newton", dtype="float64",
               resample=False, steps=40, log_every=4, width=16,
               n_interior=150, n_boundary=64, n_initial=64,
               run_name="heat_gauss_newton"),
    ],

    "precision_lbfgs": [
        Config(task="poisson1d", optimizer="lbfgs", dtype="float32",
               resample=False, steps=400, log_every=20,
               run_name="poisson1d_lbfgs_f32"),
        Config(task="poisson1d", optimizer="lbfgs", dtype="float64",
               resample=False, steps=400, log_every=20,
               run_name="poisson1d_lbfgs_f64"),
    ],

    "line_search_adam": [
        Config(task="heat", optimizer="adam", lr=1e-2, line_search="none",
               dtype="float64", steps=1000, log_every=50,
               run_name="heat_adam_lr1e-2"),
        Config(task="heat", optimizer="adam", lr=1e-2, line_search="backtracking",
               dtype="float64", steps=1000, log_every=50,
               run_name="heat_adam_lr1e-2_bt"),
        Config(task="heat", optimizer="adam", lr=1e-2, line_search="wolfe",
               dtype="float64", steps=1000, log_every=50,
               run_name="heat_adam_lr1e-2_wolfe"),
        Config(task="heat", optimizer="adam", lr=1e-2,
               line_search="trust_region", dtype="float64",
               steps=1000, log_every=50, run_name="heat_adam_lr1e-2_tr"),
    ],

    "line_search_lbfgs": [
        Config(task="heat", optimizer="lbfgs", line_search="backtracking",
               dtype="float64", resample=False, steps=400, log_every=20,
               run_name="heat_lbfgs_bt"),
        Config(task="heat", optimizer="lbfgs", line_search="wolfe",
               dtype="float64", resample=False, steps=400, log_every=20,
               run_name="heat_lbfgs_wolfe"),
    ],

    "burgers": [
        Config(task="burgers", optimizer="adam", steps=3000, log_every=100,
               run_name="burgers_adam"),
        Config(task="burgers", optimizer="lbfgs", dtype="float64",
               resample=False, steps=800, log_every=40,
               run_name="burgers_lbfgs"),
    ],

    "projection_adam": [
        Config(task="poisson1d", optimizer="adam", width=8, dtype="float64",
               steps=800, log_every=40, run_name="poisson1d_adam_raw"),
        Config(task="poisson1d", optimizer="adam", width=8, dtype="float64",
               steps=800, log_every=40, projection="exact",
               projection_every=20, run_name="poisson1d_adam_proj_exact"),
        Config(task="poisson1d", optimizer="adam", width=8, dtype="float64",
               steps=800, log_every=40, projection="estimated",
               projection_every=20, projection_rank=20,
               run_name="poisson1d_adam_proj_estimated"),
    ],

    "cifar": [
        Config(task="cifar", optimizer="sgd", cifar_loss="squared",
           width=50, depth=2, activation="tanh", size=28,
           lr=0.01, batch_size=50, epochs=200,
           projection="exact", projection_role="apply",
           top_k=10, projection_rank=20, projection_every=100,dtype="float32",
           line_search="none", run_name="cifar_sgd_32_sqr")
    ],
    "mnist": [
        Config(task="mnist", optimizer="sgd", cifar_loss="squared",
           width=10, depth=2, activation="tanh", size=10,top_das=20,
           lr=0.01, batch_size=50, epochs=500, gradient_noise="none",projection_gradients=1,
           projection="exact", projection_role="apply",
           top_k=10, projection_rank=20, projection_every=1,dtype="float64",selection_gradient="batch",
           line_search="backtracking", run_name="mnist_sgd_mb_obs_64")
    ],
}


def projection_search_runs(task: str) -> list[Config]:
    base = dict(task=task, optimizer="adam", width=10, dtype="float64",
                resample=False, steps=5000, log_every=20)
    projected = dict(projection="exact", projection_every=1,
                     search_gradient="full")
    return [
        Config(**base, run_name=f"{task}_adam_raw"),
        Config(**base, **projected, line_search="none",
               run_name=f"{task}_adam_proj_nosearch"),
        Config(**base, **projected, line_search="backtracking", lr=1e-1,
               run_name=f"{task}_adam_proj_bt"),
        Config(**base, **projected, line_search="wolfe",
               run_name=f"{task}_adam_proj_wolfe"),
        Config(**base, **projected, line_search="trust_region", lr=1e-1,
               run_name=f"{task}_adam_proj_tr"),
    ]


EXPERIMENTS.update({
    f"projection_search_{task}": projection_search_runs(task)
    for task in ("poisson1d", "poisson2d", "heat", "wave", "burgers", "helmholtz")
})

def minibatch_projection_runs(task: str, optim: str = "sgd",
                              fraction: float = 1) -> list[Config]:
    base = dict(task=task, optimizer=optim, width=30, dtype="float64", resample=False,
                batching="minibatch", minibatch_fraction=fraction, hard_constraints="none",
                search_loss="batch", search_gradient="full",
                steps=10_000, log_every=10)
    projected = dict(projection="exact", projection_every=1,selection_gradient="full",
                     gradient_noise="none",projection_gradients=1,
                     projection_role="observe")
    return [

        Config(**base, **projected,line_search="none", projection_source="hessian",lr=1,
              run_name=f"{task}_mb_observe_hess_"),


    ]


EXPERIMENTS.update({
    f"minibatch_projection_{task}": minibatch_projection_runs(task)
    for task in ("poisson1d", "poisson2d", "heat", "wave", "burgers", "helmholtz")
})


HBATCH_SEARCH_LOSS = "full"

def minibatch_hessian_runs(task: str, selection: str) -> list[Config]:
    tag = {"batch": "ProjB", "full": "ProjF"}[selection]
    return [Config(task=task, optimizer="sgd", width=30, dtype="float64",
                   resample=False, batching="minibatch", minibatch_fraction=0.5,
                   hard_constraints="none", steps=10_000, log_every=10,
                   projection="exact", projection_every=1,
                   projection_role="apply_gradient", projection_source="hessian",
                   hessian_batch="batch", selection_gradient=selection,
                   gradient_noise="none", projection_gradients=1,
                   search_gradient="projected", search_loss=HBATCH_SEARCH_LOSS,
                   run_name=f"{task}_mb_{tag}_hbatch_")]


EXPERIMENTS.update({
    f"minibatch_hessian_{task}_{tag}": minibatch_hessian_runs(task, selection)
    for task in ("heat",)
    for tag, selection in (("projB", "batch"), ("projF", "full"))
})


def hard_constraint_runs(task: str) -> list[Config]:
    base = dict(task=task, optimizer="lbfgs", dtype="float64", resample=False,
                steps=400, log_every=20)
    if task == "helmholtz":
        base.update(n_interior=2000, n_boundary=500, steps=1500, log_every=50)
    return [
        Config(**base, run_name=f"{task}_lbfgs_soft"),
        Config(**base, hard_constraints="both", run_name=f"{task}_lbfgs_hard"),
    ]


EXPERIMENTS.update({
    f"hard_constraints_{task}": hard_constraint_runs(task)
    for task in ("poisson1d", "poisson2d", "heat", "wave", "burgers", "helmholtz")
})


def summarize(runs: list[dict]) -> None:
    print("\n== summary " + "=" * 49)
    for run in runs:
        last = run["history"][-1]
        if "l2_error" in last:
            metric = last["l2_error"]
            metric = "rel-L2 n/a" if metric is None else f"rel-L2 {metric:.3e}"
            progress = f"loss {last['loss']:.3e}"
        else:
            metric = f"test acc {last['test_accuracy']:.3f}"
            progress = f"train loss {last['train_loss']:.4f}"
        print(f"{plots.label(run):24s} {progress:18s} {metric:18s} "
              f"{last['seconds']:6.1f}s")
    print("=" * 60 + "\n")


def run_experiment(name: str) -> None:
    print(f"\n#### experiment: {name} " + "#" * 30)
    os.makedirs("figures", exist_ok=True)
    results = []
    for config in copy.deepcopy(EXPERIMENTS[name]):
        model, _ = train.run(config)
        results.append((config, model))
    runs = [plots.load_run(os.path.join("paper_sisc/paper_section_sgd_heat", train.run_name(config), "run.json"))
            for config, _ in results]
    plots.curves(*runs, save=f"paper_sisc/paper_section_sgd_heat/{name}_curves.png")
    if len(runs) > 1:
        plots.curves(*runs, x="seconds", save=f"paper_sisc/paper_section_sgd_heat/{name}_curves_seconds.png")

    for (config, model), run in zip(results, runs):
        directory = os.path.join("paper_sisc/paper_section_sgd_heat", train.run_name(config))
        if config.task in ("cifar", "mnist"):
            if config.task == "mnist":
                from models import make_mnist_loaders
                _, test_loader = make_mnist_loaders(
                    n_train=config.n_train, batch_size=config.batch_size,
                    size=config.size)
                title = "MNIST confusion matrix"
            else:
                from models import make_cifar10_loaders
                _, test_loader = make_cifar10_loaders(
                    n_train=config.n_train, batch_size=config.batch_size,
                    size=config.size, gray=config.gray)
                title = "CIFAR-10 confusion matrix"
            plots.cifar_confusion(model, test_loader, title=title,
                                  save=os.path.join(directory, "confusion.png"))
        else:
            torch.set_default_dtype(next(model.parameters()).dtype)
            plots.pde_solution(model, train.PDES[config.task](),
                               save=os.path.join(directory, "solution.png"))
        if any(entry.get("eigenvalues") for entry in run["history"]):
            plots.spectral_diagnostics(run, directory)
    summarize(runs)


if __name__ == "__main__":
    print(sys.argv)
    names = sys.argv[1]
    optim = sys.argv[2]
    proj_cov = sys.argv[3]
    line_search = sys.argv[4]
    lr = float(sys.argv[5]) if len(sys.argv) > 5 else None
    if not names:
        print(__doc__)
        print("available experiments:")
        for name, configs in EXPERIMENTS.items():
            print(f"  {name:20s} {len(configs)} run(s)")
        raise SystemExit(0)
    if names == ["all"]:
        names = list(EXPERIMENTS)
    EXPERIMENTS[names][0].line_search=line_search
    EXPERIMENTS[names][0].projection_coverage=float(proj_cov)
    EXPERIMENTS[names][0].optimizer = optim
    if lr is not None:
        EXPERIMENTS[names][0].lr = lr
    EXPERIMENTS[names][0].run_name+=f"{optim}_"
    EXPERIMENTS[names][0].run_name+=f"{proj_cov}_"
    EXPERIMENTS[names][0].run_name+=f"{line_search}"
    run_experiment(names)
