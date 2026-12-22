# n-DAS for PINNs

Code for the paper

**A Systematic Analysis of a Small Optimal Subspace for Physics-Informed Neural Networks: *n*-DAS ⊂ ℝᵖ**<br>
Ahmad AliAhmad and Khemraj Shukla, Division of Applied Mathematics, Brown University<br>
[arXiv:2611.23773](https://arxiv.org/abs/2611.23773)

The directions of highest curvature are not, in general, the directions along which training moves. This repository therefore selects the subspace for training by the gradient and not by the size of the Hessian eigenvalues.

- The **dominant aligned subspace (DAS)** is spanned by the fewest eigenvectors of the Hessian, or of the Gauss–Newton matrix, that together hold a fraction τ of the gradient's energy (its squared norm). It is recomputed at every iteration.
- ***n*-DAS** is the family of optimizers of order *n* restricted to that subspace: DAS-GD and DAS-SGD (*n* = 1), DAS-GN and DAS-LM (*n* = 2).

We test *n*-DAS on physics-informed neural networks (PINNs), whose losses are severely ill-conditioned, in full-batch and in mini-batch training.

## Results in brief

Relative L² error with the Wolfe line search (for the mini-batch runs, the median over the last 1000 iterations). In brackets: the average size of the DAS as a share of all *p* parameters.

| Benchmark | Training | Full space | DAS, full selection | DAS, batch selection |
|:--|:--|:--|:--|:--|
| wave-1D | full batch, gradient descent, τ = 0.99 | 0.156 | 0.166 (17%) | same as full |
| Poisson-2D | full batch, Gauss–Newton, τ = 0.9999 | 3.9 × 10⁻⁷ | 8.3 × 10⁻⁷ (1.9%) | same as full |
| heat-1D | mini-batch, SGD, τ = 0.95 | 0.0233 | 0.0225 (5.5%) | 0.0348 (1.7%) |
| Burgers-1D | mini-batch, Gauss–Newton, τ = 0.9999 | 0.298 | 0.0752 (1.8%) | 0.138 (0.3%) |

All mini-batch runs take mini-batch steps. The two kinds of DAS differ only in the gradient that selects the subspace: the gradient on all collocation points (full selection) or on the current mini-batch (batch selection). On Burgers-1D, almost all of the error sits at the shock.

Every entry is a single run with seed 0. The paper reports all 42 runs, also in the L∞ and L¹ norms. The DAS is computed from exact eigendecompositions: the aim is to find out how few directions training needs, not to make it faster.

## Installation

```bash
git clone https://github.com/AhmadAli2024/n-DAS-for-PINNS.git
cd n-DAS-for-PINNS
pip install torch torchvision numpy scipy matplotlib
```

Tested with Python 3.13 and PyTorch 2.16. The code uses a GPU if there is one.

## Quick start

DAS-GN on a one-dimensional Poisson problem with a small network (*p* = 251). This takes a few seconds on a CPU.

```bash
python train.py task=poisson1d width=10 optimizer=gauss_newton line_search=wolfe lr=1 \
    projection=exact projection_every=1 projection_role=apply_gradient projection_source=gauss_newton \
    projection_coverage=0.999 steps=500 log_every=50 run_name=quickstart
python plots.py solution paper_sisc/paper_section_sgd_heat/quickstart/run.json
```

The first command prints the loss, the relative L² error and the dimension of the DAS. It ends at an error of about 9 × 10⁻⁵ with 6 to 11 of the 251 directions. The second command draws the solution, its error and its residual next to `run.json`.

## Reproducing the paper

| Benchmark | `task` | Interior points per iteration | Hidden layers | *p* | Interior / boundary / initial points | Runs |
|:--|:--|:--|:--|:--|:--|:--|
| wave-1D | `wave` | all (full batch) | 3 × 30 | 1981 | 100 / 24 / 24 | 9 |
| Poisson-2D | `poisson2d` | all (full batch) | 3 × 30 | 1981 | 400 / 100 / – | 9 |
| heat-1D | `heat` | half (mini-batch) | 3 × 30 | 1981 | 80 / 24 / 24 | 9 |
| Burgers-1D | `burgers` | half (mini-batch) | 4 × 45 | 6391 | 1500 / – / – | 15 |

Each run has 10,000 iterations in double precision and takes 2 to 16 hours on an NVIDIA RTX 3090, about 260 GPU hours for all 42. The commands are for bash. Paste the shared definitions first, then the block of the benchmark you want. For a short trial, lower `steps`.

```bash
run() { python train.py batching=minibatch steps=10000 log_every=10 "$@"; }
das_gn=(projection=exact projection_every=1 projection_role=apply_gradient
        projection_source=gauss_newton lr=1)
```

**wave-1D**, full batch: gradient descent in the full space (first command in the loop) and DAS-GD (second).

```bash
wave=(task=wave width=30 minibatch_fraction=1 optimizer=sgd projection=exact projection_every=1
      hessian_batch=batch selection_gradient=full search_loss=full)
for ls in none backtracking wolfe; do
  if [ $ls = none ]; then lr=0.01; else lr=1; fi
  run "${wave[@]}" line_search=$ls lr=$lr projection_role=observe search_gradient=full \
      projection_coverage=0.99 run_name=wave_mb_ProjF_observe_hbatch_sgd_0.99_$ls
  for tau in 0.95 0.99; do
    run "${wave[@]}" line_search=$ls lr=$lr projection_role=apply_gradient \
        projection_coverage=$tau run_name=wave_mb_ProjF_hbatch_sgd_${tau}_$ls
  done
done
```

**Poisson-2D**, full batch: Gauss–Newton in the full space and DAS-GN. The runs without a line search use Levenberg–Marquardt.

```bash
poisson=(task=poisson2d width=30 minibatch_fraction=1 search_loss=full search_gradient=full)
for ls in backtracking wolfe none; do
  if [ $ls = none ]; then opt=gauss_newton_lm; else opt=gauss_newton; fi
  run "${poisson[@]}" optimizer=$opt line_search=$ls projection=none \
      projection_coverage=1.0 run_name=poisson2d_gauss_newton_mb__${opt}_1_$ls
  for tau in 0.999 0.9999; do
    run "${poisson[@]}" "${das_gn[@]}" optimizer=$opt line_search=$ls selection_gradient=full \
        projection_coverage=$tau run_name=poisson2d_mb_ProjF_gn_${opt}_${tau}_$ls
  done
done
```

**heat-1D**, mini-batch: SGD in the full space, then DAS-SGD with batch and with full selection.

```bash
heat=(task=heat width=30 minibatch_fraction=0.5 optimizer=sgd projection=exact projection_every=1
      projection_coverage=0.95 hessian_batch=batch search_loss=full)
for ls in none backtracking wolfe; do
  if [ $ls = none ]; then lr=0.01; else lr=1; fi
  run "${heat[@]}" line_search=$ls lr=$lr projection_role=observe search_gradient=full \
      selection_gradient=full run_name=heat_mb_ProjF_observe_hbatch_sgd_0.95_$ls
  run "${heat[@]}" line_search=$ls lr=$lr projection_role=apply_gradient \
      selection_gradient=batch run_name=heat_mb_ProjB_hbatch_sgd_0.95_$ls
  run "${heat[@]}" line_search=$ls lr=$lr projection_role=apply_gradient \
      selection_gradient=full run_name=heat_mb_ProjF_hbatch_sgd_0.95_$ls
done
```

**Burgers-1D**, mini-batch: Gauss–Newton in the full space, then DAS-GN with batch and with full selection. The runs without a line search use Levenberg–Marquardt.

```bash
burgers=(task=burgers width=45 depth=4 hard_constraints=both minibatch_fraction=0.5)
for ls in backtracking wolfe none; do
  if [ $ls = none ]; then opt=gauss_newton_lm; else opt=gauss_newton; fi
  run "${burgers[@]}" optimizer=$opt line_search=$ls projection=none \
      projection_coverage=1.0 run_name=burgers_gauss_newton_mb_${opt}_1_$ls
  for tau in 0.999 0.9999; do
    run "${burgers[@]}" "${das_gn[@]}" optimizer=$opt line_search=$ls selection_gradient=batch \
        projection_coverage=$tau run_name=burgers_mb_ProjB_gn_${opt}_${tau}_$ls
    run "${burgers[@]}" "${das_gn[@]}" optimizer=$opt line_search=$ls selection_gradient=full \
        projection_coverage=$tau run_name=burgers_mb_ProjF_gn_${opt}_${tau}_$ls
  done
done
```

The run names are those of the paper's own logs. The figure scripts tell the benchmarks apart by the first part of the name. `ProjF` stands for full selection and `ProjB` for batch selection; `mb` is part of every name, also of the full-batch runs.

All runs use seed 0 and draw their random numbers on the CPU, so a run starts in the same way on any device: after ten iterations on a CPU, the 23 commands that were tried agree with the paper's GPU logs to at least four digits, most of them to nine or more. Later, rounding differences grow, and the final errors can differ from those of the paper.

### Figures and tables

```bash
python figure_scripts/make_figures.py out paper_sisc/paper_section_sgd_heat
```

This needs all 42 runs. It draws the paper's figures into `out/figures` and writes the rows of its result tables to `out/table_rows.txt`. Only the figure on spurious alignment is missing, because it uses separate runs of a smaller network (*p* = 921).

## Options

`train.py` takes `option=value` pairs. The options below define the runs of the paper; the rest, and all defaults, are in the `Config` class at the top of `train.py`.

| Option | Meaning |
|:--|:--|
| `optimizer` | `sgd` (gradient descent or SGD), `gauss_newton`, or `gauss_newton_lm` (Levenberg–Marquardt) |
| `line_search` | `backtracking`, `wolfe`, or `none` |
| `lr` | first trial step of the line search; the fixed step if there is none |
| `batching`, `minibatch_fraction` | with `batching=minibatch`, the share of the interior points used per iteration; 1 is full batch |
| `projection` | `exact` computes all eigenvectors; `none` uses no DAS |
| `projection_role` | `apply_gradient` restricts the steps to the DAS; `observe` only records the DAS and steps in the full space |
| `projection_coverage` | the threshold τ |
| `projection_source` | eigenvectors of the loss Hessian (`hessian`) or of the Gauss–Newton matrix (`gauss_newton`) |
| `projection_every` | iterations between two eigendecompositions; the paper uses 1, the default is 10 |
| `selection_gradient` | gradient that selects the DAS: `full` or `batch` |
| `hessian_batch` | points on which the Hessian is computed: `full` or `batch` |
| `search_loss` | loss on which trial steps are judged: `full` or `batch` |
| `search_gradient` | gradient used for the slope in the line search: `projected` or `full` |
| `hard_constraints` | `both` builds the boundary and initial conditions into the network output |
| `device`, `dtype`, `seed` | a GPU if there is one, `float64`, and 0 by default |

## Output

When a run ends, it writes two files to `paper_sisc/paper_section_sgd_heat/<run_name>/`. A second run with the same name overwrites them.

- `run.json` holds the options and, every `log_every` iterations, the relative L² error (`l2_error`), the losses, the step length, the dimension of the DAS (`subspace_dim`), the eigenvalues, and the selected eigenvectors. It stores the whole spectrum each time, so it takes 80 to 250 MB for a run of the paper that computes a DAS.
- `model.pt` holds the final parameters.

To look at saved runs:

```bash
python plots.py RUN.json [RUN.json ...]      # training curves, written to curves.png
python plots.py solution RUN.json            # solution, error and residual maps
python plots.py spectral RUN.json            # spectrum, size of the DAS, alignment
python plot.py paper_sisc                    # compare runs in the browser
```

## Files

| File | Contents |
|:--|:--|
| `train.py` | options, training loop, and logging |
| `optimizers.py` | the optimizers, the line searches, and the restriction of the step to the DAS |
| `spectral.py` | eigenvectors of the Hessian and the Gauss–Newton matrix; `smallest_energy_subspace` selects the DAS |
| `pdes.py` | the PDEs: collocation points, residuals, exact solutions, hard constraints |
| `models.py` | the tanh network of the PINNs, and MNIST and CIFAR-10 classifiers that the paper does not use |
| `main.py` | named experiments that also plot their results; for example, `python main.py minibatch_hessian_heat_projF sgd 0.95 wolfe 1` runs DAS-SGD on heat-1D |
| `plots.py`, `plot.py` | plots of saved runs from the command line and in the browser |
| `figure_scripts/` | the figures and table rows of the paper |

## Citation

```bibtex
@misc{aliahmad2026ndas,
  title         = {A Systematic Analysis of a Small Optimal Subspace for
                   Physics-Informed Neural Networks: $n$-{DAS} $\subset \mathbb{R}^p$},
  author        = {AliAhmad, Ahmad and Shukla, Khemraj},
  year          = {2026},
  eprint        = {2611.23773},
  archivePrefix = {arXiv}
}
```

## Credits

The edge-of-stability diagnostics follow the setup of Cohen et al. (2021) and their [public code](https://github.com/locuslab/edge-of-stability).
