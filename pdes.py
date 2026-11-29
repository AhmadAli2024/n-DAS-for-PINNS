"""PDE benchmarks on box domains (Poisson 1D/2D, Helmholtz, heat, wave, Burgers):
collocation sampling, strong-form residuals, exact solutions, the PINN loss, and the
hard-constraint ansatz u = lift + distance * network."""
from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Sequence

import torch

Tensor = torch.Tensor


def derivative(u: Tensor, coordinates: Tensor, dimension: int) -> Tensor:
    gradient = torch.autograd.grad(
        u, coordinates, torch.ones_like(u), create_graph=True, retain_graph=True
    )[0]
    return gradient[:, dimension : dimension + 1]


def second_derivative(u: Tensor, coordinates: Tensor, dimension: int) -> Tensor:
    return derivative(derivative(u, coordinates, dimension), coordinates, dimension)


def laplacian(u: Tensor, coordinates: Tensor, spatial_dim: int) -> Tensor:
    return sum(second_derivative(u, coordinates, d) for d in range(spatial_dim))


@dataclass
class PDE(ABC):
    spatial_dim: int
    time_dependent: bool
    spatial_bounds: Sequence[tuple[float, float]]
    time_bounds: tuple[float, float] | None = None

    collocation: ClassVar[tuple[int, int, int]] = (100, 32, 32)

    @property
    def input_dim(self) -> int:
        return self.spatial_dim + int(self.time_dependent)

    @property
    def time_dim(self) -> int:
        assert self.time_dependent
        return self.spatial_dim

    def all_bounds(self) -> list[tuple[float, float]]:
        bounds = list(self.spatial_bounds)
        if self.time_dependent:
            assert self.time_bounds is not None
            bounds.append(self.time_bounds)
        return bounds


    def sample_interior(self, n: int, device: str | torch.device | None = None,
                        generator: torch.Generator | None = None) -> Tensor:
        bounds = self.all_bounds()
        lower = torch.tensor([bound[0] for bound in bounds])
        upper = torch.tensor([bound[1] for bound in bounds])
        points = lower + (upper - lower) * torch.rand(n, self.input_dim,
                                                      generator=generator)
        return points.to(device)

    @abstractmethod
    def boundary_points(self, n: int, device=None, generator=None) -> Tensor:
        ...

    def initial_points(self, n: int, device=None, generator=None) -> Tensor | None:
        if not self.time_dependent:
            return None
        points = self.sample_interior(n, device, generator)
        points[:, self.time_dim] = self.time_bounds[0]
        return points


    @abstractmethod
    def residual(self, model: torch.nn.Module, coordinates: Tensor) -> Tensor:
        pass

    @abstractmethod
    def boundary_target(self, coordinates: Tensor) -> Tensor:
        ...

    def initial_target(self, coordinates: Tensor) -> Tensor | None:
        return self.exact_solution(coordinates)

    def initial_velocity_target(self, coordinates: Tensor) -> Tensor | None:
        return None

    def exact_solution(self, coordinates: Tensor) -> Tensor | None:
        return None


    def hard_terms(self, mode) -> frozenset[str]:
        terms = set(HARD_MODES[hard_mode(mode)])
        if not self.time_dependent:
            if terms == {"initial"}:
                raise ValueError(f"hard_constraints='initial': {type(self).__name__}"
                                 " is steady, there is no initial condition")
            terms.discard("initial")
        return frozenset(terms)

    def _pinned(self, coordinates: Tensor, dimension: int, value: float) -> Tensor:
        columns = list(coordinates.split(1, dim=1))
        columns[dimension] = torch.full_like(columns[dimension], value)
        return torch.cat(columns, dim=1)

    def initial_lift(self, coordinates: Tensor) -> Tensor:
        start = self._pinned(coordinates, self.time_dim, self.time_bounds[0])
        lift = self.initial_target(start)
        if lift is None:
            raise ValueError(f"{type(self).__name__} defines no initial_target "
                             "(or exact_solution) to enforce")
        velocity = self.initial_velocity_target(start)
        if velocity is not None:
            elapsed = coordinates[:, self.time_dim : self.time_dim + 1] - self.time_bounds[0]
            lift = lift + elapsed * velocity
        return lift

    def initial_distance(self, coordinates: Tensor) -> Tensor:
        start, end = self.time_bounds
        tau = (coordinates[:, self.time_dim : self.time_dim + 1] - start) / (end - start)
        if self.initial_velocity_target(coordinates[:1]) is not None:
            return tau.square()
        return tau

    def boundary_lift(self, coordinates: Tensor, data=None) -> Tensor:
        raise NotImplementedError(f"{type(self).__name__} has no hard boundary ansatz")

    def boundary_distance(self, coordinates: Tensor) -> Tensor:
        raise NotImplementedError(f"{type(self).__name__} has no hard boundary ansatz")

    def hard_ansatz(self, coordinates: Tensor, terms) -> tuple[Tensor, Tensor]:
        lift = torch.zeros_like(coordinates[:, :1])
        distance = torch.ones_like(lift)
        initial = "initial" in terms and self.time_dependent
        if initial:
            lift = self.initial_lift(coordinates)
            distance = self.initial_distance(coordinates)
        if "boundary" in terms:
            data = None if not initial else (
                lambda points: self.boundary_target(points) - self.initial_lift(points))
            lift = lift + self.boundary_lift(coordinates, data)
            distance = distance * self.boundary_distance(coordinates)
        return lift, distance


    def loss_terms(
        self, model: torch.nn.Module, interior: Tensor, boundary: Tensor, initial: Tensor | None = None
    ) -> dict[str, Tensor]:
        interior = interior.detach().requires_grad_(True)
        residual_loss = self.residual(model, interior).square().mean()
        hard = getattr(model, "hard_terms", ())
        boundary_loss = torch.zeros((), device=interior.device)
        initial_loss = torch.zeros((), device=interior.device)
        if "boundary" not in hard:
            boundary_loss = (model(boundary) - self.boundary_target(boundary)).square().mean()
        if initial is not None and "initial" not in hard:
            target = self.initial_target(initial)
            if target is not None:
                initial_loss = (model(initial) - target).square().mean()
            velocity_target = self.initial_velocity_target(initial)
            if velocity_target is not None:
                initial = initial.detach().requires_grad_(True)
                velocity = derivative(model(initial), initial, self.time_dim)
                initial_loss = initial_loss + (velocity - velocity_target).square().mean()
        return {"residual": residual_loss, "boundary": boundary_loss, "initial": initial_loss}

    def loss(self, model, interior, boundary, initial=None, weights=(1.0, 1.0, 1.0)):
        terms = self.loss_terms(model, interior, boundary, initial)
        return sum(weight * terms[name] for weight, name in zip(weights, terms))

    def sample_batch(self, n_interior: int, n_boundary: int, n_initial: int = 0,
                     device=None, generator: torch.Generator | None = None):
        initial = (self.initial_points(n_initial, device, generator)
                   if n_initial and self.time_dependent else None)
        return (self.sample_interior(n_interior, device, generator),
                self.boundary_points(n_boundary, device, generator), initial)

    def l2_error(self, model: torch.nn.Module, n: int = 4096, device=None,
                 generator: torch.Generator | None = None) -> Tensor | None:
        points = self.sample_interior(n, device, generator)
        exact = self.exact_solution(points)
        if exact is None:
            return None
        with torch.no_grad():
            predicted = model(points)
        return (predicted - exact).norm() / exact.norm()


@dataclass
class DirichletBox(PDE):
    def boundary_points(self, n: int, device=None, generator=None) -> Tensor:
        points = self.sample_interior(n, device, generator)
        if self.spatial_dim == 1:
            endpoints = torch.tensor(self.spatial_bounds[0], device=device)
            points[:, 0] = endpoints[torch.arange(n, device=device) % 2]
            return points
        dimensions = torch.randint(self.spatial_dim, (n,),
                                   generator=generator).to(device)
        upper_side = torch.randint(2, (n,), generator=generator).bool().to(device)
        for dimension in range(self.spatial_dim):
            mask = dimensions == dimension
            points[mask, dimension] = torch.where(
                upper_side[mask],
                torch.tensor(self.spatial_bounds[dimension][1], device=device),
                torch.tensor(self.spatial_bounds[dimension][0], device=device),
            )
        return points

    def boundary_target(self, coordinates: Tensor) -> Tensor:
        exact = self.exact_solution(coordinates)
        if exact is not None:
            return exact
        return torch.zeros((len(coordinates), 1), device=coordinates.device)

    def _tables(self, like: Tensor) -> dict[str, Tensor]:
        cache = self.__dict__.setdefault("_table_cache", {})
        key = (like.device, like.dtype)
        if key not in cache:
            d = self.spatial_dim
            sets = [sides for sides in itertools.product((None, 0, 1), repeat=d)
                    if any(side is not None for side in sides)]
            double = dict(dtype=torch.float64)
            pinned = torch.zeros(len(sets), 1, self.input_dim, dtype=torch.bool)
            bounds = torch.zeros(len(sets), 1, self.input_dim, **double)
            offset = torch.ones(len(sets), 1, d, **double)
            slope = torch.zeros(len(sets), 1, d, **double)
            sign = -torch.ones(len(sets), 1, 1, **double)
            for row, sides in enumerate(sets):
                for dimension, side in enumerate(sides):
                    if side is None:
                        continue
                    pinned[row, 0, dimension] = True
                    bounds[row, 0, dimension] = self.spatial_bounds[dimension][side]
                    offset[row, 0, dimension] = 0.0 if side else 1.0
                    slope[row, 0, dimension] = 1.0 if side else -1.0
                    sign[row] = -sign[row]
            box = torch.tensor(self.spatial_bounds, **double).to(*key)
            tables = dict(bounds=bounds, offset=offset, slope=slope, sign=sign)
            cache[key] = {name: table.to(*key) for name, table in tables.items()}
            cache[key].update(pinned=pinned.to(like.device), low=box[:, 0],
                              span=box[:, 1] - box[:, 0])
        return cache[key]

    def _fractions(self, coordinates: Tensor) -> Tensor:
        tables = self._tables(coordinates)
        return (coordinates[:, : self.spatial_dim] - tables["low"]) / tables["span"]

    def boundary_distance(self, coordinates: Tensor) -> Tensor:
        s = self._fractions(coordinates)
        bumps = 4 * s * (1 - s)
        distance = bumps[:, :1]
        for dimension in range(1, self.spatial_dim):
            distance = distance * bumps[:, dimension : dimension + 1]
        return distance

    def boundary_lift(self, coordinates: Tensor, data=None) -> Tensor:
        data = data or self.boundary_target
        tables = self._tables(coordinates)
        points = torch.where(tables["pinned"], tables["bounds"], coordinates)
        factors = tables["offset"] + tables["slope"] * self._fractions(coordinates)
        weights = tables["sign"]
        for dimension in range(self.spatial_dim):
            weights = weights * factors[..., dimension : dimension + 1]
        values = data(points.reshape(-1, self.input_dim)).reshape(weights.shape)
        return (weights * values).sum(0)


HARD_MODES = {
    "none": (),
    "boundary": ("boundary",),
    "initial": ("initial",),
    "both": ("boundary", "initial"),
}


def hard_mode(value) -> str:
    if isinstance(value, bool):
        value = "both" if value else "none"
    if not isinstance(value, str) or value not in HARD_MODES:
        raise ValueError(f"hard_constraints must be one of {list(HARD_MODES)} "
                         f"(or True/False), got {value!r}")
    return value


class HardConstraint(torch.nn.Module):
    def __init__(self, network: torch.nn.Module, pde: PDE,
                 terms=("boundary", "initial")):
        super().__init__()
        self.network = network
        self.pde = pde
        self.hard_terms = frozenset(terms)

    def forward(self, coordinates: Tensor) -> Tensor:
        lift, distance = self.pde.hard_ansatz(coordinates, self.hard_terms)
        return lift + distance * self.network(coordinates)


class Poisson1DSin(DirichletBox):
    collocation = (32, 2, 0)

    def __init__(self):
        super().__init__(1, False, [(-1.0, 1.0)])

    def residual(self, model, x):
        return second_derivative(model(x), x, 0) + torch.pi**2 * torch.sin(torch.pi * x[:, :1])

    def exact_solution(self, x):
        return torch.sin(torch.pi * x[:, :1])


class Poisson2DSin(DirichletBox):
    collocation = (400, 100, 0)

    def __init__(self):
        super().__init__(2, False, [(0.0, 1.0), (0.0, 1.0)])

    def residual(self, model, x):
        u = model(x)
        forcing = 2 * torch.pi**2 * torch.sin(torch.pi * x[:, :1]) * torch.sin(torch.pi * x[:, 1:2])
        return -laplacian(u, x, self.spatial_dim) - forcing

    def exact_solution(self, x):
        return torch.sin(torch.pi * x[:, :1]) * torch.sin(torch.pi * x[:, 1:2])


class Helmholtz2D(DirichletBox):
    collocation = (256, 64, 0)

    def __init__(self, a1: int = 1, a2: int = 4, k: float = 1.0):
        super().__init__(2, False, [(-1.0, 1.0), (-1.0, 1.0)])
        self.a1, self.a2, self.k = a1, a2, k

    def residual(self, model, coordinates):
        u = model(coordinates)
        forcing = (self.k**2 - (self.a1**2 + self.a2**2) * torch.pi**2) \
            * self.exact_solution(coordinates)
        return laplacian(u, coordinates, self.spatial_dim) + self.k**2 * u - forcing

    def exact_solution(self, coordinates):
        return (torch.sin(self.a1 * torch.pi * coordinates[:, :1])
                * torch.sin(self.a2 * torch.pi * coordinates[:, 1:2]))


class Heat1D(DirichletBox):
    collocation = (80, 24, 24)

    def __init__(self, alpha: float = 0.1, t_final: float = 1.0):
        super().__init__(1, True, [(0.0, 1.0)], (0.0, t_final))
        self.alpha = alpha

    def residual(self, model, coordinates):
        u = model(coordinates)
        u_t = derivative(u, coordinates, self.time_dim)
        u_xx = second_derivative(u, coordinates, 0)
        return u_t - self.alpha * u_xx

    def exact_solution(self, coordinates):
        x, t = coordinates[:, :1], coordinates[:, 1:2]
        return torch.sin(torch.pi * x) * torch.exp(-torch.pi**2 * self.alpha * t)


class Wave1D(DirichletBox):
    collocation = (100, 24, 24)

    def __init__(self, c: float = 1.0, t_final: float = 1.0):
        super().__init__(1, True, [(0.0, 1.0)], (0.0, t_final))
        self.c = c

    def residual(self, model, coordinates):
        u = model(coordinates)
        u_tt = second_derivative(u, coordinates, self.time_dim)
        u_xx = second_derivative(u, coordinates, 0)
        return u_tt - self.c**2 * u_xx

    def exact_solution(self, coordinates):
        x, t = coordinates[:, :1], coordinates[:, 1:2]
        return torch.sin(torch.pi * x) * torch.cos(torch.pi * self.c * t)

    def initial_velocity_target(self, coordinates):
        return torch.zeros((len(coordinates), 1), device=coordinates.device)


class Burgers1D(DirichletBox):
    collocation = (1500, 0, 0)
    quadrature_nodes = 96

    def __init__(self, nu: float = 0.01 / torch.pi):
        super().__init__(1, True, [(-1.0, 1.0)], (0.0, 1.0))
        self.nu = nu
        import numpy
        nodes, weights = numpy.polynomial.hermite.hermgauss(self.quadrature_nodes)
        self._nodes = torch.from_numpy(nodes)
        self._weights = torch.from_numpy(weights)

    def exact_solution(self, coordinates):
        x = coordinates[:, :1]
        t = coordinates[:, 1:2].clamp_min(0.0)
        dtype = coordinates.dtype
        nodes = self._nodes.to(coordinates.device, dtype)
        weights = self._weights.to(coordinates.device, dtype)
        shifted = x - torch.sqrt(4.0 * self.nu * t) * nodes
        density = torch.exp(-torch.cos(torch.pi * shifted) / (2 * torch.pi * self.nu))
        numerator = (weights * torch.sin(torch.pi * shifted) * density).sum(1, keepdim=True)
        denominator = (weights * density).sum(1, keepdim=True)
        return -numerator / denominator

    def residual(self, model, coordinates):
        u = model(coordinates)
        u_t = derivative(u, coordinates, self.time_dim)
        u_x = derivative(u, coordinates, 0)
        u_xx = second_derivative(u, coordinates, 0)
        return u_t + u * u_x - self.nu * u_xx

    def initial_target(self, coordinates):
        return -torch.sin(torch.pi * coordinates[:, :1])

    def boundary_target(self, coordinates):
        return torch.zeros((len(coordinates), 1), device=coordinates.device)
