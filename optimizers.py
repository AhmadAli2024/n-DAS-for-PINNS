"""Optimizers on a flat parameter vector: SGD, heavy-ball SGD, Adam, BFGS, L-BFGS,
Gauss-Newton (fixed damping, Levenberg-Marquardt, matrix-free CG, leaky), and Newton,
with an optional line search (backtracking, strong Wolfe, trust region) and an optional
restriction of the step to the dominant aligned subspace of the gradient."""
from __future__ import annotations

import warnings
from collections import deque

import torch

import spectral

Tensor = torch.Tensor


def flatten(tensors) -> Tensor:
    return torch.cat([tensor.reshape(-1) for tensor in tensors])


class Optimizer:
    def __init__(self, parameters, lr=1e-3, line_search=None,
                 armijo_c=1e-4, wolfe_c2=0.9, shrink=0.5, max_backtracks=30,
                 projection=None, projection_coverage=0.95,
                 projection_every=10, projection_rank=20,
                 projection_iterations=10, projection_role="apply",
                 top_k=None, top_das=None,
                 selection_gradient="batch", gradient_noise="none",
                 search_gradient="projected",
                 trust_radius=1.0, trust_eta=0.1, trust_max=1e3,
                 projection_floor=1e-8, projection_nonnegative=False):
        self.parameters = [p for p in parameters if p.requires_grad]
        assert self.parameters, "no trainable parameters"
        assert projection in (None, "exact", "estimated", "arpack"), projection
        assert line_search in (None, "backtracking", "wolfe",
                               "trust_region"), line_search
        assert search_gradient in ("projected", "full"), search_gradient
        assert selection_gradient in ("batch", "full"), selection_gradient
        assert gradient_noise in ("none", "average", "subtract"), gradient_noise
        assert top_das is None or int(top_das) >= 1, top_das
        self.gradient_noise = gradient_noise
        assert projection_role in ("apply", "apply_gradient",
                                   "apply_curvature", "observe"), projection_role
        self.selection_gradient = selection_gradient
        self.search_gradient = search_gradient
        self.projection_observe = projection_role == "observe"
        self.projection_selection = ("curvature" if projection_role == "apply_curvature"
                                     else "gradient")
        self.lr = lr
        self.line_search = line_search
        self.armijo_c = armijo_c
        self.wolfe_c2 = wolfe_c2
        self.shrink = shrink
        self.max_backtracks = max_backtracks
        self.trust_radius = trust_radius
        self.trust_eta = trust_eta
        self.trust_max = trust_max
        self.projection = projection
        self.projection_coverage = projection_coverage
        self.projection_floor = projection_floor
        self.projection_nonnegative = projection_nonnegative
        self.projection_every = projection_every
        self.projection_rank = projection_rank
        self.projection_iterations = projection_iterations
        self.top_k = top_k
        self.top_das = top_das
        self.previous: tuple[Tensor, Tensor] | None = None
        self.last_step_size: float | None = None
        self.last_subspace_dim: int | None = None
        self.last_basis: Tensor | None = None
        self.last_selected_indices: Tensor | None = None
        self.last_selected_energy: Tensor | None = None
        self.last_treated_gradient: Tensor | None = None
        self.last_top_alignment: float | None = None
        self.last_selection_basis: Tensor | None = None
        self.last_pool_energy: Tensor | None = None
        self.last_curvature_ratio: float | None = None
        self.step_count = 0
        self.eigenvectors: Tensor | None = None
        self.eigenvalues: Tensor | None = None
        self.pool_from_svd = False
        self.generator: torch.Generator | None = None
        self.hessian_from_batch = False
        self.hessian_closure = None
        self.search_closure = None


    def get_flat(self) -> Tensor:
        return flatten([p.detach() for p in self.parameters]).clone()

    @torch.no_grad()
    def set_flat(self, x: Tensor) -> None:
        offset = 0
        for parameter in self.parameters:
            n = parameter.numel()
            parameter.copy_(x[offset : offset + n].view_as(parameter))
            offset += n


    def gradient(self, loss: Tensor) -> Tensor:
        grads = torch.autograd.grad(loss, self.parameters)
        return flatten([g.detach() for g in grads])

    def direction(self, gradient: Tensor) -> Tensor:
        raise NotImplementedError

    def update_memory(self, s: Tensor, y: Tensor) -> None:
        pass


    def observe(self, x: Tensor, gradient: Tensor) -> None:
        self.step_count += 1
        if self.previous is not None:
            x_previous, g_previous = self.previous
            s = x - x_previous
            if bool((s != 0).any()):
                self.update_memory(s, gradient - g_previous)
        self.previous = (x, gradient)


    def refresh_eigenvectors(self, loss_closure) -> None:
        if self.hessian_closure is not None and not self.hessian_from_batch:
            loss_closure = self.hessian_closure
        self.pool_from_svd = False
        if self.projection == "exact":
            _, self.eigenvalues, self.eigenvectors = spectral.exact_hessian(
                loss_closure, self.parameters)
        elif self.projection == "arpack":
            self.eigenvalues, self.eigenvectors = spectral.arpack_eigenvectors(
                loss_closure, self.parameters, rank=self.projection_rank)
        else:
            self.eigenvalues, self.eigenvectors = spectral.estimated_eigenvectors(
                loss_closure, self.parameters, rank=self.projection_rank,
                iterations=self.projection_iterations,
                initial=self.eigenvectors, generator=self.generator)

    def project(self, gradient: Tensor, loss_closure, extras=None) -> Tensor:
        if self.projection is None:
            return gradient
        due = self.step_count % self.projection_every == 0
        if due or self.eigenvectors is None:
            self.refresh_eigenvectors(loss_closure)
        if self.eigenvectors is None:
            self.last_subspace_dim = None
            self.last_basis = None
            self.last_selection_basis = None
            self.last_pool_energy = None
            self.last_curvature_ratio = None
            self.last_selected_indices = None
            self.last_selected_energy = None
            return gradient
        if self.gradient_noise != "none":
            extras = None
        selecting = gradient
        if self.selection_gradient == "full" and self.hessian_closure is not None:
            selecting = spectral.flat_grad(self.hessian_closure(),
                                           self.parameters).detach()
        if self.projection_selection == "curvature":
            basis, energy, indices = spectral.smallest_curvature_subspace(
                selecting, self.eigenvectors, self.eigenvalues,
                self.projection_coverage, top=self.top_das)
            for extra_gradient in extras or ():
                basis, _, indices = spectral.smallest_curvature_subspace(
                    extra_gradient, self.eigenvectors, self.eigenvalues,
                    self.projection_coverage, indices, top=self.top_das)
        else:
            full = self.eigenvectors.shape[1] == self.eigenvectors.shape[0]
            values = self.eigenvalues if full else None
            floor = self.projection_floor
            if full and self.pool_from_svd:
                values = self.eigenvalues.clamp_min(0).sqrt()
                floor = self.projection_floor ** 0.5
            basis, energy, indices = spectral.smallest_energy_subspace(
                selecting, self.eigenvectors, self.projection_coverage,
                top=self.top_das, eigenvalues=values,
                relative_floor=floor,
                nonnegative=self.projection_nonnegative)
            for extra_gradient in extras or ():
                basis, _, indices = spectral.smallest_energy_subspace(
                    extra_gradient, self.eigenvectors, self.projection_coverage,
                    indices, top=self.top_das, eigenvalues=values,
                    relative_floor=floor,
                    nonnegative=self.projection_nonnegative)

        self.last_subspace_dim = basis.shape[1]
        self.last_selection_basis = basis
        self.last_pool_energy = spectral.gradient_energy(gradient, self.eigenvectors)
        order = torch.argsort(self.eigenvalues, descending=True)
        k = self.top_k or self.projection_rank
        top = order[: min(k, len(order))]
        self.last_top_alignment = self.last_pool_energy[top].sum().sqrt().item()
        self.last_selected_indices = indices
        self.last_selected_energy = energy[indices]
        self.last_curvature_ratio = spectral.curvature_ratio(
            gradient, self.eigenvalues, self.eigenvectors.T @ gradient, indices)
        if self.projection_observe:
            self.last_basis = None
            return gradient
        self.last_basis = basis
        return basis @ (basis.T @ gradient)


    def fallback_step(self) -> float:
        return 0.0 if self.search_closure is not None else self.lr

    def backtrack(self, closure, x0: Tensor, f0: float, gradient: Tensor,
                  direction: Tensor) -> float:
        slope = gradient.dot(direction).item()
        t = self.lr
        for _ in range(self.max_backtracks):
            self.set_flat(x0 + t * direction)
            accepted = closure().item() <= f0 + self.armijo_c * t * slope
            if accepted:
                self.set_flat(x0)
                return t
            t *= self.shrink
        self.set_flat(x0)
        return self.fallback_step()

    def wolfe(self, closure, x0: Tensor, f0: float, gradient: Tensor,
              direction: Tensor) -> float:
        slope0 = gradient.dot(direction).item()
        if slope0 >= 0:
            return self.fallback_step()

        def evaluate(t: float) -> tuple[float, float]:
            self.set_flat(x0 + t * direction)
            loss = closure()
            trial_gradient = self.gradient(loss)
            if self.search_gradient == "projected" and self.last_basis is not None:
                trial_gradient = self.last_basis @ (self.last_basis.T @ trial_gradient)
            return loss.item(), trial_gradient.dot(direction).item()

        def zoom(low: float, high: float, f_low: float) -> float:
            for _ in range(self.max_backtracks):
                t = 0.5 * (low + high)
                f_t, slope_t = evaluate(t)
                if f_t > f0 + self.armijo_c * t * slope0 or f_t >= f_low:
                    high = t
                    continue
                if abs(slope_t) <= -self.wolfe_c2 * slope0:
                    return t
                if slope_t * (high - low) >= 0:
                    high = low
                low, f_low = t, f_t
            return low

        t_previous, f_previous = 0.0, f0
        t, result = self.lr, None
        for iteration in range(self.max_backtracks):
            f_t, slope_t = evaluate(t)
            if f_t > f0 + self.armijo_c * t * slope0 or (iteration > 0 and f_t >= f_previous):
                result = zoom(t_previous, t, f_previous)
                break
            if abs(slope_t) <= -self.wolfe_c2 * slope0:
                result = t
                break
            if slope_t >= 0:
                result = zoom(t, t_previous, f_t)
                break
            t_previous, f_previous = t, f_t
            t = min(2.0 * t, 100.0 * self.lr)
        self.set_flat(x0)
        return t if result is None else result

    def trust_region(self, closure, x0: Tensor, f0: float, gradient: Tensor,
                     direction: Tensor) -> float:
        direction_norm = direction.norm().item()
        slope = gradient.dot(direction).item()
        capped = lambda: min(self.lr, self.trust_radius / max(direction_norm, 1e-30))
        if slope >= 0 or direction_norm == 0.0:
            return capped()
        for _ in range(self.max_backtracks):
            t = capped()
            self.set_flat(x0 + t * direction)
            actual = f0 - closure().item()
            predicted = -t * slope
            ratio = actual / predicted if predicted > 0 else float("-inf")
            if ratio < 0.25:
                self.trust_radius = max(0.25 * self.trust_radius, 1e-16)
            elif ratio > 0.75 and t * direction_norm >= 0.99 * self.trust_radius:
                self.trust_radius = min(2.0 * self.trust_radius, self.trust_max)
            if ratio >= self.trust_eta:
                self.set_flat(x0)
                return t
        self.set_flat(x0)
        return capped()

    def search(self, closure, x0: Tensor, f0: float, raw_gradient: Tensor,
               projected_gradient: Tensor, direction: Tensor) -> float:
        if self.line_search is None:
            return self.lr
        if self.search_closure is not None:
            closure = self.search_closure
            f0 = closure().item()
        yardstick = (projected_gradient if self.search_gradient == "projected"
                     else raw_gradient)
        if self.line_search == "backtracking":
            return self.backtrack(closure, x0, f0, yardstick, direction)
        if self.line_search == "wolfe":
            return self.wolfe(closure, x0, f0, yardstick, direction)
        return self.trust_region(closure, x0, f0, yardstick, direction)


    def denoise(self, gradient: Tensor, extra_gradients) -> Tensor:
        if self.gradient_noise == "average" and extra_gradients:
            gradient = torch.stack([gradient, *extra_gradients]).mean(0)
        elif self.gradient_noise == "subtract":
            if extra_gradients:
                gradient = torch.stack(list(extra_gradients)).mean(0)
            elif self.hessian_closure is not None:
                gradient = spectral.flat_grad(self.hessian_closure(),
                                              self.parameters).detach()
        self.last_treated_gradient = gradient
        return gradient

    def step(self, closure, extra=None) -> Tensor:
        x0 = self.get_flat()
        loss = closure()
        extra_gradients = None
        if extra:
            extra_gradients = [self.gradient(extra_closure())
                               for extra_closure in extra]
        gradient = self.denoise(self.gradient(loss), extra_gradients)
        projected = self.project(gradient, closure, extra_gradients)
        self.observe(x0, projected)
        direction = self.direction(projected)
        t = self.search(closure, x0, loss.item(), gradient, projected, direction)
        self.last_step_size = t
        self.set_flat(x0 + t * direction)
        return loss.detach()


class SGD(Optimizer):
    def __init__(self, parameters, lr=1e-2, momentum=0.0,projection_source="gauss_newton", **kwargs):
        super().__init__(parameters, lr, **kwargs)
        self.momentum = momentum
        self.velocity: Tensor | None = None
        self.projection_source = projection_source


    def direction(self, gradient):
        if self.momentum == 0.0:
            return -gradient
        if self.velocity is None:
            self.velocity = torch.zeros_like(gradient)
        self.velocity = self.momentum * self.velocity + gradient
        return -self.velocity

class SGDHeavy(Optimizer):
    def __init__(self, parameters, lr=1e-2, **kwargs):
        super().__init__(parameters, lr, **kwargs)
        self.lag: Tensor | None = None

    def direction(self, gradient):
        return -gradient

    def step(self, closure, extra=None) -> Tensor:
        x0 = self.get_flat()
        loss = closure()
        extra_gradients = None
        if extra:
            extra_gradients = [self.gradient(extra_closure())
                               for extra_closure in extra]
        gradient = self.denoise(self.gradient(loss), extra_gradients)
        projected = self.project(gradient, closure, extra_gradients)
        self.observe(x0, projected)
        direction = self.direction(projected)
        t = self.search(closure, x0, loss.item(), gradient, projected, direction)
        self.last_step_size = t
        if self.lag is None:
            self.set_flat(x0 + t * direction)
        else:
            self.set_flat(x0 + t * direction + 0.9 * (x0 - self.lag))
        self.lag = x0.clone().detach()
        return loss.detach()

class Adam(Optimizer):
    def __init__(self, parameters, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, **kwargs):
        super().__init__(parameters, lr, **kwargs)
        self.betas, self.eps = betas, eps
        self.first_moment: Tensor | None = None
        self.second_moment: Tensor | None = None
        self.count = 0

    def direction(self, gradient):
        if self.first_moment is None:
            self.first_moment = torch.zeros_like(gradient)
            self.second_moment = torch.zeros_like(gradient)
        beta1, beta2 = self.betas
        self.count += 1
        self.first_moment = beta1 * self.first_moment + (1 - beta1) * gradient
        self.second_moment = beta2 * self.second_moment + (1 - beta2) * gradient.square()
        first_hat = self.first_moment / (1 - beta1**self.count)
        second_hat = self.second_moment / (1 - beta2**self.count)
        return -first_hat / (second_hat.sqrt() + self.eps)


class BFGS(Optimizer):
    def __init__(self, parameters, lr=1.0, line_search="wolfe", **kwargs):
        super().__init__(parameters, lr, line_search=line_search, **kwargs)
        self.inverse_hessian: Tensor | None = None

    def update_memory(self, s, y):
        sy = s.dot(y)
        if sy <= 1e-10 * s.norm() * y.norm():
            return
        if self.inverse_hessian is None:
            self.inverse_hessian = (sy / y.dot(y)) * torch.eye(
                len(s), dtype=s.dtype, device=s.device)
        H, rho = self.inverse_hessian, 1.0 / sy
        Hy = H @ y
        self.inverse_hessian = (
            H
            - rho * (torch.outer(s, Hy) + torch.outer(Hy, s))
            + rho * (1 + rho * y.dot(Hy)) * torch.outer(s, s)
        )

    def direction(self, gradient):
        if self.inverse_hessian is None:
            return -gradient
        return -self.inverse_hessian @ gradient


class LBFGS(Optimizer):
    def __init__(self, parameters, lr=1.0, history=10, line_search="wolfe", **kwargs):
        super().__init__(parameters, lr, line_search=line_search, **kwargs)
        self.pairs: deque[tuple[Tensor, Tensor, float]] = deque(maxlen=history)

    def update_memory(self, s, y):
        sy = s.dot(y)
        if sy > 1e-10 * s.norm() * y.norm():
            self.pairs.append((s, y, 1.0 / sy.item()))
        else:
            self.pairs.clear()

    def direction(self, gradient):
        q = gradient.clone()
        alphas = []
        for s, y, rho in reversed(self.pairs):
            alpha = rho * s.dot(q)
            alphas.append(alpha)
            q -= alpha * y
        if self.pairs:
            s, y, _ = self.pairs[-1]
            q *= s.dot(y) / y.dot(y)
        for (s, y, rho), alpha in zip(self.pairs, reversed(alphas)):
            beta = rho * y.dot(q)
            q += (alpha - beta) * s
        return -q


class GaussNewton(Optimizer):
    def __init__(self, parameters, lr=1.0, damping=1e-6,
                 projection_source="hessian", line_search="backtracking",
                 **kwargs):
        kwargs.setdefault("projection_nonnegative", True)
        super().__init__(parameters, lr, line_search=line_search, **kwargs)
        assert projection_source in ("hessian", "gauss_newton"), projection_source
        self.projection_source = projection_source
        self._step_jacobian = None
        self.full_residual_closure = None
        self.damping = damping

    def jacobian(self, residuals: Tensor, chunk_size: int = 4096) -> Tensor:
        residuals = residuals.reshape(-1)
        count = residuals.numel()
        if not getattr(self, "_jacobian_loop", False):
            try:
                blocks = []
                for start in range(0, count, chunk_size):
                    stop = min(start + chunk_size, count)
                    cotangents = torch.zeros(stop - start, count, dtype=residuals.dtype,
                                             device=residuals.device)
                    cotangents[torch.arange(stop - start), torch.arange(start, stop)] = 1.0
                    grads = torch.autograd.grad(residuals, self.parameters,
                                                grad_outputs=cotangents,
                                                is_grads_batched=True,
                                                retain_graph=True)
                    blocks.append(torch.cat(
                        [g.reshape(stop - start, -1) for g in grads], dim=1))
                return torch.cat(blocks).detach()
            except Exception:
                self._jacobian_loop = True
        rows = []
        for index in range(count):
            grads = torch.autograd.grad(residuals[index], self.parameters,
                                        retain_graph=True)
            rows.append(flatten([g.detach() for g in grads]))
        return torch.stack(rows)


    def refresh_eigenvectors(self, loss_closure) -> None:
        if self.projection_source == "gauss_newton":
            if self.full_residual_closure is not None:
                residuals = self.full_residual_closure().reshape(-1)
                jacobian = self.jacobian(residuals)
            elif self._step_jacobian is not None:
                jacobian = self._step_jacobian
            else:
                return
            self.eigenvalues, self.eigenvectors = spectral.jacobian_pool(jacobian)
            self.pool_from_svd = True
            return
        super().refresh_eigenvectors(loss_closure)

    def solve(self, jacobian: Tensor, gradient: Tensor,
              projected: Tensor) -> Tensor:
        if self.last_basis is not None:
            basis = self.last_basis
            jacobian_basis = jacobian @ basis
            reduced = jacobian_basis.T @ jacobian_basis
            reduced.diagonal().add_(self.damping)
            coefficients = torch.linalg.solve(reduced, -(basis.T @ gradient))
            return basis @ coefficients
        normal_matrix = jacobian.T @ jacobian
        normal_matrix.diagonal().add_(self.damping)
        return torch.linalg.solve(normal_matrix, -gradient)

    def step(self, residual_closure, extra=None) -> Tensor:
        scalar_closure = lambda: 0.5 * residual_closure().square().sum()
        x0 = self.get_flat()
        residuals = residual_closure().reshape(-1)
        jacobian = self.jacobian(residuals)
        residuals = residuals.detach()
        loss = 0.5 * residuals.square().sum()
        if self.projection_source == "gauss_newton":
            self._step_jacobian = jacobian
        gradient = jacobian.T @ residuals
        extra_gradients = None
        if extra:
            extra_gradients = [self.gradient(extra_closure())
                               for extra_closure in extra]
        gradient = self.denoise(gradient, extra_gradients)
        projected = self.project(gradient, scalar_closure, extra_gradients)
        self.observe(x0, projected)
        direction = self.solve(jacobian, gradient, projected)
        t = self.search(scalar_closure, x0, loss.item(), gradient, projected,
                        direction)
        self.last_step_size = t
        self.set_flat(x0 + t * direction)
        return loss


class GaussNewtonLM(GaussNewton):
    def __init__(self, parameters, lr=1.0, damping=None,
                 projection_source="hessian", line_search=None,
                 damping_power=2.0, damping_floor=1e-12, accept_ratio=1e-4,
                 **kwargs):
        super().__init__(parameters, lr=lr, damping=damping,
                         projection_source=projection_source,
                         line_search=line_search, **kwargs)
        if line_search is not None:
            warnings.warn("GaussNewtonLM steers its step with the adaptive damping "
                          f"loop; line_search={line_search!r} is ignored", stacklevel=2)
        self.damping_power = damping_power
        self.damping_floor = damping_floor
        self.accept_ratio = accept_ratio
        self.mu: float | None = None
        self.nu = 2.0
        self.last_gain_ratio: float | None = None
        self.last_damping_tries: int | None = None

    def solve(self, jacobian: Tensor, gradient: Tensor, projected: Tensor,
              damping: float | None = None) -> Tensor:
        damping = self.damping if damping is None else damping
        if self.last_basis is not None:
            basis = self.last_basis
            jacobian_basis = jacobian @ basis
            matrix = jacobian_basis.T @ jacobian_basis
            rhs = -(basis.T @ gradient)
        else:
            basis = None
            matrix = jacobian.T @ jacobian
            rhs = -gradient
        matrix.diagonal().add_(damping)
        factor, info = torch.linalg.cholesky_ex(matrix)
        if info.item() == 0:
            solution = torch.cholesky_solve(rhs[:, None], factor).squeeze(1)
        else:
            solution = torch.linalg.solve(matrix, rhs)
        return solution if basis is None else basis @ solution

    def solve_reduced(self, gram: Tensor, rhs: Tensor, damping: float) -> Tensor:
        matrix = gram.clone()
        matrix.diagonal().add_(damping)
        factor, info = torch.linalg.cholesky_ex(matrix)
        if info.item() == 0:
            return torch.cholesky_solve(rhs[:, None], factor).squeeze(1)
        return torch.linalg.solve(matrix, rhs)

    def step(self, residual_closure, extra=None) -> Tensor:
        scalar_closure = lambda: 0.5 * residual_closure().square().sum()
        x0 = self.get_flat()
        residuals = residual_closure().reshape(-1)
        jacobian = self.jacobian(residuals)
        residuals = residuals.detach()
        loss = 0.5 * residuals.square().sum()
        if self.projection_source == "gauss_newton":
            self._step_jacobian = jacobian
        gradient = jacobian.T @ residuals
        extra_gradients = None
        if extra:
            extra_gradients = [self.gradient(extra_closure())
                               for extra_closure in extra]
        gradient = self.denoise(gradient, extra_gradients)
        projected = self.project(gradient, scalar_closure, extra_gradients)
        self.observe(x0, projected)

        judge = self.search_closure if self.search_closure is not None else scalar_closure
        f0 = judge().item() if self.search_closure is not None else loss.item()
        scale = (1.0 if self.damping_power is None
                 else max(residuals.norm().item() ** self.damping_power, 1e-300))
        basis = self.last_basis
        projected_jacobian = jacobian @ basis if basis is not None else jacobian
        gram = projected_jacobian.T @ projected_jacobian
        rhs = -(basis.T @ gradient) if basis is not None else -gradient
        if self.mu is None:
            first = (self.damping if self.damping is not None
                     else 1e-3 * projected_jacobian.square().sum(0).max().item())
            self.mu = first / scale
        floor = self.damping_floor * projected_jacobian.square().sum().item()
        t, direction, rho, tries = 0.0, torch.zeros_like(x0), float("nan"), 0
        for tries in range(1, self.max_backtracks + 1):
            self.damping = max(self.mu * scale, floor)
            self.mu = self.damping / scale
            coefficients = self.solve_reduced(gram, rhs, self.damping)
            direction = coefficients if basis is None else basis @ coefficients
            trial = self.lr * direction
            reduced_step = self.lr * coefficients
            predicted = (rhs.dot(reduced_step)
                         - 0.5 * (projected_jacobian @ reduced_step).square().sum()).item()
            if predicted <= 0:
                break
            self.set_flat(x0 + trial)
            rho = (f0 - judge().item()) / predicted
            if rho > self.accept_ratio:
                self.mu *= max(1 / 3, 1 - (2 * rho - 1) ** 3)
                self.nu = 2.0
                t = self.lr
                break
            self.mu *= self.nu
            self.nu *= 2
        else:
            t = self.fallback_step()
        self.last_gain_ratio, self.last_damping_tries = rho, tries
        self.last_step_size = t
        self.set_flat(x0 + t * direction)
        return loss


class GaussNewtonCG(GaussNewtonLM):
    def __init__(self, parameters, lr=1.0, damping=None, cg_iterations=30,
                 cg_tolerance=1e-10, projection_source="hessian",
                 line_search=None, **kwargs):
        assert projection_source == "hessian", (
            "GaussNewtonCG is matrix-free: use projection_source='hessian'")
        super().__init__(parameters, lr=lr, damping=damping,
                         projection_source=projection_source,
                         line_search=line_search, **kwargs)
        self.cg_iterations = cg_iterations
        self.cg_tolerance = cg_tolerance
        self.last_cg_iterations: int | None = None

    def _flat_grads(self, grads) -> Tensor:
        return torch.cat([(grad if grad is not None else torch.zeros_like(parameter)).reshape(-1)
                          for grad, parameter in zip(grads, self.parameters)])

    def linearize(self, residual_closure):
        residuals = residual_closure().reshape(-1)
        dummy = torch.zeros_like(residuals, requires_grad=True)
        jt_dummy = self._flat_grads(torch.autograd.grad(
            residuals, self.parameters, grad_outputs=dummy, create_graph=True,
            allow_unused=True))

        def jvp(vector: Tensor) -> Tensor:
            return torch.autograd.grad(jt_dummy, dummy, grad_outputs=vector,
                                       retain_graph=True)[0].detach()

        def vjp(vector: Tensor) -> Tensor:
            return self._flat_grads(torch.autograd.grad(
                residuals, self.parameters, grad_outputs=vector, retain_graph=True,
                allow_unused=True)).detach()
        return residuals.detach(), jvp, vjp

    def conjugate_gradient(self, apply, rhs: Tensor) -> tuple[Tensor, int]:
        solution = torch.zeros_like(rhs)
        residual = rhs.clone()
        direction = residual.clone()
        squared = residual.dot(residual)
        stop = self.cg_tolerance * rhs.norm()
        used = 0
        for used in range(1, self.cg_iterations + 1):
            product = apply(direction)
            curvature = direction.dot(product)
            if curvature <= 0:
                break
            alpha = squared / curvature
            solution = solution + alpha * direction
            residual = residual - alpha * product
            new_squared = residual.dot(residual)
            if new_squared.sqrt() <= stop:
                break
            direction = residual + (new_squared / squared) * direction
            squared = new_squared
        return solution, used

    def cg_coefficients(self, jvp, vjp, gradient: Tensor,
                        damping: float) -> tuple[Tensor, int]:
        if self.last_basis is not None:
            basis = self.last_basis
            return self.conjugate_gradient(
                lambda c: basis.T @ vjp(jvp(basis @ c)) + damping * c,
                -(basis.T @ gradient))
        return self.conjugate_gradient(lambda v: vjp(jvp(v)) + damping * v, -gradient)


    def step(self, residual_closure, extra=None) -> Tensor:
        scalar_closure = lambda: 0.5 * residual_closure().square().sum()
        x0 = self.get_flat()
        residuals, jvp, vjp = self.linearize(residual_closure)
        loss = 0.5 * residuals.square().sum()
        gradient = vjp(residuals)
        extra_gradients = None
        if extra:
            extra_gradients = [self.gradient(extra_closure())
                               for extra_closure in extra]
        gradient = self.denoise(gradient, extra_gradients)
        projected = self.project(gradient, scalar_closure, extra_gradients)
        self.observe(x0, projected)

        judge = self.search_closure if self.search_closure is not None else scalar_closure
        f0 = judge().item() if self.search_closure is not None else loss.item()
        scale = (1.0 if self.damping_power is None
                 else max(residuals.norm().item() ** self.damping_power, 1e-300))
        gradient_norm = gradient.dot(gradient).item()
        curvature = (jvp(gradient).square().sum().item() / gradient_norm
                     if gradient_norm > 0 else 1.0)
        if self.mu is None:
            first = self.damping if self.damping is not None else 1e-3 * curvature
            self.mu = first / scale
        floor = self.damping_floor * curvature
        basis = self.last_basis
        rhs = -(basis.T @ gradient) if basis is not None else -gradient
        t, direction, rho, tries, cg_total = 0.0, torch.zeros_like(x0), float("nan"), 0, 0
        for tries in range(1, self.max_backtracks + 1):
            if tries > 1:
                _, jvp, vjp = self.linearize(residual_closure)
            self.damping = max(self.mu * scale, floor)
            self.mu = self.damping / scale
            coefficients, used = self.cg_coefficients(jvp, vjp, gradient, self.damping)
            cg_total += used
            direction = coefficients if basis is None else basis @ coefficients
            trial = self.lr * direction
            reduced_step = self.lr * coefficients
            projected_action = jvp(reduced_step if basis is None else basis @ reduced_step)
            predicted = (rhs.dot(reduced_step)
                         - 0.5 * projected_action.square().sum()).item()
            if predicted <= 0:
                break
            self.set_flat(x0 + trial)
            rho = (f0 - judge().item()) / predicted
            if rho > self.accept_ratio:
                self.mu *= max(1 / 3, 1 - (2 * rho - 1) ** 3)
                self.nu = 2.0
                t = self.lr
                break
            self.set_flat(x0)
            self.mu *= self.nu
            self.nu *= 2
        else:
            t = self.fallback_step()
        self.last_gain_ratio, self.last_damping_tries = rho, tries
        self.last_cg_iterations = cg_total
        self.last_step_size = t
        self.set_flat(x0 + t * direction)
        return loss


class LeakyGaussNewton(GaussNewton):
    def solve(self, jacobian, gradient, projected):
        normal_matrix = jacobian.T @ jacobian
        normal_matrix.diagonal().add_(self.damping)
        return torch.linalg.solve(normal_matrix, -projected)


class Newton(Optimizer):
    def __init__(self, parameters, lr=1.0, damping=1e-6, absolute=False,
                 line_search="backtracking", **kwargs):
        super().__init__(parameters, lr=lr, line_search=line_search, **kwargs)
        self.damping = damping
        self.absolute = absolute
        self._step_eigens = None

    def refresh_eigenvectors(self, loss_closure) -> None:
        if (self.projection == "exact" and self.hessian_closure is None
                and self._step_eigens is not None):
            self.eigenvalues, self.eigenvectors = self._step_eigens
            self.pool_from_svd = False
            return
        super().refresh_eigenvectors(loss_closure)

    def solve(self, eigenvalues: Tensor, eigenvectors: Tensor,
              gradient: Tensor) -> Tensor:
        scale = eigenvalues.abs() if self.absolute else eigenvalues
        coefficients = eigenvectors.T @ gradient
        return eigenvectors @ (-coefficients / (scale + self.damping))

    def step(self, closure, extra=None) -> Tensor:
        x0 = self.get_flat()
        hessian, eigenvalues, eigenvectors = spectral.exact_hessian(
            closure, self.parameters)
        self._step_eigens = (eigenvalues, eigenvectors)
        loss = closure()
        extra_gradients = None
        if extra:
            extra_gradients = [self.gradient(extra_closure())
                               for extra_closure in extra]
        gradient = self.denoise(self.gradient(loss), extra_gradients)
        projected = self.project(gradient, closure, extra_gradients)
        self.observe(x0, projected)
        if self.last_basis is not None:
            basis = self.last_basis
            reduced = basis.T @ hessian @ basis
            reduced = 0.5 * (reduced + reduced.T)
            values, rotation = torch.linalg.eigh(reduced)
            direction = basis @ self.solve(values, rotation, basis.T @ gradient)
        else:
            direction = self.solve(eigenvalues, eigenvectors, gradient)
        t = self.search(closure, x0, loss.item(), gradient, projected,
                        direction)
        self.set_flat(x0 + t * direction)
        self.last_step_size = t
        return loss

OPTIMIZERS = {"sgd": SGD,"sgdHeavy": SGDHeavy, "adam": Adam, "bfgs": BFGS, "lbfgs": LBFGS,
              "gauss_newton": GaussNewton,
              "gauss_newton_lm": GaussNewtonLM,
              "gauss_newton_cg": GaussNewtonCG,
              "leaky_gauss_newton": LeakyGaussNewton,
              "newton": Newton}
