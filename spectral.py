"""Hessian spectral tools: dense and matrix-free (Lanczos, ARPACK) eigenpairs of the
loss Hessian, eigenpairs of J^T J from the SVD of J, gradient-energy scores, and the
selection of the dominant aligned subspace (the fewest eigenvectors that hold a given
share of the gradient energy)."""
from __future__ import annotations

import torch

Tensor = torch.Tensor


def flat_grad(loss: Tensor, parameters, create_graph: bool = False,
              retain_graph: bool | None = None) -> Tensor:
    parameters = list(parameters)
    if retain_graph is None:
        retain_graph = create_graph
    gradients = torch.autograd.grad(loss, parameters, create_graph=create_graph,
                                    retain_graph=retain_graph, allow_unused=True)
    return torch.cat([
        (gradient if gradient is not None else torch.zeros_like(parameter)).reshape(-1)
        for gradient, parameter in zip(gradients, parameters)
    ])


def exact_hessian(loss_closure, parameters,
                  chunk_size: int = 1_000_000) -> tuple[Tensor, Tensor, Tensor]:
    parameters = list(parameters)
    gradient = flat_grad(loss_closure(), parameters, create_graph=True)
    size = gradient.numel()
    try:
        identity = torch.eye(size, dtype=gradient.dtype, device=gradient.device)
        blocks = []
        for start in range(0, size, chunk_size):
            cotangents = identity[start : start + chunk_size]
            batched = torch.autograd.grad(gradient, parameters,
                                          grad_outputs=cotangents,
                                          is_grads_batched=True,
                                          retain_graph=True)
            blocks.append(torch.cat(
                [part.reshape(len(cotangents), -1) for part in batched], dim=1))
        hessian = torch.cat(blocks).detach()
    except Exception:
        rows = [flat_grad(component, parameters, retain_graph=True)
                for component in gradient]
        hessian = torch.stack(rows).detach()
    hessian = 0.5 * (hessian + hessian.T)
    eigenvalues, eigenvectors = torch.linalg.eigh(hessian)
    return hessian, eigenvalues, eigenvectors


def jacobian_pool(jacobian: Tensor) -> tuple[Tensor, Tensor]:
    n, size = jacobian.shape
    _, singular, vh = torch.linalg.svd(jacobian, full_matrices=True)
    eigenvalues = torch.zeros(size, dtype=jacobian.dtype, device=jacobian.device)
    eigenvalues[: min(n, size)] = singular.square()
    order = torch.argsort(eigenvalues)
    return eigenvalues[order], vh.T[:, order]


def estimated_eigenvectors(loss_closure, parameters, rank: int = 20,
                           iterations: int = 10,
                           initial: Tensor | None = None,
                           generator: torch.Generator | None = None) -> tuple[Tensor, Tensor]:
    parameters = list(parameters)
    size = sum(parameter.numel() for parameter in parameters)
    rank = min(rank, size)
    steps = min(rank + iterations, size)
    gradient = flat_grad(loss_closure(), parameters, create_graph=True)

    def apply_hessian(vector: Tensor) -> Tensor:
        return flat_grad(gradient.dot(vector), parameters,
                         retain_graph=True).detach()

    def random_vector() -> Tensor:
        return torch.randn(size, generator=generator,
                           dtype=gradient.dtype).to(gradient.device)

    if initial is not None and initial.ndim == 2 and initial.shape[0] == size:
        mixture = torch.randn(initial.shape[1], generator=generator,
                              dtype=gradient.dtype).to(gradient.device)
        vector = initial.to(device=gradient.device, dtype=gradient.dtype) @ mixture
    else:
        vector = random_vector()

    basis = torch.zeros(size, steps, dtype=gradient.dtype, device=gradient.device)
    alphas = torch.zeros(steps, dtype=gradient.dtype, device=gradient.device)
    betas = torch.zeros(max(steps - 1, 0), dtype=gradient.dtype,
                        device=gradient.device)
    breakdown = torch.finfo(gradient.dtype).eps ** 0.75
    scale = 1e-30
    basis[:, 0] = vector / vector.norm().clamp_min(1e-30)
    for step in range(steps):
        product = apply_hessian(basis[:, step])
        alphas[step] = basis[:, step].dot(product)
        scale = max(scale, alphas[step].abs().item())
        if step + 1 == steps:
            break
        residual = product - alphas[step] * basis[:, step]
        if step > 0:
            residual = residual - betas[step - 1] * basis[:, step - 1]
        span = basis[:, : step + 1]
        for _ in range(2):
            residual = residual - span @ (span.T @ residual)
        norm = residual.norm()
        scale = max(scale, norm.item())
        if norm <= breakdown * scale:
            fresh = random_vector()
            for _ in range(2):
                fresh = fresh - span @ (span.T @ fresh)
            basis[:, step + 1] = fresh / fresh.norm().clamp_min(1e-30)
        else:
            betas[step] = norm
            basis[:, step + 1] = residual / norm
    tridiagonal = (torch.diag(alphas) + torch.diag(betas, 1)
                   + torch.diag(betas, -1))
    theta, ritz = torch.linalg.eigh(tridiagonal)
    top = torch.argsort(theta.abs(), descending=True)[:rank]
    keep = top[torch.argsort(theta[top])]
    return theta[keep], basis @ ritz[:, keep]


def arpack_eigenvectors(loss_closure, parameters, rank: int = 10,
                        tol: float = 0.0):
    import numpy
    from scipy.sparse.linalg import LinearOperator, eigsh
    gradient = flat_grad(loss_closure(), parameters, create_graph=True)
    size = gradient.numel()
    device, dtype = gradient.device, gradient.dtype

    def matvec(vector):
        tensor = torch.from_numpy(
            numpy.ascontiguousarray(vector)).to(device, dtype)
        product = flat_grad(gradient.dot(tensor), parameters,
                            retain_graph=True)
        return product.detach().cpu().numpy()

    operator = LinearOperator(
        (size, size), matvec=matvec,
        dtype=numpy.float64 if dtype == torch.float64 else numpy.float32)
    values, vectors = eigsh(operator, k=min(rank, size - 1), tol=tol)
    return (torch.from_numpy(values.copy()).to(device, dtype),
            torch.from_numpy(vectors.copy()).to(device, dtype))


def gradient_energy(gradient: Tensor, eigenvectors: Tensor) -> Tensor:
    coefficients = eigenvectors.T @ gradient
    return coefficients.square() / gradient.square().sum().clamp_min(1e-30)


def curvature_energy(gradient: Tensor, eigenvectors: Tensor,
                     eigenvalues: Tensor) -> Tensor:
    coefficients = eigenvectors.T @ gradient
    weighted = eigenvalues.abs() * coefficients.square()
    return weighted / weighted.sum().clamp_min(1e-30)


def smallest_curvature_subspace(gradient: Tensor, eigenvectors: Tensor,
                                eigenvalues: Tensor, coverage: float = 0.95,
                                past_ind=None,
                                top: int | None = None) -> tuple[Tensor, Tensor, Tensor]:
    energy = curvature_energy(gradient, eigenvectors, eigenvalues)
    order = torch.argsort(energy, descending=True)
    if top is not None:
        dimension = min(int(top), len(order))
    else:
        dimension = int((torch.cumsum(energy[order], 0) < coverage).sum()) + 1
    indices = order[:dimension]
    if past_ind is not None:
        past_ind = torch.as_tensor(past_ind, device=indices.device,
                                   dtype=indices.dtype).flatten()
        indices = torch.unique(torch.cat([indices, past_ind]), sorted=True)
    return eigenvectors[:, indices], energy, indices


def curvature_ratio(gradient: Tensor, eigenvalues: Tensor, coefficients: Tensor,
                    indices: Tensor) -> float:
    weighted = eigenvalues * coefficients.square()
    denominator = weighted.sum()
    if denominator.abs() < 1e-30:
        return float("nan")
    return (weighted[indices].sum() / denominator).item()


def smallest_energy_subspace(gradient: Tensor, eigenvectors: Tensor,
                             coverage: float = 0.95, past_ind = None,
                             top: int | None = None,
                             eigenvalues: Tensor | None = None,
                             factor: float = 100.0,
                             relative_floor: float = 0.0,
                             nonnegative: bool = False) -> tuple[Tensor, Tensor, Tensor]:
    energy = gradient_energy(gradient, eigenvectors)
    order = torch.argsort(energy, descending=True)
    if eigenvalues is not None:
        values, rank = torch.sort(eigenvalues)
        scale = values.abs().max()
        cut = factor * 4 * torch.finfo(values.dtype).eps * scale
        steps = values.diff()
        far = values.new_full((1,), float("inf"))
        gap = torch.minimum(torch.cat([far, steps]), torch.cat([steps, far]))
        ok = (gap > cut) & (values.abs() > torch.maximum(cut, relative_floor * scale))
        if nonnegative:
            ok = ok & (values > 0)
        trusted = torch.empty_like(values, dtype=torch.bool)
        trusted[rank] = ok
        order = order[trusted[order]]
    if top is not None:
        dimension = min(int(top), len(order))
    else:
        dimension = int((torch.cumsum(energy[order], 0) < coverage).sum()) + 1
    indices = order[:dimension]
    if past_ind is not None:
        past_ind = torch.as_tensor(
            past_ind, device=indices.device, dtype=indices.dtype
        ).flatten()
        indices = torch.unique(torch.cat([indices, past_ind]), sorted=True)
        if eigenvalues is not None:
            indices = indices[trusted[indices]]
    return eigenvectors[:, indices], energy, indices
