"""Reference IRLS solver for J(x) = sum_i rho_delta(x_i - y_i) + (lam / 2) x^T L x."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class IRLSResult:
    x: np.ndarray
    n_iter: int
    converged: bool
    stop_reason: str
    clipped: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    objective: list[float] = field(default_factory=list)
    grad_norm: list[float] = field(default_factory=list)
    step_norm: list[float] = field(default_factory=list)


def laplacian_from_edges(n: int, edges) -> np.ndarray:
    W = np.zeros((n, n))
    for u, v, w in edges:
        u, v, w = int(u), int(v), float(w)
        if u == v:
            raise ValueError(f"self-loop at node {u}")
        if w < 0:
            raise ValueError(f"negative weight on edge ({u}, {v})")
        W[u, v] = W[v, u] = w
    return np.diag(W.sum(axis=1)) - W


def laplacian_from_graph(G) -> np.ndarray:
    n = G.number_of_nodes()
    if sorted(G.nodes) != list(range(n)):
        raise ValueError("graph nodes must be labelled 0..n-1")
    edges = ((u, v, d["weight"]) for u, v, d in G.edges(data=True))
    return laplacian_from_edges(n, edges)


def huber(r: np.ndarray, delta: float) -> np.ndarray:
    a = np.abs(r)
    return np.where(a <= delta, 0.5 * r**2, delta * (a - 0.5 * delta))


def huber_psi(r: np.ndarray, delta: float) -> np.ndarray:
    return np.clip(r, -delta, delta)


def irls_weights(r: np.ndarray, delta: float) -> np.ndarray:
    return delta / np.maximum(np.abs(r), delta)


def objective(x: np.ndarray, y: np.ndarray, L: np.ndarray, lam: float, delta: float) -> float:
    return float(huber(x - y, delta).sum() + 0.5 * lam * x @ L @ x)


def gradient(x: np.ndarray, y: np.ndarray, L: np.ndarray, lam: float, delta: float) -> np.ndarray:
    return huber_psi(x - y, delta) + lam * (L @ x)


def solve_huber_laplacian(
    L: np.ndarray,
    y: np.ndarray,
    lam: float,
    delta: float,
    x0: np.ndarray | None = None,
    tol: float = 1e-10,
    max_iter: int = 1000,
) -> IRLSResult:
    y = np.asarray(y, dtype=float).reshape(-1)
    L = np.asarray(L, dtype=float)
    n = y.size
    if L.shape != (n, n):
        raise ValueError(f"L must be {n}x{n}, got {L.shape}")
    if not np.allclose(L, L.T):
        raise ValueError("L must be symmetric")
    if lam <= 0 or delta <= 0:
        raise ValueError("lam and delta must be positive")
    if not np.all(np.isfinite(y)):
        raise ValueError("y must be finite")

    x = y.copy() if x0 is None else np.asarray(x0, dtype=float).reshape(-1).copy()
    scale = 1.0 + np.max(np.abs(y))
    res = IRLSResult(x=x, n_iter=0, converged=False, stop_reason="max_iter")
    res.objective.append(objective(x, y, L, lam, delta))
    res.grad_norm.append(float(np.max(np.abs(gradient(x, y, L, lam, delta)))))

    for k in range(1, max_iter + 1):
        omega = irls_weights(x - y, delta)
        A = np.diag(omega) + lam * L
        x_new = np.linalg.solve(A, omega * y)

        step = float(np.max(np.abs(x_new - x)))
        x = x_new
        res.n_iter = k
        res.step_norm.append(step)
        res.objective.append(objective(x, y, L, lam, delta))
        res.grad_norm.append(float(np.max(np.abs(gradient(x, y, L, lam, delta)))))

        if step <= tol * scale:
            res.converged = True
            res.stop_reason = "step_tol"
            break

    res.x = x
    res.clipped = np.abs(x - y) > delta
    return res
