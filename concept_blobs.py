"""Concept-Blobs: decompose a multi-object embedding into one embedding per object.

    fit_blob       concept blob (mu, U, Lambda, tau) from single-object embeddings
    and_residuals  samples of the relational "and" blob from composites with known parts
    decompose      split a composite embedding into one point per blob (SOCP)

Embeddings are numpy arrays, used raw: not normalised and not globally centred.
"""
from typing import NamedTuple, Sequence

import cvxpy as cp
import numpy as np

LAM_FLOOR = 1e-6  # eigenvalues are floored at LAM_FLOOR * largest eigenvalue


class Blob(NamedTuple):
    """{ mu + U a : ||a / sqrt(lam)|| <= tau }"""
    mu: np.ndarray   # (d,)
    U: np.ndarray    # (d, k), orthonormal columns
    lam: np.ndarray  # (k,), variance along each column of U
    tau: float       # Mahalanobis radius


class Decomposition(NamedTuple):
    x: np.ndarray               # (m, d), recovered point inside each blob
    w: np.ndarray               # (m,), weight of each blob
    reconstruction: np.ndarray  # (d,), sum_c w_c x_c


def fit_blob(Z: np.ndarray, k: int, percentile: float = 95.0) -> Blob:
    """Fit a rank-k blob to samples Z (n, d), k <= min(n - 1, d). k=0 keeps only the mean."""
    Z = np.asarray(Z, dtype=np.float64)
    n, d = Z.shape
    if not 0 <= k <= min(n - 1, d):
        raise ValueError(f"k={k} must be between 0 and min(n - 1, d) = {min(n - 1, d)}")
    mu = Z.mean(axis=0)
    if k == 0:
        return Blob(mu, np.zeros((d, 0)), np.zeros(0), 0.0)

    _, s, Vt = np.linalg.svd(Z - mu, full_matrices=False)
    U = Vt[:k].T
    lam = s[:k] ** 2 / (n - 1)
    lam = np.maximum(lam, LAM_FLOOR * lam[0])
    rho = np.linalg.norm((Z - mu) @ U / np.sqrt(lam), axis=1)
    return Blob(mu, U, lam, float(np.percentile(rho, percentile)))


def and_residuals(E: np.ndarray, parts: Sequence[np.ndarray]) -> np.ndarray:
    """Residuals r = e - sum_i w_i* e_i of the best weighted sum, for each composite.

    E is (n, d); parts holds one (n, d) array per object, row-aligned with E.
    The "and" blob is fit_blob(and_residuals(E, parts), k=j).
    """
    E = np.asarray(E, dtype=np.float64)
    A = np.stack([np.asarray(p, dtype=np.float64) for p in parts], axis=2)  # (n, d, m)
    return np.stack([e - a @ np.linalg.lstsq(a, e, rcond=None)[0] for e, a in zip(E, A)])


def decompose(e: np.ndarray, blobs: Sequence[Blob], w_min: float = 0.05,
              w_sum_max: float = 4.0) -> Decomposition:
    """Decompose e (d,) over the blobs present in the scene, e.g. [a, b, and].

    With beta_c = w_c * alpha_c the model is a convex second-order cone program:

        min_{w, beta}  || e - sum_c (w_c mu_c + U_c beta_c) ||^2
        s.t.           || beta_c / sqrt(lam_c) || <= tau_c w_c
                       w_c >= w_min,  sum_c w_c <= w_sum_max

    and each component is x_c = mu_c + U_c beta_c / w_c.

    The concepts in the scene are given, not inferred. For three objects, pass three
    parts to and_residuals, four blobs here ([a, b, c, and]) and w_sum_max=5.
    """
    e = np.asarray(e, dtype=np.float64)
    w = cp.Variable(len(blobs))
    betas = [cp.Variable(b.U.shape[1]) if b.U.shape[1] else None for b in blobs]

    constraints = [w >= w_min, cp.sum(w) <= w_sum_max]
    for c, (b, beta) in enumerate(zip(blobs, betas)):
        if beta is not None:
            constraints.append(cp.norm(cp.multiply(b.lam ** -0.5, beta), 2) <= b.tau * w[c])

    # QR leaves the minimiser unchanged and shrinks the least-squares term.
    D = np.hstack([np.column_stack([b.mu for b in blobs])] + [b.U for b in blobs])
    Q, R = np.linalg.qr(D)
    theta = cp.hstack([w] + [beta for beta in betas if beta is not None])
    problem = cp.Problem(cp.Minimize(cp.sum_squares(Q.T @ e - R @ theta)), constraints)
    for solver in (cp.CLARABEL, cp.SCS):
        try:
            problem.solve(solver=solver)
        except cp.error.SolverError:
            continue
        if problem.status in ("optimal", "optimal_inaccurate"):
            break
    else:
        raise RuntimeError(f"All solvers failed, last status: {problem.status}")

    x = np.stack([b.mu if beta is None else b.mu + b.U @ (beta.value / w_c)
                  for b, beta, w_c in zip(blobs, betas, w.value)])
    return Decomposition(x=x, w=w.value, reconstruction=w.value @ x)
