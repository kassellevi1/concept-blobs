"""Decompose synthetic two-object embeddings. Replace the arrays with your own."""
import numpy as np

from concept_blobs import and_residuals, decompose, fit_blob

rng = np.random.default_rng(0)
d, rank, n = 128, 10, 1000


def make_sampler():
    """A synthetic concept: a random mean plus variation in a random subspace."""
    mu = rng.normal(size=d)
    basis = np.linalg.qr(rng.normal(size=(d, rank)))[0] * np.linspace(3, 1, rank)
    return lambda n: mu + rng.normal(size=(n, rank)) @ basis.T


sample_a, sample_b, sample_and = make_sampler(), make_sampler(), make_sampler()


def compose(n):
    """Composites with their (normally unknown) single-object embeddings."""
    a, b = sample_a(n), sample_b(n)
    return 0.5 * a + 0.5 * b + 0.3 * sample_and(n), a, b


# 1. One blob per concept, from single-object embeddings.
blob_a = fit_blob(sample_a(n), k=rank)
blob_b = fit_blob(sample_b(n), k=rank)

# 2. The "and" blob, from composites whose single-object embeddings are known.
E, Ea, Eb = compose(n)
blob_and = fit_blob(and_residuals(E, [Ea, Eb]), k=rank)

# 3. Decompose new composites: only e and the identity of its concepts are used.
cos = lambda u, v: u @ v / np.linalg.norm(u) / np.linalg.norm(v)
E, Ea, Eb = compose(5)
for e, a, b in zip(E, Ea, Eb):
    out = decompose(e, [blob_a, blob_b, blob_and])
    print(f"w = {out.w.round(2)}   cos(e, reconstruction) = {cos(e, out.reconstruction):.3f}   "
          f"cos(x_a, true a) = {cos(out.x[0], a):.3f}   cos(x_b, true b) = {cos(out.x[1], b):.3f}")
