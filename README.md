<div align="center">

<img src="assets/iclr-logo.svg" alt="ICLR logo" width="90">

# Concept-Blobs

**The Geometry of Concepts and Attribute Binding in Foundation Models**

Levi Kassel, Meir Yossef Levi, Guy Gilboa

Technion – Israel Institute of Technology

ICLR 2027

<img src="assets/teaser.png" alt="Concept prototypes and samples from their blobs" width="720">

</div>

A concept is not a single vector but a *blob* in embedding space: a mean, a rank-k PCA subspace and
a Mahalanobis radius. Points inside the blob are instances of the concept with different colors,
materials, sizes and positions.

## Scenes are sums of blobs

<p align="center"><img src="assets/minkowski.png" alt="Scaled Minkowski sum of concept blobs" width="560"></p>

A scene embedding is a weighted sum of one point from each object's blob, plus a point from a
relational "and" blob. Finding these points is a convex problem (SOCP), and it gives back one
embedding per object, with that object's own attributes:

<p align="center"><img src="assets/decomposition.png" alt="Scenes and their recovered objects, decoded with unCLIP" width="640"></p>

## Install

```bash
git clone https://github.com/kassellevi1/concept-blobs.git
cd concept-blobs
pip install -r requirements.txt
python example.py   # synthetic data, runs in seconds
```

## Use

Embeddings are numpy arrays from any frozen encoder, used raw (not normalised or centred).

```python
from concept_blobs import fit_blob, and_residuals, decompose

# 1. A blob per concept, from embeddings (n, d) of that object alone
cube   = fit_blob(Z_cube, k=100)
sphere = fit_blob(Z_sphere, k=100)

# 2. The "and" blob, from scenes E whose single-object embeddings E1, E2 are known
and_blob = fit_blob(and_residuals(E, [E1, E2]), k=100)

# 3. Decompose a new scene e (d,) that contains a cube and a sphere
out = decompose(e, [cube, sphere, and_blob])
out.x[0], out.x[1]   # recovered cube and sphere embeddings
out.w                # weights of cube, sphere, "and"
```

The concepts in the scene are given, not inferred. `k` can be at most min(n - 1, d). For three
objects, pass three parts to `and_residuals`, four blobs to `decompose`, and `w_sum_max=5`.

The whole method is in [`concept_blobs.py`](concept_blobs.py).

## Citation

```bibtex
@inproceedings{kassel2027conceptblobs,
  title     = {Concept-Blobs: The Geometry of Concepts and Attribute Binding in Foundation Models},
  author    = {Kassel, Levi and Levi, Meir Yossef and Gilboa, Guy},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

The code is released under the [MIT License](LICENSE).
