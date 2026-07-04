# Linear Algebra

## Core Objects

| Object | Notation | Shape | Example |
|---|---|---|---|
| Scalar | `x` | `()` | `3.14` |
| Vector | `x` | `(D,)` | `[1.0, -2.3, 0.5]` |
| Matrix | `X` | `(N, D)` | batch of embeddings |
| Tensor | `X` | `(B, N, D)` | batch of sequences |

- **N** = number of samples
- **D** = number of features / embedding dimension
- **C** = number of classes

---

## Key Operations

### Matrix Multiplication

```
(A, B) @ (B, C) = (A, C)
```

Each element is a dot product of a row and a column. Used in every linear layer (`W @ x`), attention (`Q @ K.T`), and embedding lookup.

### Dot Product

```
a · b = Σ a_i * b_i
```

Measures similarity. Used in attention scores and cosine similarity.

### Matrix Transpose

```
X: (N, D)  →  X.T: (D, N)
```

Swaps rows and columns. Used in gradient computations (`X.T @ gradient`) and attention (`Q @ K.T`).

### Broadcasting

NumPy/PyTorch automatically expands smaller arrays to match larger ones:

```
(N, D) + (D,)    →  (D,) broadcast to (N, D)
(N, D) * (N, 1)  →  (N, 1) broadcast to (N, D)
```

**Rule:** Dimensions must either match or be 1. Broadcasting goes right-to-left.

---

## Shape Discipline

Always ask before writing code:

1. What is the input shape?
2. What is the output shape?
3. What intermediate shapes are needed?

This catches 90% of bugs in ML code.

---

## Complexity

| Operation | Time |
|---|---|
| Dot product | O(D) |
| Matrix-vector | O(ND) |
| Matrix-matrix | O(N·D·C) |
| Attention (Q @ K.T) | O(N²D) |

ML operations are often O(ND) because each sample has D features.

---

## Vector Norms

A norm measures the "size" of a vector.

| Norm | Formula | Geometric shape (2D) | Used for |
|---|---|---|---|
| L1 | `Σ\|x_i\|` | Diamond | Lasso regularization → sparse solutions |
| L2 | `√(Σ x_i²)` | Circle | Ridge regularization, weight decay, gradient clipping |
| L∞ | `max\|x_i\|` | Square | Adversarial perturbation bounds |
| Frobenius (matrix) | `√(Σ_ij X_ij²)` | — | Matrix regularization, measuring weight matrix magnitude |

**Why L1 produces sparsity and L2 doesn't:** L1's gradient has constant magnitude (`±1`) regardless of the weight's value, so it can push small weights all the way to exactly zero. L2's gradient (`2x`) shrinks proportionally as the weight shrinks, so it decays weights toward zero but essentially never reaches it exactly.

---

## Matrix Rank

The rank of a matrix is the number of linearly independent rows (equivalently, columns).

```
rank(A) ≤ min(rows, cols)
```

- **Full rank:** rank equals the smaller dimension — no redundant information
- **Rank-deficient:** some rows/columns are linear combinations of others — redundant information

**Where it matters in ML:**
- **LoRA (Low-Rank Adaptation):** approximates a weight update `ΔW` with a low-rank product `BA` where `rank(BA) ≪ min(rows, cols)`, drastically reducing trainable parameters
- **PCA:** finding a low-rank approximation of the data covariance matrix
- A matrix with rank `r` can be exactly reconstructed from `r` singular vector pairs (see SVD below)

---

## Eigenvalues & Eigenvectors

### Definition

```
A v = λ v
```

`v` is an eigenvector of `A` — a direction that `A` doesn't rotate, only scales by the eigenvalue `λ`.

### Why It Matters in ML

- **PCA:** the principal components are the eigenvectors of the data's covariance matrix; the corresponding eigenvalues equal the variance explained along each direction
- **Spectral clustering:** clusters data using eigenvectors of the graph Laplacian
- **Power iteration:** repeatedly computing `Av` and renormalizing converges to the dominant eigenvector — the basis of PageRank
- **Hessian eigenvalues:** determine the local curvature of a loss surface (see `calculus.md` §6)

### Diagonalization

If an `n × n` matrix `A` has `n` linearly independent eigenvectors, it factors as:

```
A = V Λ V⁻¹
```

`Λ` is diagonal (the eigenvalues), and `V`'s columns are the corresponding eigenvectors. This makes repeated multiplication cheap: `A^k = V Λ^k V⁻¹`, since raising a diagonal matrix to a power just raises each entry.

---

## Positive (Semi-)Definite Matrices

A symmetric matrix `A` is **positive semi-definite (PSD)** if:

```
xᵀ A x ≥ 0   for all vectors x
```

Equivalently: all eigenvalues of `A` are `≥ 0`. If strictly `> 0`, it's **positive definite (PD)**.

**Where this shows up:**
- **Covariance matrices** are always PSD by construction — this is why variance can never be negative
- **Hessians at a local minimum** are PSD (see `calculus.md` §6) — this is the formal definition of convexity at a point
- **Kernel matrices (Gram matrices)** in SVMs must be PSD for the kernel to correspond to a valid inner product in some feature space (Mercer's condition)

---

## Singular Value Decomposition (SVD)

Every matrix — even non-square, even rank-deficient — factors as:

```
A = U Σ Vᵀ
```

| Component | Shape | Meaning |
|---|---|---|
| `U` | `(N, N)` | Orthonormal basis for the row space (left singular vectors) |
| `Σ` | `(N, D)` | Diagonal, non-negative singular values, sorted descending |
| `Vᵀ` | `(D, D)` | Orthonormal basis for the column space (right singular vectors) |

### Relationship to Eigendecomposition

SVD is eigendecomposition applied to `AᵀA` and `AAᵀ` (both always PSD, so this always works even when `A` isn't square or symmetric):

```
AᵀA = V Σ² Vᵀ     (eigenvectors of AᵀA are the right singular vectors)
AAᵀ = U Σ² Uᵀ     (eigenvectors of AAᵀ are the left singular vectors)
```

### Low-Rank Approximation

Keeping only the top `k` singular values/vectors gives the best possible rank-`k` approximation of `A` (Eckart–Young theorem):

```
A ≈ U_k Σ_k V_kᵀ
```

**ML applications:**
- **PCA** is literally SVD applied to the (mean-centered) data matrix
- **LoRA** exploits the same low-rank intuition — most fine-tuning updates live in a low-dimensional subspace
- **Recommender systems:** matrix factorization (user-item matrix ≈ low-rank product)
- **Compression:** truncated SVD compresses weight matrices with minimal accuracy loss

---

## Orthogonality & Orthonormal Matrices

Vectors `u` and `v` are **orthogonal** if `u · v = 0`. A matrix `Q` is **orthonormal** if its columns are unit-length and mutually orthogonal, which gives the very useful property:

```
Qᵀ Q = I     →     Q⁻¹ = Qᵀ
```

**Why this matters:** inverting an orthonormal matrix is free (just transpose it) — no expensive matrix inversion needed. `U` and `V` in SVD are both orthonormal, which is exactly what makes SVD numerically stable and cheap to work with.

---

## L5 Interview Q&A

**Q: How is PCA related to eigenvectors and SVD?**
A: PCA finds directions of maximum variance in the data. Those directions are the eigenvectors of the data's covariance matrix, and the eigenvalues equal the variance explained along each direction. Computing PCA via SVD directly on the (mean-centered) data matrix is more numerically stable than explicitly forming the covariance matrix and eigendecomposing it.

**Q: Why does LoRA work — why can a low-rank update approximate a full fine-tuning update?**
A: Empirically, the *change* in weights during fine-tuning has a low "intrinsic rank" — most of the useful update lives in a small subspace. Representing `ΔW` as `BA` (a rank-`r` product) captures most of that signal with far fewer trainable parameters, since a full-rank `ΔW` is enormously over-parameterized for the actual update needed.

**Q: Why must a valid kernel matrix be positive semi-definite?**
A: A kernel function is only a valid inner product in some (possibly infinite-dimensional) feature space if its Gram matrix is PSD (Mercer's condition). If it weren't PSD, there would be no consistent feature space embedding that reproduces those similarity values, breaking the mathematical guarantees SVM optimization relies on.

**Q: What's the difference between L1 and L2 regularization geometrically, and why does that explain sparsity?**
A: L1's constraint region is a diamond (corners on the axes); L2's is a circle. Because the loss contours are more likely to first touch the L1 diamond exactly at a corner (where some coordinates are zero), L1 solutions tend to be sparse. L2's circular boundary has no such corners, so its solutions shrink smoothly toward zero without reaching it exactly.

**Q: Given a data matrix `X` of shape `(N, D)`, walk through computing PCA via SVD.**
A: (1) Mean-center `X` column-wise. (2) Compute `X = U Σ Vᵀ`. (3) The columns of `V` are the principal components (directions), and `Σ² / (N-1)` gives the variance explained by each. (4) Project onto the top `k` components: `X_reduced = X @ V[:, :k]`.

**Q: Why is `Qᵀ = Q⁻¹` for an orthonormal matrix useful in practice?**
A: Matrix inversion is generally `O(n³)` and numerically unstable for ill-conditioned matrices. For an orthonormal matrix, the inverse is just the transpose — `O(n²)` and perfectly stable — which is why algorithms like SVD and QR decomposition are preferred building blocks over naive matrix inversion.
