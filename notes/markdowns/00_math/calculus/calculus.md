# Calculus for ML

## Why Calculus?

Every ML model is a function with tunable parameters, and training means finding parameters that minimize a loss. Calculus is the machinery that tells you **which direction to move each parameter** to reduce that loss — everything else (optimizers, backprop, curvature-aware methods) is built on top of derivatives.

```
Model = f(x; θ)  →  Loss = L(f(x; θ), y)  →  Minimize L over θ  →  Need ∇_θ L
```

---

## 1. The Derivative (Single Variable)

### Definition

```
f'(x) = lim(h→0) [f(x+h) - f(x)] / h
```

The derivative is the instantaneous **rate of change** — the slope of the tangent line at a point. Geometrically: zoom into any smooth curve far enough and it looks like a straight line; the derivative is that line's slope.

### Rules You Must Know Cold

| Rule | Formula |
|---|---|
| Power rule | `d/dx[x^n] = n·x^(n-1)` |
| Sum rule | `d/dx[f+g] = f' + g'` |
| Product rule | `d/dx[f·g] = f'·g + f·g'` |
| Quotient rule | `d/dx[f/g] = (f'g - fg') / g²` |
| Chain rule | `d/dx[f(g(x))] = f'(g(x))·g'(x)` |
| Constant | `d/dx[c] = 0` |
| Exponential | `d/dx[eˣ] = eˣ` |
| Log | `d/dx[ln(x)] = 1/x` |

**Common ML derivatives:**

| Function | Derivative | Where used |
|---|---|---|
| `sigmoid(x) = 1/(1+e⁻ˣ)` | `sigmoid(x)·(1-sigmoid(x))` | Logistic regression, gates |
| `tanh(x)` | `1 - tanh(x)²` | RNN activations |
| `ReLU(x) = max(0,x)` | `1 if x>0 else 0` | Deep nets (non-differentiable at 0, use subgradient) |
| `log(x)` | `1/x` | Cross-entropy loss |

---

## 2. Partial Derivatives & The Gradient

Real models have thousands to billions of parameters — a single derivative isn't enough. The **partial derivative** measures sensitivity to one variable while freezing the rest:

```
∂f/∂x_i = rate of change of f w.r.t. x_i, holding all other x_j constant
```

Stack every partial derivative into a vector and you get the **gradient** — the direction of steepest ascent:

```
∇f = [∂f/∂x_1, ∂f/∂x_2, ..., ∂f/∂x_n]
```

**Key geometric fact:** `∇f` points in the direction that increases `f` fastest. This is *exactly* why gradient descent moves in the direction of `-∇f` — the direction of steepest **decrease**.

### Directional Derivative

How fast does `f` change if you move in an arbitrary direction `u` (unit vector), not necessarily along an axis?

```
D_u f = ∇f · u
```

This is maximized when `u` points in the same direction as `∇f` — a one-line proof of why gradient descent is the locally optimal direction to move.

---

## 3. The Chain Rule — Backbone of Backpropagation

Neural networks are deeply nested compositions of functions. The chain rule is what lets you compute the gradient of the whole composition from the gradients of each piece.

### Scalar Intuition

```
x → f → g → h → loss
```

```
∂loss/∂x = ∂loss/∂h · ∂h/∂g · ∂g/∂f · ∂f/∂x
```

Each term is a **local** derivative — something a single layer can compute given only its own input and output. Backprop is nothing more than this product, computed layer by layer from the loss backward to the inputs.

### Worked Example: Linear Regression

```
y_pred = X @ w
loss = (y_pred - y)²
```

Applying the chain rule through the composition `w → y_pred → loss`:

```
∂loss/∂w = ∂loss/∂y_pred · ∂y_pred/∂w
         = 2(y_pred - y) · X
```

This single line is the entire gradient computation for linear regression — no autograd framework needed.

---

## 4. Taylor Series — Local Approximation

A smooth function can be approximated near a point `x₀` using its derivatives:

```
f(x) ≈ f(x₀) + f'(x₀)(x-x₀) + ½f''(x₀)(x-x₀)² + ...
```

**Why this matters for ML:**
- **1st-order (linear) approximation** is exactly what a single gradient descent step assumes — locally, the loss looks like a plane
- **2nd-order (quadratic) approximation** is what Newton's method uses — locally, the loss looks like a bowl, and you can jump straight to the bottom of that bowl
- Explains *why* gradient descent needs many small steps (it only trusts the 1st-order term) while Newton's method needs few steps but expensive curvature information (it trusts the 2nd-order term too)

---

## 5. Jacobian — Gradient for Vector-Valued Functions

If `f: Rⁿ → Rᵐ` outputs a vector instead of a scalar, the gradient generalizes to the **Jacobian**: an `m × n` matrix of all first-order partial derivatives.

```
J[i][j] = ∂f_i / ∂x_j
```

**Shape:** `(output_dim, input_dim)` — this is the layout autograd frameworks (PyTorch, TensorFlow) use internally.

**Where it shows up:**
- Every layer in a neural network has a Jacobian relating its output to its input; backprop chains these Jacobians together
- Softmax's Jacobian is `diag(p) - p·pᵀ` — a diagonal matrix minus an outer product
- Normalizing flows use the Jacobian determinant for change-of-variables in probability densities

**Practical note:** frameworks never materialize the full Jacobian matrix (it can be huge). They compute a **vector-Jacobian product** `vᵀJ` directly — this is what `.backward()` actually does, and it's mathematically identical to the chain rule.

---

## 6. Hessian — Curvature and Convexity

The Hessian extends this one step further: the matrix of **all second-order** partial derivatives of a scalar function.

```
H[i][j] = ∂²f / ∂x_i ∂x_j
```

**Why it matters:** the Hessian's eigenvalues tell you the shape of the loss surface at a point.

| Eigenvalues | Shape | Meaning |
|---|---|---|
| All positive | Convex (bowl) | Local minimum, GD converges reliably |
| All negative | Concave (dome) | Local maximum |
| Mixed signs | Saddle point | Common in high-dimensional non-convex losses — flat in some directions, curved in others |

**Condition number** `κ = λ_max / λ_min` measures how "stretched" the bowl is. High `κ` → elongated, narrow valley → gradient descent zig-zags and converges slowly (this is exactly the motivation for momentum-based optimizers).

**Cost:** an `n × n` Hessian is `O(n²)` to store and `O(n³)` to invert. For a model with a billion parameters this is astronomically infeasible — which is why deep learning relies on first-order methods and only approximates curvature indirectly (see `01_ml/10_optimization_algorithms.md`).

---

## 7. Newton's Method

Combine the Taylor series (§4) and the Hessian (§6): fit a local quadratic approximation to the loss and jump directly to *its* minimum instead of taking a small linear step.

```
θ = θ - H⁻¹ ∇L
```

- Converges in a single step on a truly quadratic function
- Requires `H⁻¹` — `O(n³)`, infeasible at neural-network scale
- Can converge to a saddle point or maximum if the local Hessian isn't positive-definite

This is the textbook baseline that motivates *why* SGD/Adam exist: they trade Newton's fast convergence for tractable per-step cost.

---

## 8. Numerical Differentiation (Finite Differences)

Sometimes you can't or don't want to derive a gradient analytically — approximate the limit definition from §1 directly with a small but finite `h`:

```python
def numerical_grad(f, x, eps=1e-5):
    grad = np.zeros_like(x)
    for i in range(len(x)):
        x_plus = x.copy(); x_plus[i] += eps
        x_minus = x.copy(); x_minus[i] -= eps
        grad[i] = (f(x_plus) - f(x_minus)) / (2 * eps)  # central difference
    return grad
```

**Central difference** (`f(x+h) - f(x-h)` over `2h`) has error `O(h²)`. **Forward difference** (`f(x+h) - f(x)` over `h`) has error `O(h)`. Always prefer central when you can afford the extra function evaluation.

**Use case:** the standard way to verify a hand-derived or hand-coded backward pass is correct — compute both and confirm they agree to a few decimal places.

---

## 9. Lagrange Multipliers & Constrained Optimization

Everything above assumes unconstrained optimization. Many ML problems have explicit constraints (e.g. SVM margins, probability simplex constraints, trust regions).

To minimize `f(θ)` subject to `g(θ) ≤ 0`, form the Lagrangian:

```
L(θ, λ) = f(θ) + λ · g(θ)
```

**KKT conditions** hold at the optimum:
1. `∇_θ L = 0` — stationarity
2. `g(θ) ≤ 0` — primal feasibility
3. `λ ≥ 0` — dual feasibility
4. `λ · g(θ) = 0` — complementary slackness (either the constraint is tight, or its multiplier is zero)

**ML application:** the SVM's max-margin objective is solved via its Lagrangian dual — and the dual formulation only requires dot products between data points, which is exactly what makes the kernel trick possible.

---

## Where This Leads Next

- **Training dynamics** (gradient descent, momentum, Adam, AdamW, gradient clipping, vanishing/exploding gradients) → `01_ml/10_optimization_algorithms.md`
- **Curvature and geometry in high dimensions** → `linear_algebra.md` (eigenvalues, SVD)
- **Softmax + cross-entropy gradient derivation** → `probability_information_statistics.md`

---

## L5 Interview Q&A

**Q: Derive `∂loss/∂w` for linear regression from scratch.**
A: `loss = (Xw - y)²`. Let `y_pred = Xw`. By the chain rule, `∂loss/∂w = ∂loss/∂y_pred · ∂y_pred/∂w = 2(y_pred - y) · X`.

**Q: Why does gradient descent need many small steps while Newton's method needs few large ones?**
A: Gradient descent trusts only the 1st-order (linear) Taylor term, which is only locally accurate — so steps must be small. Newton's method uses the 2nd-order (quadratic) term, which captures curvature, letting it jump much closer to the true minimum in fewer steps — at the cost of computing and inverting the Hessian.

**Q: What does a saddle point look like in the Hessian, and why are saddle points a bigger problem than local minima in deep learning?**
A: A saddle point has a Hessian with mixed-sign eigenvalues — curving up in some directions, down in others. In high dimensions, saddle points vastly outnumber local minima (having *all* eigenvalues be the same sign becomes exponentially unlikely as dimensionality grows), so escaping saddle points, not avoiding bad minima, is the practical challenge for optimizers.

**Q: Connect the Jacobian to what `.backward()` actually computes.**
A: `.backward()` never materializes a full Jacobian matrix. It computes a **vector-Jacobian product** `vᵀJ` at each layer, where `v` is the gradient flowing in from the layer above — mathematically the chain rule, computed in `O(n)` rather than the `O(n²)` it would take to build and multiply full Jacobian matrices.

**Q: How would you verify a custom backward pass is implemented correctly?**
A: Numerical gradient checking — compute the analytical gradient from your backward pass, then compute a central-difference approximation of the same gradient, and confirm they match to several decimal places on a small test input.

**Q: Why is Newton's method fine for logistic regression but not for a billion-parameter LLM?**
A: Logistic regression has on the order of thousands of parameters — an `n×n` Hessian and its inverse are computationally trivial. An LLM has billions of parameters, so `O(n²)` storage and `O(n³)` inversion for the Hessian are physically infeasible, forcing reliance on first-order methods.
