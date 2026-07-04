# Volume 1: Linear Regression & Gradient Descent

## The Learning Problem

Machine learning starts with a simple question:

Given examples of inputs and outputs, how do we learn a rule that generalizes to unseen data?

### Why not memorize points?

Memorization gives zero error on training samples but usually fails on new inputs.

A model should capture pattern, not store a lookup table.

### Why fit a line?

A line is the simplest useful relationship between input and output.

Simple models are easier to train, interpret, and debug.

### What is a parameter?

A parameter is a controllable value the model learns from data.

In linear regression:
- `w` controls how strongly `x` changes prediction
- `b` shifts prediction up/down

### What is a model?

A model is a parameterized function that maps input to output.

For 1D linear regression:

`y_hat = wx + b`

## Prediction Intuition

You already discovered:

`y_hat = wx + b`

Interpretation:
- `w` = slope knob
- `b` = vertical shift

## Loss: How Wrong Are We?

We need a scalar score of “badness” to optimize.

For linear regression, we use Mean Squared Error (MSE):

`MSE = (1/N) * Σ(y_hat - y)^2`

Why square?
- Large mistakes are punished heavily.
- Positive and negative errors cannot cancel.

## What Is a Gradient?

Not “just a derivative formula.”

Gradient answers this practical question:

If I nudge a parameter, what happens to loss?

- Positive gradient: increasing parameter increases loss.
- Negative gradient: increasing parameter decreases loss.

So the gradient is a direction signal for update.

## Why Move Opposite the Gradient?

One of the most important intuitions.

- Gradient points uphill (increase in loss).
- We want downhill (decrease in loss).

So we update:

`w_new = w - lr * dL/dw`

Same for `b`.

## Why Does `x` Appear in `dL/dw`?

Major insight:

`w` affects prediction only through `wx`.

So if `x` is large, a tiny change in `w` causes a larger change in `y_hat`, which causes a larger effect on loss.

That is why `x` naturally appears in the gradient.

## Chain Rule (Intuition First)

You do not need to treat chain rule as a trick.

Think of dependencies:

`w -> prediction -> error -> loss`

Changing `w` cannot affect loss directly.
It must flow through each intermediate node.

Chain rule = multiply local sensitivities along that path.

This dependency-tracking view is crucial later for:
- Logistic Regression
- Neural Networks
- Backpropagation

## Gradient Descent Loop

1. Predict `y_hat`
2. Compute error
3. Compute gradients
4. Update parameters
5. Repeat

## Learning Rate Intuition

Learning rate (`lr`) controls step size.

- Too small: very slow learning
- Medium: stable progress
- Too large: overshoot, oscillation, exploding loss

Important clarification:
- Overshooting from large `lr` is not vanishing gradient.
- Vanishing gradient is about tiny gradients, usually in deep networks.

## Bias vs Variance (Introduced Here)

This is a general ML concept, not just KNN.

- High bias: model too simple, underfits patterns.
- High variance: model too flexible, overfits noise.

Linear regression can show both, depending on features, regularization, and data complexity.

## Complexity

- Training: `O(END)`
  - `E` = epochs
  - `N` = samples
  - `D` = features
- Inference: `O(D)` per sample

## Common Traps

- Forgetting learning rate
- Wrong error sign in gradient
- Mixing MSE and RMSE
- Using vector bias when scalar bias is intended

## Closed-Form Solution: The Normal Equation

Gradient descent isn't the only way to solve linear regression — for MSE, there's an exact closed-form solution:

```
w = (XᵀX)⁻¹ Xᵀy
```

**Derivation intuition:** MSE is convex in `w`, so its minimum is where the gradient is exactly zero. Setting `∇L = 0` and solving for `w` algebraically gives this formula directly.

**When to use which:**

| Method | Cost | Use when |
|---|---|---|
| Normal equation | `O(D³)` (matrix inversion) + `O(ND²)` | Small `D` (few hundred features), exact answer wanted |
| Gradient descent | `O(NDE)` per full run | Large `D` or large `N`, or `XᵀX` is singular/ill-conditioned |

**L5 insight:** the normal equation becomes impractical once `D` grows large because `O(D³)` matrix inversion dominates — this is exactly why every large-scale ML system (and every neural network) uses gradient-based optimization instead of solving for the closed form.

---

## Regularization: Ridge & Lasso

Plain linear regression can overfit, especially with many correlated features. Add a penalty term to the loss:

```
Ridge (L2):  Loss = MSE + λ Σ w_i²
Lasso (L1):  Loss = MSE + λ Σ |w_i|
```

| | Ridge (L2) | Lasso (L1) |
|---|---|---|
| Effect on weights | Shrinks toward zero | Can force weights to exactly zero |
| Feature selection | No | Yes (implicit) |
| Handles multicollinearity | Yes, shrinks correlated weights together | Arbitrarily picks one of a correlated group |
| Closed-form solution | Yes: `w = (XᵀX + λI)⁻¹ Xᵀy` | No — requires iterative solvers (coordinate descent) |

**Why does adding `λI` help numerically?** If `XᵀX` is singular or ill-conditioned (common with correlated features), it can't be inverted reliably. Adding `λI` guarantees the matrix is invertible and well-conditioned — this is literally why Ridge regression is also called "regularized least squares."

**Elastic Net** combines both: `λ1 Σ|w_i| + λ2 Σw_i²` — gets Lasso's sparsity with Ridge's stability on correlated features.

---

## Assumptions of Linear Regression

L5 interviewers often probe whether you know *when linear regression is the wrong tool*:

| Assumption | What breaks if violated |
|---|---|
| **Linearity** | Relationship between X and y isn't actually linear → systematic prediction bias |
| **Homoscedasticity** | Constant error variance across all X values; violated → unreliable confidence intervals, though point predictions from OLS remain unbiased |
| **No multicollinearity** | Correlated features → unstable, high-variance coefficient estimates (fixed by Ridge) |
| **Independence of errors** | Violated in time series/sequential data → standard errors are wrong |
| **Normally distributed errors** | Needed for valid hypothesis tests/confidence intervals, not for point predictions |

---

## R² — Goodness of Fit

```
R² = 1 - (SS_residual / SS_total)
```

- `R² = 1` → model explains all variance
- `R² = 0` → model is no better than predicting the mean
- `R²` can go negative on a test set if the model is worse than the mean baseline

**Caveat:** `R²` always increases (or stays the same) when you add more features, even useless ones — use **adjusted R²** or cross-validation to compare models fairly.

---

## 30-Second Explanation

Linear regression predicts continuous values by fitting a weighted linear relationship between input features and target values. It learns `w` and `b` by minimizing mean squared error, either via the closed-form normal equation for small feature sets or gradient descent for large-scale problems. Ridge/Lasso regularization control overfitting and multicollinearity by penalizing large weights.
