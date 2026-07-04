# Volume 2: Logistic Regression

## Why Linear Regression Fails for Classification

Linear regression outputs any real number:
- `-15`
- `42`
- `500`

These values cannot be interpreted as probabilities.

For binary classification, we need output in `[0, 1]`.

## Core Idea

1. Compute a linear score
2. Convert that score to probability

Linear score:

`z = wx + b`

Probability:

`p = sigmoid(z)`

## What Is Sigmoid?

Not just a formula — think of it as a compression machine.

It maps:
- input: `(-∞, +∞)`
- output: `(0, 1)`

So any linear score becomes a valid probability.

## What Is `z`?

`z` is the raw model score before sigmoid.

Interpretation: **log-odds** (also called logit).

This section matters because confusion about `z` creates confusion in both loss and gradients.

## Odds and Log-Odds Intuition

Start with probability.

Example: 75% rain chance.
- `p = 0.75`
- `1 - p = 0.25`

Odds are:

`odds = p / (1 - p) = 0.75 / 0.25 = 3`

Meaning: `3:1` in favor.

Why log-odds?
- Odds range: `(0, ∞)`
- Log-odds range: `(-∞, +∞)`

Linear models naturally produce values on `(-∞, +∞)`, so predicting log-odds is a perfect fit.

Then sigmoid converts log-odds back into probability.

## Why Not MSE?

For classification, MSE is usually a poor fit:
- optimization can be less stable
- probability calibration behavior is weaker

Use **cross-entropy loss** instead.

## Cross-Entropy Intuition

Think in four cases:

- Correct + certain -> tiny loss
- Correct + unsure -> moderate loss
- Wrong + unsure -> moderate/high loss
- Wrong + certain -> huge loss

This is exactly the behavior we want from a classification loss.

## The "Magic" Gradient: `p - y`

A favorite interview result:

For sigmoid + cross-entropy, gradient w.r.t. `z` simplifies to:

`p - y`

Why this is powerful:
- elegant derivation
- efficient implementation
- easy debugging signal

This simplification comes from combining:
- sigmoid derivative
- cross-entropy derivative

## Training Loop

1. Compute `z = wx + b`
2. Compute `p = sigmoid(z)`
3. Compute cross-entropy loss
4. Compute gradients (`p - y` core term)
5. Update `w`, `b`
6. Repeat

## Complexity

- Training: `O(END)`
- Inference: `O(D)` per sample

## Common Traps

- Forgetting sigmoid in forward pass
- Taking `log(0)` (fix with clipping)
- Using predicted class instead of probability inside loss
- Confusing logit (`z`) with probability (`p`)

## Decision Boundary

Logistic regression predicts class 1 when `p > 0.5`, which (since sigmoid is monotonic) is equivalent to `z > 0`:

```
p > 0.5  ⟺  z = wx + b > 0
```

This means the decision boundary is exactly the **linear** hyperplane `wx + b = 0` — logistic regression is a linear classifier, even though its output probabilities are nonlinear (via sigmoid). This is why it fails on data that isn't linearly separable (e.g. XOR pattern) without manual feature engineering (polynomial features, interaction terms).

---

## Multi-Class Extension: Softmax Regression

Binary logistic regression generalizes directly to `C` classes:

```
z = [z_1, z_2, ..., z_C]        # one linear score per class
p = softmax(z)                  # p_i = e^(z_i) / Σ e^(z_j)
```

**Loss:** categorical cross-entropy — same "select the log-probability of the correct class" idea as binary cross-entropy:

```
Loss = -log(p_correct_class)
```

**Gradient:** the same beautiful simplification holds for the whole vector:

```
∂Loss/∂z = p - y     (y is one-hot)
```

**L5 insight:** binary logistic regression is just the `C=2` special case of softmax regression — sigmoid *is* softmax over two classes where one logit is fixed at 0. This is exactly the loss used for the output layer of essentially every classifier and every LLM's next-token prediction head.

---

## Regularization

Same idea as linear regression — penalize large weights to reduce overfitting:

```
L2 (Ridge):  Loss = CrossEntropy + λ Σ w_i²
L1 (Lasso):  Loss = CrossEntropy + λ Σ |w_i|
```

**Practical note:** `scikit-learn`'s `LogisticRegression` applies L2 regularization by default (`C` parameter is the *inverse* of `λ` — smaller `C` means stronger regularization).

---

## 30-Second Explanation

Logistic regression performs binary classification by modeling log-odds as a linear function of features and converting that score into probability through sigmoid. It learns parameters by minimizing cross-entropy loss, with the key gradient term simplifying to `p - y`. It produces a linear decision boundary and generalizes to multi-class problems via softmax regression, where the same `p - y` gradient holds for the full probability vector.
