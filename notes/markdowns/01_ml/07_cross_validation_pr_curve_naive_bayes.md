# Final Classical ML Topics: Cross Validation, PR Curve & Naive Bayes

## 1. Cross Validation

### Motivation

A single train-test split may produce misleading evaluation results:

```
80% Train | 20% Test → Accuracy = 91%
Was this split representative?
```

Cross Validation evaluates the model over **multiple train-validation splits** for a more reliable estimate of generalization.

### K-Fold Cross Validation

```
K = 5
Split: Fold1 | Fold2 | Fold3 | Fold4 | Fold5

Round 1: Train [2,3,4,5]  Validate [1]
Round 2: Train [1,3,4,5]  Validate [2]
...
Round 5: Train [1,2,3,4]  Validate [5]
```

Every fold serves as validation exactly once.

### Final Performance

```
Validation accuracies: 90%, 92%, 91%, 89%, 93%
Final score: Mean = 91%
```

Much more stable than a single split.

### Advantages

- Better estimate of generalization
- Efficient use of limited data
- Useful for hyperparameter tuning
- Reduces dependence on one random split

### Disadvantages

- Computationally expensive (K training rounds)
- Rarely used for very large deep learning models

### Why Not For LLM Training?

Training a modern LLM already requires enormous compute. Repeating training K times is generally infeasible.

### Stratified K-Fold

Plain K-Fold can accidentally create folds with wildly different class distributions, especially with imbalanced data. **Stratified K-Fold** preserves the original class ratio in every fold:

```
Original: 90% Class A, 10% Class B
Every fold: ~90% Class A, ~10% Class B
```

**Always use stratified splitting for classification with imbalanced classes** — otherwise a fold could end up with zero examples of the minority class.

### Time Series: Never Use Standard K-Fold

Standard K-Fold shuffles data randomly, which leaks future information into training when data has a temporal order (e.g. stock prices, user behavior over time).

**Fix — walk-forward / time-series split:**

```
Fold 1: Train [1..10]        Validate [11..15]
Fold 2: Train [1..15]        Validate [16..20]
Fold 3: Train [1..20]        Validate [21..25]
```

Training data always precedes validation data in time — never validate on the past using data from the future.

---

## 2. Precision-Recall Curve

### Motivation

Accuracy becomes misleading for imbalanced datasets:

```
1000 Patients: 990 Healthy, 10 Cancer
Model predicts "Everyone Healthy" → Accuracy = 99%
Yet the model completely fails to detect cancer.
```

### Precision

**Of all predicted positives, how many were actually positive?**

```
Precision = TP / (TP + FP)
```

High Precision → Few False Positives

**Think:** Can I trust the model when it predicts Positive?

### Recall

**Of all actual positives, how many did the model detect?**

```
Recall = TP / (TP + FN)
```

High Recall → Few False Negatives

**Think:** Did the model find all the positive examples?

### Memory Trick

| Metric | Denominator | Thinks About |
|---|---|---|
| **Precision** | Predicted Positives (TP + FP) | "Of what I predicted as positive..." |
| **Recall** | Real Positives (TP + FN) | "Of what is actually positive..." |

### Threshold Trade-off

| Threshold | Precision | Recall | Effect |
|---|---|---|---|
| High | ↑ | ↓ | Only highly confident predictions accepted |
| Low | ↓ | ↑ | More positives detected, but more false positives |

### PR Curve

Each classification threshold produces a (Precision, Recall) pair. Plotting these produces the PR Curve. **Larger area under the curve = better classifier.**

### F1 Score — Balancing Precision and Recall

A single number combining both, using the harmonic mean (not arithmetic mean):

```
F1 = 2 · (Precision · Recall) / (Precision + Recall)
```

**Why harmonic mean, not average?** The harmonic mean punishes extreme imbalance between precision and recall much more than the arithmetic mean does — a model with `Precision=1.0, Recall=0.01` gets an arithmetic mean of `0.5` (looks decent) but an F1 of `~0.02` (correctly reflects how useless it is).

**F-beta generalization:** `F_β` weights recall `β` times as much as precision — use `F2` when missing a positive is worse than a false alarm (e.g. cancer screening), `F0.5` when false alarms are more costly.

### ROC Curve & AUC

Plots **True Positive Rate** (= Recall) vs **False Positive Rate** across thresholds:

```
TPR = TP / (TP + FN)     — same as Recall
FPR = FP / (FP + TN)
```

**AUC (Area Under the Curve):** probability that the model ranks a random positive example higher than a random negative example. `AUC = 0.5` is random guessing; `AUC = 1.0` is perfect ranking.

### PR vs ROC

| | ROC Curve | PR Curve |
|---|---|---|
| Best for | Balanced datasets | Imbalanced datasets |
| Behavior on imbalance | Can look deceptively good — FPR denominator (TN) is huge, so it stays low even with many false positives | More sensitive — precision denominator only counts predicted positives, exposing the false-positive problem directly |

**L5 insight:** on a 99%-negative dataset, a poor classifier can still show a good-looking ROC curve because the huge number of true negatives makes FPR look small — this is exactly why PR curves are preferred for imbalanced problems like fraud detection or rare disease screening.

---

## 3. Naive Bayes

### Motivation

```
Email contains: "Free", "Money", "Lottery"
Spam or Not Spam?
```

Naive Bayes computes P(Spam | Email) using Bayes' Theorem.

### Bayes Theorem

```
P(A|B) = P(B|A) × P(A) / P(B)

For classification:
P(Class | Features) → predict class with highest posterior
```

### Why "Naive"?

Assumes all input features are **conditionally independent**:

```
P(Spam | Free, Money, Lottery) ∝ P(Spam) × P(Free|Spam) × P(Money|Spam) × P(Lottery|Spam)
```

This assumes "Free" is independent of "Money" — rarely true, but the classifier often performs surprisingly well.

### Training

Estimate:
- **Class Prior:** P(Class)
- **Feature Likelihood:** P(Feature | Class)

### Prediction

```
P(Class) × P(Feature_1|Class) × P(Feature_2|Class) × ...
→ Choose class with highest posterior probability
```

### The Zero-Probability Problem & Laplace Smoothing

**Critical failure mode:** if a word (e.g. "cryptocurrency") never appeared in spam emails during training, `P("cryptocurrency" | Spam) = 0`. Since Naive Bayes multiplies all feature likelihoods together, this single zero **wipes out the entire product** — no matter how spammy every other word is, the whole prediction becomes zero.

**Fix — Laplace (add-one) smoothing:**

```
P(word | class) = (count(word, class) + α) / (total_words_in_class + α · vocab_size)
```

Adding a small pseudo-count `α` (typically 1) to every word's count ensures no probability is ever exactly zero, even for unseen words. This is essentially a Bayesian prior — treating every word as if it appeared `α` extra times in every class before seeing any real data.

**L5 insight:** this is a specific instance of a very general pattern — any time you multiply probabilities estimated from finite counts, unseen combinations get zero probability unless you smooth. The same idea appears in n-gram language models (smoothing unseen n-grams) and is conceptually related to why Bayesian priors matter in general — they prevent overconfident zero/one probabilities from insufficient data.

### Types

| Type | Features | Use Case |
|---|---|---|
| Gaussian | Continuous numerical | Real-valued features |
| Multinomial | Word counts | Text classification (most common) |
| Bernoulli | Binary (present/not) | Binary feature presence |

### Advantages

- Extremely fast
- Requires little training data
- Strong baseline for text classification
- Easy to implement

### Disadvantages

- Strong independence assumption
- Usually less accurate than modern discriminative models

### Why Does It Still Work?

Although calculated probabilities may be inaccurate, the **correct class often still receives the highest score**. Classification depends on ranking, not perfectly calibrated probabilities.

---

## Precision vs Recall Cheat Sheet

| Metric | Formula | Measures |
|---|---|---|
| Precision | TP / (TP + FP) | Of predicted positives, how many were correct? |
| Recall | TP / (TP + FN) | Of actual positives, how many were found? |
| F1 | 2·P·R / (P+R) | Harmonic mean — punishes imbalance between precision and recall |
| ROC-AUC | Area under TPR vs FPR curve | Probability of ranking a random positive above a random negative |

## Classical ML Summary

| Topic | Core Idea |
|---|---|
| Decision Tree | Recursive feature splitting using impurity reduction |
| Random Forest | Ensemble of independent trees using bagging |
| XGBoost | Sequential boosting using residual correction |
| PCA | Dimensionality reduction through maximum variance |
| Cross Validation | Reliable evaluation using multiple train-validation splits; stratify for imbalance, never shuffle for time series |
| PR Curve / F1 / ROC-AUC | Evaluation metrics for imbalanced classification |
| Naive Bayes | Probabilistic classifier using Bayes' Theorem; requires Laplace smoothing to avoid zero-probability collapse |
