# Probability, Information Theory & Statistics

## The Big Picture

These three fields answer different questions:

- **Probability:** What is our belief about an outcome before observing it?
- **Information Theory:** How much do we learn when an event occurs?
- **Statistics:** How should beliefs change after observing new evidence?

---

## 1. Probability

### Definition

Probability represents our **belief** about an outcome before observing it. It is not the outcome itself.

```
Fair Die: P(1) = 1/6, P(2) = 1/6, ..., P(6) = 1/6
```

**Properties:**
- `0 ≤ P(x) ≤ 1`
- Sum of probabilities = 1

A collection of probabilities over all outcomes is called a **Probability Distribution**.

### Joint, Marginal & Independence

**Joint probability** — both events happen together:
```
P(A, B) = P(A ∩ B)
```

**Marginal probability** — probability of one variable, summing out the other:
```
P(A) = Σ_b P(A, b)
```

**Independence** — knowing one tells you nothing about the other:
```
P(A, B) = P(A) · P(B)     ⟺     P(A|B) = P(A)
```

**Why this matters:** most ML models assume conditional independence to make computation tractable (e.g. Naive Bayes assumes features are independent given the class; autoregressive LLMs factor the joint probability of a sequence into a product of conditionals *without* assuming independence — see below).

### Chain Rule of Probability

Any joint distribution can be factored exactly, with no independence assumption:

```
P(x1, x2, ..., xn) = P(x1) · P(x2|x1) · P(x3|x1,x2) · ... · P(xn|x1,...,xn-1)
```

**This is precisely how autoregressive language models work** — each token's probability is conditioned on all previous tokens, and the model's job is to learn each factor `P(x_t | x_<t)`.

---

## 2. Information (Surprise)

### Question

How much information do we gain when an event occurs?

### Observation

- Common events carry **little** information
- Rare events carry **lots** of information

### Requirements for an information measure

1. Probability decreases → Information increases
2. Certain event (P=1) → Information = 0
3. Independent events should have **additive** information

Since probabilities multiply while information should add, logarithm naturally appears.

### Formula

```
I(x) = -log(P(x))
```

**Interpretation:**
- High probability → Low surprise
- Low probability → High surprise

---

## 3. Entropy

### Question

How surprised are we **on average**?

Entropy is simply the **expected surprise**:

```
H(P) = -Σ P(x) log(P(x))
```

**Interpretation:** Average uncertainty of a probability distribution.

### Examples

| Distribution | Entropy |
|---|---|
| Fair coin (0.5, 0.5) | High |
| Biased coin (0.999, 0.001) | Low |

Higher entropy means greater uncertainty.

---

## 4. Cross Entropy

Entropy measures surprise using the **true** distribution. Cross Entropy measures surprise using the **model's predicted** distribution.

```
H(P,Q) = -Σ P(x) log(Q(x))
```

Where:
- `P` = True distribution
- `Q` = Model prediction

**Interpretation:** Average surprise experienced by the model.

In classification with one-hot labels:

```
Loss = -log(predicted probability of the correct class)
```

**Why `y * log(pred)`?** The true label acts as a selector. Only the correct class contributes to the loss.

---

## 5. KL Divergence

### Question

How much **additional** surprise do we experience because our beliefs are incorrect?

```
KL(P||Q) = CrossEntropy(P,Q) - Entropy(P)
```

**Interpretation:**

```
Cross Entropy = Entropy + KL Divergence
```

**Properties:**
- `KL ≥ 0`
- `KL = 0` only when `P = Q`

**Intuition:** KL Divergence is the "cost of having incorrect beliefs."

---

## 5b. Mutual Information

### Question

Does knowing one variable tell me something about the other?

This is about **variables**, not events.

### Example

```
Variable 1: Height
Variable 2: Weight

If I tell you someone is 220 cm tall...
Does that help you guess their weight?
Yes → Positive mutual information.
```

### Another Example

```
Variable A: Outside Temperature
Variable B: Ice Cream Sales

Hot day → You'd expect higher ice cream sales.
Temperature ↔ Ice Cream Sales → High mutual information.
But they're certainly not mutually exclusive — they happen together!
```

### Mutually Exclusive vs Independent vs Mutual Information

These are three completely different ideas sharing the word "mutual":

| Concept | Question |
|---|---|
| Mutually Exclusive | Can these two events happen together? |
| Independent | Does one event affect the probability of the other? |
| Mutual Information | Does knowing one variable reduce uncertainty about the other? |

### Coin Toss Example

```
Event A: Heads
Event B: Tails
```

- **Mutually exclusive?** Yes — they can't both happen on the same toss.
- **Independent?** No — if you know it's Heads, it definitely isn't Tails.
- **Mutual information?** Knowing one completely determines the other, so they share information.

Don't let the word "mutual" fool you — it's just an English word reused in different contexts.

### Relationship to KL Divergence

Mutual information `I(X; Y)` measures how much knowing Y reduces uncertainty about X. It can be expressed as the KL divergence between the joint distribution and the product of marginals:

```
I(X; Y) = KL(P(X,Y) || P(X)·P(Y))
```

If X and Y are independent, `P(X,Y) = P(X)·P(Y)`, so `I(X; Y) = 0` — knowing Y tells you nothing about X.

---

## 6. Perplexity

Cross entropy is difficult to interpret. Researchers convert it into an equivalent number of equally likely choices.

```
Perplexity = exp(Cross Entropy)
```

**Interpretation:** Average number of equally likely choices the model is confused between.

| Perplexity | Meaning |
|---|---|
| 2 | Model behaves as if choosing between ~2 next tokens |
| 100 | Model is highly uncertain |

**Relationship:**

```
Lower Cross Entropy → Lower Perplexity → Better language model
```

---

## 7. Conditional Probability

### Definition

Probability of A after learning that B is true.

```
P(A|B) = P(A ∩ B) / P(B)
```

**Interpretation:** Conditional probability **shrinks the universe**.

### Example

```
52 cards → Given card is a Spade → Universe becomes 13 cards

P(Ace of Spades | Spade) = 1 / 13
```

The numerator stays the same. The denominator changes because impossible worlds are discarded.

---

## 8. Bayes' Theorem

Derived directly from conditional probability:

```
         P(B|A) P(A)
P(A|B) = ─────────────
              P(B)
```

**Interpretation:** Bayes **reverses** probability. It converts:

- "What is the probability of observing the evidence given the cause?"
- into "What is the probability of the cause given the observed evidence?"

### Examples

```
Disease → Symptoms    (reality runs cause → effect)
Fire → Smoke
Rain → Umbrella

Inference runs: Effect ↑ → Cause?
```

---

## 8b. Maximum Likelihood Estimation (MLE)

### Question

Given observed data, what parameter values `θ` make that data **most probable**?

```
θ_MLE = argmax_θ  P(data | θ)
```

### Why We Use Log-Likelihood

Multiplying many small probabilities underflows numerically, and products are harder to differentiate than sums. Since `log` is monotonic, maximizing the likelihood is equivalent to maximizing the **log-likelihood**:

```
θ_MLE = argmax_θ  Σ log P(x_i | θ)
```

### The Central Connection: MLE = Cross-Entropy Minimization

For classification with a categorical label distribution, maximizing log-likelihood of the correct class is **identical** to minimizing cross-entropy loss:

```
argmax_θ  log P(y | x; θ)   ≡   argmin_θ  -log P(y | x; θ)   ≡   argmin_θ  CrossEntropy(y, ŷ)
```

**This is why every classifier (and every LLM) trains with cross-entropy loss** — it isn't an arbitrary choice, it's the direct consequence of doing maximum likelihood estimation under a categorical/multinomial distribution assumption.

### Worked Example: Linear Regression as MLE

Assume targets are generated as `y = f(x) + ε` where `ε ~ N(0, σ²)` (Gaussian noise). The likelihood of the data under this model, maximized via log-likelihood, reduces to minimizing squared error:

```
argmax_θ  log P(y | x; θ)  ≡  argmin_θ  Σ (y_i - f(x_i))²
```

**This is why mean squared error is the natural loss for regression** — it's MLE under a Gaussian noise assumption, exactly parallel to how cross-entropy is MLE under a categorical assumption.

---

## 9. Expectation

### Question

What happens **on average**?

```
E[X] = Σ P(x) · X
```

**Interpretation:** Weighted average of all possible outcomes.

**Connection:** Entropy itself is simply the expectation of surprise:

```
Entropy = E[-log(P)]
```

---

## 10. Variance

Expectation tells us the average. Variance tells us **how spread out** values are.

Naively averaging deviations fails because positives and negatives cancel. Solution: **square** deviations.

```
Var(X) = E[(X - μ)²]
```

**Interpretation:** Average squared distance from the mean. Higher variance means greater spread.

---

## 11. Standard Deviation

Variance has squared units (e.g., height variance = cm²). Standard deviation restores the original units.

```
StdDev = √Variance
```

**Interpretation:** Typical deviation from the mean.

---

## 11b. Bias-Variance Tradeoff

Decompose a model's expected prediction error into three parts:

```
Error = Bias² + Variance + Irreducible Noise
```

| Term | Meaning | Symptom |
|---|---|---|
| **Bias** | Error from wrong assumptions (model too simple) | Underfitting — high train and test error |
| **Variance** | Error from sensitivity to the specific training set (model too complex) | Overfitting — low train error, high test error |
| **Irreducible noise** | Inherent randomness in the data | Cannot be reduced by any model |

**Why this matters:** every model-capacity decision (regularization strength, model size, number of features, tree depth) is a bias-variance tradeoff. High-capacity models (deep nets, unpruned trees) have low bias but high variance; simple models (linear regression, shallow trees) have high bias but low variance.

**Connection to regularization:** L2 regularization deliberately introduces a small amount of bias to substantially reduce variance — this is why regularized models often generalize better despite technically fitting the training data slightly worse.

---

## 12. Covariance

### Question

Do two variables move together?

```
Cov(X,Y) = E[(X - μx)(Y - μy)]
```

| Covariance | Meaning |
|---|---|
| Positive | Both variables increase together |
| Negative | One increases while the other decreases |
| Near zero | No linear relationship |

**Relationship:** Variance is simply covariance with itself:

```
Var(X) = Cov(X, X)
```

---

## 13. Correlation

### Problem

Covariance depends on measurement units.

### Solution

Normalize covariance:

```
Correlation = Cov(X,Y) / (σx · σy)
```

| Value | Meaning |
|---|---|
| +1 | Perfect positive relationship |
| 0 | No linear relationship |
| -1 | Perfect negative relationship |

---

## 13b. Law of Large Numbers (LLN)

As you average more independent samples of a random variable, the sample average converges to the true expected value:

```
(1/n) Σ X_i  →  E[X]     as n → ∞
```

**Why this matters in ML:** this is the theoretical justification for mini-batch gradient descent — the average gradient over a mini-batch is a noisy but unbiased estimate of the true gradient over the full dataset, and larger batches give lower-variance (more accurate) estimates. It's also why Monte Carlo estimation (used in RL, VAEs, sampling-based evaluation) works at all.

---

## 14. Gaussian Distribution

### Question

Why do so many natural phenomena follow a bell curve?

### Answer

Because many independent random factors combine together. This is explained by the **Central Limit Theorem (CLT)**: the sum (or average) of a large number of independent, identically distributed random variables approaches a Gaussian distribution, *regardless of the shape of the original distribution*.

**Distinction from LLN:** the Law of Large Numbers says the sample average converges to a single number (the true mean). The CLT goes further — it describes the *shape* of the distribution of that average around the true mean (it's approximately Gaussian, with spread shrinking as `σ/√n`).

### Examples

Height, IQ, sensor noise, measurement errors, weight initialization.

### Parameters

The Gaussian is fully described by only two parameters:

| Parameter | Role |
|---|---|
| Mean (μ) | Determines the center |
| Standard Deviation (σ) | Determines the width |

**Notation:** `N(μ, σ²)`

### 68-95-99.7 Rule

| Range | % of values |
|---|---|
| ±1σ | ~68% |
| ±2σ | ~95% |
| ±3σ | ~99.7% |

### Applications

Diffusion models (Gaussian noise), weight initialization, measurement errors, Kalman filters, Gaussian processes, data normalization.

---

## Key Interview Takeaways

| Concept | One-line |
|---|---|
| Probability | Belief before observing an outcome |
| Joint / Marginal / Independence | Together / summed-out / knowing one tells nothing about the other |
| Chain Rule of Probability | Exact factorization of a joint distribution — the math behind autoregressive LLMs |
| Information | Surprise (`-log(P)`) |
| Entropy | Average surprise |
| Cross Entropy | Average surprise using model's predicted probabilities |
| KL Divergence | Extra surprise caused by incorrect beliefs |
| Mutual Information | Does knowing one variable reduce uncertainty about the other? |
| Perplexity | Average number of equally likely choices the model considers |
| Conditional Probability | Shrink the universe after observing evidence |
| Bayes' Theorem | Reason backwards from observed effects to possible causes |
| Maximum Likelihood Estimation | Choose parameters that make observed data most probable — the reason cross-entropy and MSE are used as losses |
| Expectation | Weighted average |
| Variance | Average squared deviation from the mean |
| Standard Deviation | Typical deviation in original units |
| Bias-Variance Tradeoff | Underfitting vs overfitting, formalized |
| Covariance | Do two variables move together? |
| Correlation | Normalized covariance (unitless, -1 to +1) |
| Law of Large Numbers | Sample average converges to true mean — why mini-batches work |
| Central Limit Theorem | Averages of many independent variables become Gaussian |
| Gaussian | Distribution produced by many independent random effects |

---

## L5 Interview Q&A

**Q: Derive why minimizing cross-entropy loss is equivalent to maximum likelihood estimation.**
A: For a classification model, the likelihood of the correct label under the model is `P(y|x;θ)`. MLE maximizes `Σ log P(y_i|x_i;θ)`. Since we conventionally minimize losses, we take the negative: `-Σ log P(y_i|x_i;θ)`, which is exactly the cross-entropy loss summed over the dataset. They are the same objective, just framed as maximization vs. minimization.

**Q: Why is mean squared error the "natural" loss for regression?**
A: If you assume targets are generated as `y = f(x) + ε` with Gaussian noise `ε ~ N(0,σ²)`, then the log-likelihood of the data under this model is (up to constants) `-Σ(y_i - f(x_i))²`. Maximizing this log-likelihood is identical to minimizing squared error — MSE is MLE under a Gaussian noise assumption, exactly parallel to cross-entropy being MLE under a categorical assumption.

**Q: How does the chain rule of probability relate to how GPT generates text?**
A: GPT factors the joint probability of a full sequence as a product of conditionals: `P(x1,...,xn) = ∏ P(x_t | x_<t)`. This is the exact, assumption-free chain rule of probability — no independence is assumed. Training with next-token cross-entropy loss is directly training the model to approximate each conditional factor.

**Q: Explain the bias-variance tradeoff using a concrete example from LLM fine-tuning.**
A: A model that's under-trained or too heavily regularized (e.g. very low-rank LoRA, too few epochs) has high bias — it can't capture the target task's patterns, hurting both train and validation performance. A model fine-tuned too long or with too much capacity has high variance — it memorizes training examples and generalizes poorly to new prompts. Early stopping and adapter rank are direct levers on this tradeoff.

**Q: Why does mini-batch gradient descent work despite each batch's gradient being an approximation?**
A: By the Law of Large Numbers, the average gradient over a mini-batch is an unbiased estimator of the true full-dataset gradient, and by the Central Limit Theorem, its distribution around the true gradient is approximately Gaussian with variance shrinking as batch size grows — so on average, and over many steps, the noisy updates still track the true descent direction.

**Q: What's the practical difference between mutual information being zero and two variables being uncorrelated?**
A: Zero correlation only rules out a *linear* relationship — two variables can be strongly, deterministically related in a nonlinear way (e.g. `Y = X²` for `X` symmetric around 0) and still have zero correlation. Zero mutual information is much stronger — it means the variables are fully statistically independent, with no relationship of any kind, linear or otherwise.
