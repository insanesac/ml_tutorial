# Volume 3: K-Means

## Why Clustering Exists

Sometimes we have data with no labels.

We still want structure:
- natural groups
- segments
- prototypes

K-Means is a simple way to discover such groups automatically.

## Core Intuition

Two principles repeat until convergence:

1. Each point belongs to nearest centroid.
2. Each centroid should be the average of its assigned points.

## Assignment vs Update (Critical Distinction)

You struggled with this before, so separate them clearly.

### Assignment Step

Each point chooses nearest centroid by distance (usually Euclidean).

Keyword: **distance**.

### Update Step

Each centroid moves to mean of points assigned to that cluster.

Keyword: **mean position**, not mean distance.

## Why Mean?

K-Means minimizes squared distances.

For squared-error objectives, the arithmetic mean is the minimizer.

Why not median?
- Median minimizes absolute distance (`L1`), not squared distance (`L2`).

Why not mode?
- Mode is not a geometric center for continuous vectors.

## K-Means Objective

K-Means minimizes:

Within-Cluster Sum of Squares (WCSS)

`WCSS = Σ ||x_i - mu_{c_i}||^2`

Important:
- It has a clear loss/objective.
- But classical K-Means is not gradient descent.

It uses alternating optimization:
- assignment step
- centroid update step

## Why Outliers Break K-Means

Your `100,100` style example is perfect.

One extreme point can pull a centroid far away because mean is sensitive to outliers.

Result:
- distorted cluster centers
- worse assignments for normal points

## Elbow Method

To choose `K`:
1. Run K-Means for multiple `K` values.
2. Plot `K` vs WCSS.
3. Look for an “elbow” where gain starts diminishing.

Engineering weakness you spotted:
- This requires many full runs, which can be expensive.

## Complexity

`O(INKD)`

- `I` = iterations
- `N` = samples
- `K` = clusters
- `D` = features

## Strengths

- Simple and fast baseline
- Easy to interpret centroids
- Works well for compact, spherical clusters

## Weaknesses

- Must choose `K`
- Sensitive to initialization
- Sensitive to outliers
- Assumes roughly spherical/equal-variance clusters

## Common Traps

- Averaging distances instead of points
- Updating centroid with all points, not assigned points
- Forgetting reassignment after centroid move
- Hardcoding cluster count without validation

## K-Means++ Initialization

Random initialization can produce poor starting centroids (e.g. two centroids landing in the same cluster), leading to bad local optima. **K-Means++** fixes this:

```
1. Pick first centroid uniformly at random from the data.
2. For each remaining centroid:
   - Compute distance from every point to its nearest already-chosen centroid.
   - Pick the next centroid with probability proportional to (distance)² — 
     farther points are more likely to be chosen.
3. Run standard K-Means from these centroids.
```

**Why this works:** it spreads initial centroids out across the data instead of letting them cluster together, dramatically reducing the chance of converging to a bad local minimum. This is the default initialization in `scikit-learn`'s `KMeans`.

---

## Convergence Guarantee

K-Means is guaranteed to converge (WCSS never increases at any step) because both steps individually minimize WCSS:

- **Assignment step:** reassigning each point to its nearest centroid can only decrease or maintain WCSS
- **Update step:** the mean is the exact minimizer of squared distance, so recomputing centroids can only decrease or maintain WCSS

**Caveat:** it converges to a **local** minimum, not necessarily the global one — this is exactly why initialization (K-Means++) and multiple random restarts (`n_init` in scikit-learn) matter.

---

## Relationship to Gaussian Mixture Models (GMM) / EM

K-Means is a special, simplified case of the **Expectation-Maximization (EM)** algorithm applied to a Gaussian Mixture Model:

| | K-Means | GMM (via EM) |
|---|---|---|
| Assignment | Hard (each point belongs to exactly one cluster) | Soft (each point has a probability of belonging to each cluster) |
| Cluster shape | Assumes spherical, equal-variance clusters | Can model elliptical clusters with different covariances |
| E-step equivalent | Assign to nearest centroid | Compute posterior probability of each cluster given the point |
| M-step equivalent | Recompute centroid as mean | Recompute mean, covariance, and mixture weight for each Gaussian |

**L5 insight:** K-Means emerges from EM/GMM in the limit where each Gaussian's covariance shrinks to zero — assignments become "hard" (0 or 1) instead of soft probabilities. If asked "what does K-Means assume that GMM doesn't," the answer is: equal-variance, spherical clusters.

---

## Choosing K: Beyond the Elbow Method

The elbow method (WCSS vs K) is intuitive but subjective — "elbow" location is often ambiguous. A more principled alternative:

**Silhouette Score** measures how similar a point is to its own cluster vs other clusters:

```
s(i) = (b(i) - a(i)) / max(a(i), b(i))

a(i) = average distance to points in the same cluster
b(i) = average distance to points in the nearest other cluster
```

Ranges from -1 to 1; higher is better. Unlike the elbow method, it gives a single quantitative score per K, making comparison across K values more objective.

---

## 30-Second Explanation

K-Means is an unsupervised clustering algorithm that alternates between assigning points to their nearest centroid and updating centroids to the mean of assigned points. It minimizes within-cluster squared distance (WCSS) through iterative assignment-update steps, guaranteed to converge to a local minimum. K-Means++ initialization and multiple restarts mitigate the local-optima problem, and K-Means can be understood as a hard-assignment special case of EM applied to a Gaussian Mixture Model with equal-variance spherical clusters.
