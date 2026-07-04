# Volume 4: KNN

## What Problem Does It Solve?

KNN performs supervised classification using nearby labeled examples.

Given a new point, it predicts label from the labels of nearest training points.

## Why It Is Called "Lazy"

KNN has almost no explicit training phase.

It mostly stores the dataset.

Computation is deferred to prediction time.

That is why KNN is called a **lazy learner**.

## Prediction Flow

1. Compute distance to all training points
2. Select `K` nearest points
3. Gather their labels
4. Majority vote
5. Return predicted class

## Why Inference Is Expensive

For each query, KNN compares against all stored points.

That means prediction cost scales with training set size.

## `K = 1`

- Very flexible decision boundary
- Can memorize noise
- Low bias, high variance

## Large `K`

- Smoother decision boundary
- Uses broader/global neighborhood
- High bias, low variance

## Bias-Variance Tradeoff via KNN

KNN is one of the clearest ways to explain bias/variance:

- Small `K`: reacts strongly to local fluctuations -> variance risk
- Large `K`: oversmooths and misses local structure -> bias risk

## Complexity

Per prediction:

- Distance computation: `O(ND)`
- Full sort approach: `O(ND + NlogN)`
- Using partial selection (`argpartition` style): near `O(ND)`

Where:
- `N` = training samples
- `D` = features

## Practical Notes

- Feature scaling is important (distance-based method)
- Class imbalance can skew voting
- Weighted voting can improve robustness

## Common Traps

- Voting on neighbor indices instead of neighbor labels
- Using fixed threshold instead of nearest-neighbor voting
- Forgetting to use exactly `K` nearest points
- Hardcoding label assumptions

## Curse of Dimensionality

KNN relies on the notion of "nearby" points being meaningfully similar. In high dimensions, this breaks down:

- As `D` grows, the volume of space grows exponentially, so points become sparse and roughly equidistant from each other
- The ratio between the nearest and farthest neighbor distance approaches 1 — "nearest" stops being meaningful

**Practical consequence:** KNN degrades badly on high-dimensional data (e.g. raw pixel values, high-dimensional embeddings) unless you first reduce dimensionality (PCA) or use a learned similarity metric.

**L5 insight:** this is exactly why modern retrieval systems (RAG, semantic search) use dense embeddings from a trained encoder rather than raw high-dimensional features — a good embedding space is explicitly trained so that Euclidean/cosine distance in that lower-dimensional space is meaningful.

---

## Faster Search: Beyond Brute Force

Brute-force KNN is `O(ND)` per query — too slow for large datasets. Alternatives:

| Structure | Idea | Complexity | Limitation |
|---|---|---|---|
| **KD-Tree** | Recursively partition space along axes | `O(log N)` average | Degrades to `O(N)` in high dimensions (curse of dimensionality again) |
| **Ball Tree** | Partition space using hyperspheres | `O(log N)` average | Better than KD-Tree in higher dimensions, still struggles beyond ~20D |
| **Approximate NN (ANN)** — e.g. HNSW, FAISS | Trade exactness for speed | Sub-linear, scales to millions/billions of vectors | Approximate — may miss the true nearest neighbor occasionally |

**L5 insight:** production vector search / RAG retrieval systems (FAISS, ScaNN, HNSW-based systems like pgvector or Milvus) exist precisely because exact KNN is infeasible at scale — this connects directly to the retrieval component of RAG systems.

---

## Distance Metric Choice

| Metric | Formula | Best for |
|---|---|---|
| Euclidean (L2) | `√Σ(x_i-y_i)²` | Continuous, similarly-scaled features |
| Manhattan (L1) | `Σ\|x_i-y_i\|` | High-dimensional or grid-like data, more robust to outliers |
| Cosine similarity | `(x·y)/(‖x‖‖y‖)` | Text embeddings, direction matters more than magnitude |

**Why cosine for embeddings?** Embedding magnitude often reflects irrelevant factors (e.g. document length in TF-IDF), while direction encodes semantic meaning — cosine similarity ignores magnitude entirely.

---

## 30-Second Explanation

KNN predicts a sample's class by finding the `K` nearest labeled training points and using majority vote. It is easy to understand and often strong as a baseline, but inference is expensive because each prediction compares against the full dataset, and its notion of "nearest" breaks down in high dimensions (curse of dimensionality). Production systems use KD-trees, ball trees, or approximate nearest-neighbor structures (FAISS, HNSW) to make this tractable at scale.
