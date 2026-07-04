# Production ML: Data Pipelines

## Overview

A Data Pipeline is the end-to-end system responsible for collecting, validating, transforming, storing, and serving data for machine learning.

Unlike traditional software, ML systems continuously depend on data quality. **Poor data almost always leads to poor models.**

## End-to-End Pipeline

```
Raw Data
  ↓
Data Ingestion
  ↓
Validation
  ↓
Cleaning
  ↓
Feature Engineering
  ↓
Feature Store
  ↓
Training Dataset
  ↓
Model Training
  ↓
Evaluation
  ↓
Model Registry
  ↓
Deployment
  ↓
Monitoring
  ↓
Data Drift Detection
  ↓
Retraining
```

---

## 1. Data Collection

### Sources

Databases, Logs, Sensors, User Events, APIs, Documents, Images, Videos

### Goals

- Reliable
- Complete
- Representative

---

## 2. Data Validation

### Checks

| Check | Example |
|---|---|
| Missing values | Null fields |
| Invalid schema | Wrong column types |
| Duplicate records | Same row twice |
| Corrupted files | Truncated data |
| Incorrect data types | String instead of int |
| Range violations | Age = -5 → Reject |

---

## 3. Data Cleaning

- Remove duplicates
- Fill missing values
- Normalize formats
- Handle outliers
- Remove corrupted samples

---

## 4. Feature Engineering

Convert raw data into model features:

| Data Type | Transformations |
|---|---|
| Images | Resize, normalize, augment |
| Text | Tokenization, embeddings |
| Tabular | Scaling, encoding, aggregation |

---

## 5. Feature Store

Central repository for reusable features.

### Benefits

- Training and inference consistency (same features, same computation)
- Feature reuse across teams
- Versioning
- Reduced duplication

---

## 6. Model Training

Train using: Feature Store + Labels + Hyperparameters → Model weights

---

## 7. Model Evaluation

### Offline Metrics

| Domain | Metrics |
|---|---|
| Classification | Accuracy, Precision, Recall, F1, AUC |
| Regression | RMSE, MAE |
| LLMs | BLEU, ROUGE, Perplexity, Groundedness, Hallucination Rate |

---

## 8. Model Registry

Stores: model versions, metadata, metrics, training configuration, dataset version

**Purpose:** Enable reproducibility and rollback.

---

## 9. Deployment

| Strategy | Description |
|---|---|
| Batch Inference | Pre-compute predictions offline |
| Online Inference | Real-time serving |
| Shadow Deployment | New model runs in parallel, no user impact |
| Canary Deployment | Gradual rollout to subset of traffic |
| Blue-Green Deployment | Instant switch between two environments |

---

## 10. Monitoring

| Category | Metrics |
|---|---|
| Model Metrics | Latency, throughput, error rate |
| Prediction Metrics | Accuracy, confidence, drift |
| Business Metrics | CTR, conversion, user satisfaction |

---

## 11. Data Drift

Production data changes over time.

```
Training: Mostly English → Production: Mostly Hindi → Performance drops
```

### Types

| Type | What Changes |
|---|---|
| Data Drift | Input distribution changes (P(X)) |
| Concept Drift | Relationship between input and output changes (P(Y\|X)) |
| Label Drift | Output distribution changes (P(Y)) |

### Detecting Drift Statistically

| Method | How it works | Best for |
|---|---|---|
| **Population Stability Index (PSI)** | Bins feature values, compares bin proportions between training and production | Tabular features, quick automated alerting |
| **Kolmogorov-Smirnov (KS) test** | Compares two empirical distributions, tests if they're statistically different | Continuous numerical features |
| **Kullback-Leibler (KL) divergence** | Measures how one distribution diverges from another (see `00_math/probability_statistics`) | Categorical distributions, embedding distributions |
| **Embedding distance monitoring** | Track average distance between production and training embeddings over time | Unstructured data (text, images) where raw feature drift is hard to define |

**Rule of thumb:** `PSI < 0.1` → no significant drift; `0.1–0.25` → moderate, investigate; `> 0.25` → significant drift, likely needs retraining.

---

## 12. Retraining

### Triggers

- Scheduled retraining
- Data drift detected
- Performance degradation
- New data availability

### Retraining Strategies

| Strategy | Description | Tradeoff |
|---|---|---|
| **Full retrain** | Train from scratch on all available data | Most accurate, most expensive |
| **Incremental / continual learning** | Update existing model with only new data | Cheap, but risks catastrophic forgetting |
| **Scheduled retrain** | Fixed cadence (daily/weekly) regardless of drift signals | Simple, but wasteful if nothing changed, or too slow if drift is sudden |
| **Trigger-based retrain** | Retrain only when drift/performance metrics cross a threshold | Efficient, but requires reliable monitoring infrastructure |

**L5 insight:** for LLMs specifically, "retraining" often means fine-tuning (SFT/DPO) on new data rather than full pretraining from scratch — full retraining a foundation model is rarely triggered by routine drift, given the cost; RAG (retrieving fresh data at inference time) is frequently a cheaper alternative to retraining for keeping an LLM's knowledge current.

---

## L5 Interview Q&A

**Q: How would you detect that an LLM's RAG retrieval corpus has gone stale?**
A: Monitor retrieval relevance metrics (e.g. average retrieval score, click-through/thumbs-up rate on retrieved documents) over time; a sustained drop signals the corpus or embeddings no longer match the distribution of incoming queries. Combine with explicit content freshness metadata (last-updated timestamps) to flag stale documents directly.

**Q: Why is training/serving skew a common production bug, and how do you prevent it?**
A: Training/serving skew happens when the feature computation logic differs between the offline training pipeline and the online serving pipeline (e.g. a subtly different tokenizer version, or a feature computed with a different time window). The standard fix is a **feature store** — a single source of truth for feature computation logic shared by both training and serving, so the exact same code path produces features in both places.

**Q: What's the difference between data drift and concept drift, and why does the fix differ?**
A: Data drift is a change in the input distribution `P(X)` — e.g. more mobile users than before — but the relationship between inputs and the correct output stays the same, so a model retrained on fresh data (same labeling logic) fixes it. Concept drift is a change in `P(Y|X)` itself — e.g. what counts as "spam" changes over time — meaning even fresh data with old labeling assumptions won't fix it; you need updated labels reflecting the new relationship, not just updated inputs.

**Q: How would you design canary deployment for an LLM serving update?**
A: Route a small percentage (e.g. 1-5%) of production traffic to the new model version, monitor latency, error rate, and quality proxies (thumbs up/down, escalation rate to human support) against the existing baseline over a fixed window, then gradually ramp traffic if metrics hold steady, with an automatic rollback trigger if key metrics regress beyond a threshold.

---

## Interview Summary

A production ML pipeline manages the complete lifecycle of data and models: ingestion, validation, feature engineering, training, evaluation, deployment, monitoring, drift detection, and retraining. Feature stores prevent training/serving skew by sharing feature logic across both paths, statistical tests (PSI, KS, KL divergence) provide quantitative drift detection, and retraining strategy should match the actual drift pattern — data drift needs fresh data, concept drift needs fresh labels. The objective throughout is reliable, reproducible, and continuously improving ML systems.
