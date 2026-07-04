# ML/LLM Coding Patterns — Retrieval, Ranking & Context

Most LLM-focused coding interviews test data processing, retrieval, ranking, evaluation, context management, and vector operations — not transformer implementation.

---

## Cosine Similarity

**Keywords:** `embeddings`, `similarity`, `semantic search`, `retrieval`, `nearest neighbor`

```text
dot(A, B)
---------
|A| * |B|
```

```python
import math

def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)
```

Complexity: O(D) where D = embedding dimension

---

## Dot Product

Fast retrieval scoring (when vectors are already normalized).

```python
def dot_product(a, b):
    return sum(x * y for x, y in zip(a, b))
```

Complexity: O(D)

---

## Euclidean Distance

```python
import math

def euclidean_distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
```

Complexity: O(D)

---

## Top-K Retrieval

**Pattern:** Similarity + Heap

```python
import heapq

def top_k_retrieval(query_embedding, docs, k):
    heap = []
    for doc_id, embedding in docs.items():
        score = cosine_similarity(query_embedding, embedding)
        heapq.heappush(heap, (score, doc_id))
        if len(heap) > k:
            heapq.heappop(heap)
    return sorted(heap, reverse=True)
```

Complexity: O(ND + N log K) — similarity computation + heap maintenance

---

## Chunking

**Keywords:** `context window`, `token limit`, `split documents`

### Fixed Chunk Size

```python
def chunk_text(words, chunk_size):
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunks.append(words[i:i + chunk_size])
    return chunks
```

### Sliding Window Chunking (with overlap)

```python
start = 0
while start < len(tokens):
    end = start + chunk_size
    chunk = tokens[start:end]
    chunks.append(chunk)
    start += chunk_size - overlap
```

**Edge case:** `overlap >= chunk_size` → infinite loop

Complexity: O(N)

---

## Context Window Management

**Problem:** Keep newest messages under token budget.

**Pattern:** Greedy reverse traversal

```python
total_tokens = 0
selected = []

for msg in reversed(messages):
    if total_tokens + msg.tokens > token_limit:
        break
    selected.append(msg)
    total_tokens += msg.tokens

selected.reverse()
```

Complexity: O(N)

---

## Deduplication

### Exact Duplicate

```python
seen = set()
result = []
for chunk in chunks:
    if chunk not in seen:
        seen.add(chunk)
        result.append(chunk)
```

### Near-Duplicate Detection

```python
if cosine_similarity(emb1, emb2) > 0.95:
    # treat as duplicate
```

Complexity: O(N) for exact, O(N²D) for near-duplicate pairwise

---

## Retrieval Metrics

### Precision

```text
TP / (TP + FP)
```

### Recall

```text
TP / (TP + FN)
```

### F1

```text
2PR / (P + R)
```

### Recall@K

```text
Relevant Retrieved in top K / Total Relevant
```

```python
def recall_at_k(ranked, relevant, k):
    top_k = set(ranked[:k])
    return len(top_k & relevant) / len(relevant)
```

### MRR (Mean Reciprocal Rank)

```text
1 / rank of first relevant document
```

```python
def reciprocal_rank(ranked_docs, relevant_docs):
    for rank, doc in enumerate(ranked_docs, start=1):
        if doc in relevant_docs:
            return 1 / rank
    return 0
```

### NDCG (Normalized Discounted Cumulative Gain)

Measures ranking quality with graded relevance (not just binary relevant/not-relevant), rewarding relevant docs appearing early:

```text
DCG@K = Σ (relevance_i / log2(i + 1))     for i = 1..K
NDCG@K = DCG@K / IDCG@K                    (IDCG = DCG of the ideal/perfect ranking)
```

```python
import math

def dcg_at_k(relevances, k):
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances[:k]))

def ndcg_at_k(relevances, k):
    dcg = dcg_at_k(relevances, k)
    ideal = dcg_at_k(sorted(relevances, reverse=True), k)
    return dcg / ideal if ideal > 0 else 0
```

**Why divide by `log2(i+1)`?** Position discount — a relevant doc at rank 1 is worth more than the same doc at rank 10. **Why normalize by IDCG?** Makes scores comparable across queries with different numbers of relevant documents — without it, a query with more relevant docs would trivially score higher.

---

## BM25 — Keyword-Based Retrieval

Before/alongside dense embeddings, **BM25** is the standard sparse (keyword) retrieval scoring function — critical for hybrid search interview questions.

```text
BM25(D, Q) = Σ IDF(q_i) · [f(q_i, D) · (k1+1)] / [f(q_i, D) + k1 · (1 - b + b · |D|/avgdl)]
```

- `f(q_i, D)` — how many times query term `q_i` appears in document `D`
- `IDF(q_i)` — inverse document frequency (rare terms score higher)
- `|D| / avgdl` — length normalization (penalizes long documents that match by sheer volume)
- `k1, b` — tuning constants (typically `k1≈1.5`, `b≈0.75`)

**Simplified interview-level intuition:** term frequency (with diminishing returns via `k1`) × inverse document frequency (rare terms matter more) × length normalization.

### Hybrid Search: BM25 + Dense Embeddings

```python
def hybrid_score(bm25_score, dense_score, alpha=0.5):
    # Both scores should be normalized to comparable ranges first
    return alpha * dense_score + (1 - alpha) * bm25_score
```

**Why combine both?** Dense embeddings capture semantic similarity ("car" ≈ "automobile") but can miss exact keyword matches (product codes, names, acronyms) that BM25 catches precisely. Production RAG systems (e.g. using Elasticsearch + a vector DB, or `weaviate`/`qdrant` hybrid modes) commonly blend both signals — this is a very common L5 RAG system design question.

---

## Reranking

**Pattern:** Score → Sort → Return Top K

```python
scores = []
for doc in docs:
    score = cosine_similarity(query_embedding, doc.embedding)
    scores.append((score, doc))
scores.sort(reverse=True)
```

---

## Pattern Flow Summary

| Problem | Pattern |
|---|---|
| Semantic search | Embedding → Similarity → Top K (Heap) |
| Keyword search | BM25 (term frequency × inverse document frequency × length norm) |
| RAG retrieval | Query → Embed → Similarity (+ BM25 hybrid) → Top K → Rerank → Context |
| Context management | Reverse traversal + token budget |
| Chunking | Sliding window with overlap |
| Deduplication | Set (exact) / Similarity threshold (near-dup) |
| Ranking evaluation | Recall@K, MRR, NDCG |

---

## Last-Minute Checklist

Can I implement:
- [x] Cosine Similarity
- [x] Dot Product
- [x] Top K Retrieval (with heap)
- [x] Chunking (fixed + sliding window)
- [x] Context Truncation
- [x] Precision / Recall / F1
- [x] Recall@K
- [x] MRR
- [x] NDCG
- [x] BM25 scoring (conceptual formula, hybrid combination)

If yes, you can handle a large fraction of LLM-focused ML coding interviews.
