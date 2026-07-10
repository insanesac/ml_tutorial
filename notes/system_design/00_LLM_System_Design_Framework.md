# LLM System Design Framework

Use this spine for almost every ML/LLM system design interview.

## Mental Spine

```text
Clarify
→ Metrics
→ High-level architecture
→ Data / indexing pipeline
→ Retrieval / model pipeline
→ Serving
→ Evaluation
→ Monitoring
→ Failure modes
→ Tradeoffs
```

A useful acronym:

```text
C M A D R S E M F T
Clarify, Metrics, Architecture, Data, Retrieval/Model, Serving, Evaluation, Monitoring, Failure, Tradeoffs
```

## 1. Clarifications

Ask a small cluster of high-impact questions. Do not interrogate the interviewer with 15 questions.

Good opening:

> Before jumping into architecture, I’d like to clarify the product requirements and constraints because they affect model choice, retrieval, latency, and evaluation.

Common questions:

```text
Who are the users?
What are the top use cases?
What data sources are available?
Are there permissions / ACLs?
Do we need citations?
What is the latency target?
What scale are we serving?
Is freshness important?
What is the cost constraint?
```

## 2. Metrics

Split metrics into three buckets.

### Product / Business Metrics

```text
Task completion rate
User satisfaction
Retention / DAU / WAU
Query resolution rate
Time saved
Deflection rate
Citation click-through
```

### ML Quality Metrics

```text
Answer correctness
Groundedness
Hallucination rate
Citation accuracy
Recall@K
MRR
NDCG
Abstention accuracy
```

### System Metrics

```text
p50 / p95 / p99 latency
Availability
Error rate
Throughput / QPS
Cost per query
GPU utilization
Index freshness
Timeout rate
```

## 3. High-Level Architecture

Most LLM systems have at least one of these paths:

```text
Offline / async pipeline:
data → parsing → cleaning → chunking → embedding/training/indexing → store

Online serving pipeline:
user query → auth → retrieval/model → ranking/context → LLM → response
```

## 4. Data / Indexing Pipeline

Discuss:

```text
Data sources
Connectors
Parsing
Cleaning
Deduplication
Chunking
Metadata extraction
Embedding generation
Indexing
Versioning
Incremental updates
Deletes and permission changes
```

## 5. Retrieval / Model Pipeline

Depending on the problem:

```text
Hybrid retrieval
Reranking
Context construction
Prompt assembly
Fine-tuned model
Tool use
Agents
Recommendation ranking
Summarization pipeline
```

## 6. Serving

Mention:

```text
API gateway
Auth
Rate limiting
Caching
Model serving
Batching
Streaming
Fallbacks
Latency budget
Cost control
```

## 7. Evaluation

Always evaluate components separately.

```text
Retriever eval
Generator eval
End-to-end eval
Human eval
Online A/B testing
Regression test set
Red-team eval
```

## 8. Monitoring

Track:

```text
Product usage
System health
ML quality
Safety/security
Data freshness
Cost
```

## 9. Failure Modes

Failure modes are simply:

> Ways the system can break, and how you reduce damage.

Mention top 3-5 only.

## 10. Tradeoffs

Common LLM tradeoffs:

```text
Quality vs latency
Quality vs cost
Recall vs precision
More context vs more noise
Bigger model vs faster model
Freshness vs indexing cost
Security vs UX
Automation vs human review
```

## 30-Second Template

> I’ll start by clarifying the requirements, then define success metrics. After that I’ll propose a high-level architecture, go deeper into the data and model pipeline, then cover serving, evaluation, monitoring, failure modes, and tradeoffs.
