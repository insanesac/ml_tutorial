# Enterprise RAG System for Internal Documents

## Prompt

Design a system where employees can ask natural-language questions over internal company documents and receive accurate, citation-backed answers.

## Clarifications

Ask:

```text
How many users and queries per day?
What sources: Drive, PDFs, wiki, Slack, email, code docs?
Are documents permissioned?
Do answers need citations?
What is the latency target?
How fresh must the index be?
Should the system abstain when evidence is weak?
```

## Metrics

### Product

```text
Task completion rate
User satisfaction / thumbs-up rate
Query resolution rate
Citation click-through rate
Reduction in internal support tickets
DAU / WAU
```

### ML

```text
Retrieval: Recall@K, MRR, NDCG, Precision@K
Generation: answer correctness, groundedness, citation accuracy, hallucination rate
Abstention accuracy
```

### System

```text
p95 latency
Availability
Error rate
Cost per query
Index freshness lag
Permission leakage rate
```

## High-Level Architecture

Split into two pipelines.

### Offline / Async Indexing

```text
Document sources
→ connectors
→ parsing / extraction
→ cleaning / deduplication
→ chunking
→ metadata + ACL extraction
→ embedding generation
→ vector index + BM25 index + metadata store
```

### Online Query Serving

```text
User query
→ authentication
→ query processing / optional rewrite
→ hybrid retrieval
→ ACL filtering
→ reranking
→ context construction
→ prompt assembly
→ LLM generation
→ answer with citations
```

## Indexing Pipeline

### Connectors

Sources:

```text
Google Drive
PDFs
Internal wiki
Slack knowledge channels
Email
Design docs
Code docs
```

Each connector should collect:

```text
content
title
owner
source
created_at
updated_at
document permissions
version
```

### Parsing

Use source-specific parsing.

```text
PDFs: layout-aware parsing, tables, page numbers
Wiki/docs: headings, sections
Slack: threads, channel metadata
Code docs: path, repo, file metadata
```

### Cleaning

Remove:

```text
boilerplate
empty sections
duplicate headers/footers
navigation text
duplicate documents
old generated copies
```

### Chunking

Prefer semantic chunking.

```text
Split by sections/headings
Preserve tables/code blocks
Use chunk overlap if needed
Store parent section relationship
```

Typical starting point:

```text
300-800 tokens per chunk
50-100 token overlap
```

### Metadata

Store:

```text
document_id
chunk_id
source
title
owner
department
document_type
created_at
updated_at
version
ACL / permissions
page / section / URL
```

### ACL

Important line:

> I would enforce ACLs during retrieval and again before context construction so unauthorized chunks never reach the LLM.

### Indexes

Store:

```text
Vector index for semantic search
BM25 keyword index for exact matching
Metadata store for filters and citations
Document store for original text
```

Why BM25 matters:

```text
Enterprise queries often contain acronyms, policy names, ticket IDs, project names, and exact terms.
```

## Retrieval and Ranking

```text
Authenticate user
→ get user identity, team, role, permission groups
→ process query
→ hybrid retrieval
→ ACL-aware filtering
→ candidate merge + dedup
→ reranking
→ select top chunks
```

### Query Processing

Start simple:

```text
normalize query
possibly rewrite query
later add multi-query or query expansion if recall is poor
```

### Hybrid Retrieval

```text
Vector search: semantic meaning
BM25: exact terms and acronyms
```

### Reranking

Use:

```text
cross-encoder reranker
LLM-based reranker for smaller candidate set
business rules / recency boost if needed
```

Key line:

> First-stage retrieval optimizes recall, while reranking improves precision before spending LLM tokens.

## Context Construction

After reranking:

```text
deduplicate chunks
enforce ACL again
select top useful chunks
include parent/neighbor context if needed
fit into token budget
preserve citation IDs
build final prompt
```

Do not blindly pass all chunks.

### Prompt

```text
System:
Answer only using the provided context.
If the answer is not supported, say you don't know.
Cite sources for factual claims.

Context:
[1] Document title, section, URL/page: ...
[2] Document title, section, URL/page: ...

User:
<question>
```

## Evaluation

### Retrieval Evaluation

```text
Golden query set
Relevant document labels
Recall@K
MRR
NDCG
```

### Generation Evaluation

```text
Answer correctness
Groundedness
Citation accuracy
Hallucination rate
Abstention accuracy
```

### Human Evaluation

```text
Sampled manual review
Thumbs up/down
Task completion
Citation click-through
```

## Monitoring

```text
DAU / query volume
User satisfaction
p95 latency
Retrieval latency
Reranker latency
LLM generation latency
Cost per query
Empty retrieval rate
Groundedness reports
Citation accuracy samples
Prompt injection attempts
Permission leakage
Index freshness lag
Failed ingestion jobs
ACL update propagation
```

## Failure Modes

Mention top 4:

```text
Retrieval misses the correct document
LLM hallucinates unsupported answer
Permission leakage
Stale index / outdated permissions
```

### Mitigations

```text
Hybrid retrieval, reranking, better chunking
Grounded prompts, citations, abstention
ACL pre-filter + second ACL check
Incremental indexing, versioning, freshness monitoring
```

## Tradeoffs

```text
Quality vs latency
Recall vs precision
More context vs more noise/cost
Reranker quality vs latency
Freshness vs indexing cost
Strict permissions vs retrieval complexity
```

## Final Summary

> I’d design this as an offline indexing pipeline plus an online RAG serving pipeline. The key concerns are retrieval quality, grounded answers with citations, strict ACL enforcement, and freshness. I’d start simple with hybrid retrieval and reranking, then improve using query expansion, better chunking, and context compression based on evaluation.
