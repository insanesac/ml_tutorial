# Document Summarization System

## Prompt

Design a system that summarizes long documents, meetings, videos, or collections of files.

## Clarifications

Ask:

```text
What content types: PDFs, docs, meetings, videos, emails?
Single document or multi-document summarization?
Do users need citations?
Should summaries be short, detailed, or action-item focused?
How long are the inputs?
How fresh/real-time does it need to be?
Who can access summaries?
```

## Metrics

### Product

```text
Summary usefulness
Time saved
User satisfaction
Summary edit rate
Task completion
Adoption rate
```

### ML

```text
Factual consistency
Coverage
Conciseness
Citation accuracy
Hallucination rate
Action item correctness
Speaker attribution accuracy
```

### System

```text
Latency
Throughput
Cost per summary
Availability
Processing backlog
Failure rate
```

## Architecture

```text
Input documents/audio/video
→ extraction/parsing/transcription
→ segmentation/chunking
→ map-stage summaries
→ reduce-stage global summary
→ citation/action-item extraction
→ output formatting
→ storage/search
```

## Ingestion

For each source:

```text
PDF/docs: parse text, headings, tables
Meeting audio/video: transcription + speaker diarization
Slides: OCR / layout extraction
Emails: thread reconstruction
```

## Chunking

For long inputs:

```text
split by section/time/topic
preserve headings/timestamps/speakers
store source spans for citation
```

## Summarization Strategies

### Short Inputs

```text
direct summarization with LLM
```

### Long Inputs

```text
map-reduce summarization:
chunk summaries → global summary
```

### Multi-Document

```text
retrieve relevant parts
cluster by topic
deduplicate
summarize across sources
highlight conflicts
```

## Output Types

```text
Executive summary
Bullet summary
Action items
Decisions made
Risks/blockers
Timeline
Topic-wise summary
```

## Citation and Traceability

Store:

```text
source document
page/section
timestamp
speaker
chunk ID
```

Good line:

> For factual summaries, I’d preserve source spans so users can trace each important claim back to the original document or timestamp.

## Evaluation

```text
Human-rated usefulness
Factual consistency
Coverage of key points
Conciseness
Citation accuracy
Action item correctness
Speaker attribution accuracy
```

## Monitoring

```text
summary generation latency
failure rate
cost
user edits
thumbs up/down
hallucination reports
transcription error rate
processing backlog
```

## Failure Modes

Top 5:

```text
Hallucinated summary
Misses important points
Over-compresses nuance
Wrong speaker/action attribution
Poor transcription/OCR causes bad summary
```

## Mitigations

```text
Source-grounded summaries
Citation spans
Chunk-level summaries
Human review for critical documents
Confidence scoring
Better ASR/OCR
```

## Tradeoffs

```text
Conciseness vs coverage
Latency/cost vs summary quality
Full context vs chunking loss
Automation vs review
Real-time vs accuracy
```

## Final Summary

> Summarization systems need strong parsing, segmentation, source traceability, and factual consistency checks. For long inputs, I’d use a hierarchical map-reduce approach and preserve citations to original spans.
