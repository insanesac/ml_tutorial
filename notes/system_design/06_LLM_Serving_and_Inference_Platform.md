# LLM Serving and Inference Platform

## Prompt

Design a platform to serve LLMs efficiently for multiple applications.

## Clarifications

Ask:

```text
What models are served: small, large, open-source, hosted APIs?
Expected QPS and latency targets?
Chat, completion, embedding, reranking, or all?
Do we need streaming?
Do we need multi-tenancy?
What cost budget?
Any privacy/compliance constraints?
```

## Metrics

### Product

```text
App developer adoption
Request success rate
User-perceived latency
SLA compliance
```

### ML

```text
Output quality by app
Regression rate after model changes
Safety violation rate
```

### System

```text
p50/p95/p99 latency
Throughput
GPU utilization
Tokens/sec
Queue time
Time to first token
Cost per 1K tokens
Error/timeout rate
Availability
```

## Architecture

```text
API Gateway
→ auth/rate limiting
→ request router
→ prompt/model config
→ scheduler/batcher
→ model workers
→ streaming response
→ logging/monitoring
```

## Serving Techniques

### KV Cache

Reuses attention keys/values during autoregressive decoding.

Good line:

> KV cache reduces repeated computation during generation and improves per-token latency.

### Continuous Batching

Dynamic batching for LLM generation.

```text
new requests can join while old requests are still generating
finished requests leave the batch
```

Good line:

> Continuous batching improves GPU utilization under mixed request lengths.

### Streaming

Send tokens as generated.

```text
improves perceived latency
does not necessarily reduce total compute
```

### Quantization

```text
INT8 / INT4
lower memory and cost
possible quality tradeoff
```

### Model Routing

```text
small model for easy requests
large model for complex requests
fallback model if primary fails
```

## Multi-Tenancy

```text
per-app quotas
rate limits
priority queues
model configs
isolation
cost attribution
```

## Caching

```text
prompt cache
embedding cache
semantic cache
response cache for deterministic requests
```

Be careful with personalized/permissioned responses.

## Evaluation

```text
load testing
latency benchmarks
quality regression tests
safety tests
cost benchmarks
canary deployments
```

## Monitoring

```text
tokens/sec
GPU memory
GPU utilization
queue length
time to first token
total latency
cost per request
OOM errors
timeout rate
model-specific error rate
```

## Failure Modes

Top 5:

```text
Latency spikes due to queueing
GPU OOM
Model server crashes
Cost explosion
Quality regression after model/version change
```

## Mitigations

```text
autoscaling
admission control
rate limiting
fallback models
request timeouts
batch size tuning
canary deployments
```

## Tradeoffs

```text
Throughput vs latency
Large model quality vs cost
Quantization vs quality
Batching efficiency vs time-to-first-token
Caching vs freshness/privacy
```

## Final Summary

> LLM serving is about balancing latency, throughput, cost, and quality. I’d use routing, batching, KV cache, streaming, quantization, caching, and strong monitoring to serve multiple applications reliably.
