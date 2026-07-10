# LLM Evaluation and Monitoring Platform

## Prompt

Design a platform to evaluate and monitor LLM applications before and after deployment.

## Clarifications

Ask:

```text
What LLM apps are being evaluated?
Offline eval only or production monitoring too?
What risks matter most: hallucination, safety, latency, cost?
Do we have golden datasets?
Do humans review outputs?
How often do models/prompts change?
```

## Metrics

### Product

```text
Regression detection rate
Deployment confidence
Time to evaluate new prompt/model
Reduction in incidents
Developer adoption
```

### ML

```text
Answer correctness
Groundedness
Hallucination rate
Safety violation rate
Toxicity
Bias/fairness metrics where relevant
Citation accuracy
Tool-use correctness
```

### System

```text
Eval job latency
Throughput
Cost per eval
Dashboard availability
Alerting delay
```

## Architecture

```text
Prompt/model/app registry
→ test dataset store
→ evaluation runner
→ LLM judge / rule-based checks / human review
→ metrics aggregator
→ dashboard
→ alerting/regression gates
```

## Components

### Dataset Store

```text
golden questions
expected answers
rubrics
retrieved context
metadata
safety/red-team prompts
production samples
```

### Evaluation Runner

Runs evaluations across:

```text
model versions
prompt versions
retrieval configs
temperature/settings
tool configs
```

### Evaluators

```text
Exact match / unit tests
Embedding similarity
LLM-as-judge
Rule-based safety checks
Citation verifier
Human review
```

Important line:

> I wouldn’t rely only on LLM-as-judge for high-risk evaluations. I’d combine automatic metrics, rule checks, and sampled human review.

## Online Monitoring

Track production:

```text
latency
cost
error rate
user feedback
hallucination reports
safety blocks
prompt injection attempts
retrieval empty rate
model/version performance
```

## Regression Gates

Before deploy:

```text
must not reduce correctness below threshold
must not increase safety violations
must meet latency/cost budget
must pass golden test suite
```

## Evaluation Types

```text
Offline golden set eval
A/B testing
Canary deployment
Shadow testing
Red-team testing
Human review
```

## Failure Modes

Top 5:

```text
Eval set becomes stale
LLM judge is biased or inconsistent
Metrics don’t match user experience
Production distribution shifts
Regressions slip through because tests are too narrow
```

## Mitigations

```text
Refresh datasets from production
Use multiple judges/checks
Human calibration
Segment metrics by use case
Canary deploys
Alerting
```

## Tradeoffs

```text
Eval depth vs cost
Automated eval vs human accuracy
Fast deployment vs safety
Broad test coverage vs maintenance effort
LLM judge flexibility vs reliability
```

## Final Summary

> An LLM eval platform should combine golden datasets, automated checks, LLM judges, human review, dashboards, and deployment gates. The goal is to catch quality and safety regressions before they hit users, and detect drift after deployment.
