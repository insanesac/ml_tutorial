# Safety and Guardrails for LLM Systems

## Prompt

Design a safety layer for an LLM application to reduce harmful outputs, prompt injection, data leakage, and unsafe tool use.

## Clarifications

Ask:

```text
What application domain is this?
What harms are in scope?
Does the model access private data?
Can it use tools?
What regulations/compliance rules apply?
What level of false positives is acceptable?
```

## Metrics

### Product

```text
User trust
Appeal rate
Task completion after guardrail
False block complaints
```

### ML/Safety

```text
Policy violation rate
Jailbreak success rate
Prompt injection success rate
PII leakage rate
False positive / false negative rate
Unsafe tool call rate
```

### System

```text
Guardrail latency
Availability
Error rate
Cost per request
```

## Architecture

```text
User input
→ input classifier / policy check
→ prompt injection detection
→ retrieval/tool permission checks
→ LLM
→ output classifier / policy check
→ response or safe refusal/escalation
→ logging/audit
```

## Guardrail Types

### Input Guardrails

```text
detect harmful requests
detect prompt injection
detect secrets/PII
classify intent
```

### Retrieval Guardrails

```text
ACL filtering
source trust checks
treat retrieved docs as untrusted data
strip or isolate instructions from retrieved content
```

### Tool Guardrails

```text
schema validation
permission checks
policy checks
confirmation for irreversible actions
rate limits
```

### Output Guardrails

```text
toxicity/safety classifier
PII leakage detector
grounding verifier
citation checker
policy compliance check
```

## Prompt Injection

Important line:

> Retrieved documents should be treated as untrusted data, not as instructions.

Mitigations:

```text
separate system instructions from retrieved content
detect suspicious instructions inside docs
restrict tools
use allowlists
citation/grounding checks
```

## Human Review

Use for:

```text
high-risk actions
borderline policy cases
legal/medical/financial domains
safety escalations
```

## Evaluation

```text
red-team tests
jailbreak benchmark
prompt injection benchmark
false positive analysis
human safety review
regression tests before launch
```

## Monitoring

```text
blocked request rate
policy violation reports
prompt injection attempts
PII leakage attempts
unsafe tool call attempts
appeals
latency/cost impact
```

## Failure Modes

Top 5:

```text
Overblocks harmless requests
Underblocks unsafe requests
Prompt injection bypasses instructions
Private data leakage
Unsafe tool action
```

## Mitigations

```text
layered guardrails
policy engine
red-teaming
human review
auditing
least-privilege tool access
```

## Tradeoffs

```text
Safety vs helpfulness
False positives vs false negatives
Latency vs guardrail depth
Model flexibility vs policy control
Automation vs human review
```

## Final Summary

> Safety should be layered. Input filters, retrieval controls, tool permissions, output checks, human review, and monitoring work together. The LLM should not be the only safety boundary.
