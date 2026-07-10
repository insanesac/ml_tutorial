# Customer Support LLM Assistant

## Prompt

Design an LLM assistant for customer support that can answer customer questions, retrieve policy/product information, and escalate to humans when needed.

## Clarifications

Ask:

```text
Is this customer-facing or agent-assist?
Which channels: chat, email, voice?
What domains: billing, refunds, technical support?
Can it take actions, such as refunds or account changes?
What data can it access?
What are latency and availability requirements?
What risk level needs human approval?
```

## Metrics

### Product

```text
Deflection rate
First-contact resolution
Average handle time reduction
Customer satisfaction
Escalation rate
Agent productivity
Repeat contact rate
```

### ML

```text
Answer correctness
Groundedness
Policy compliance
Intent classification accuracy
Escalation accuracy
Hallucination rate
Citation/evidence accuracy
```

### System

```text
p95 latency
Availability
Error rate
Cost per conversation
Tool/API success rate
Timeout rate
```

## High-Level Architecture

```text
User message
→ safety/input guardrail
→ intent detection
→ auth/account context
→ retrieval from knowledge base
→ policy/rules engine
→ LLM response generation
→ output guardrail
→ tool execution if allowed
→ escalation if needed
```

## Knowledge Sources

```text
FAQ
Help center
Product docs
Refund/cancellation policies
Troubleshooting guides
Customer account data
Order/payment systems
Historical tickets
```

## Retrieval

Use RAG for policies and product docs.

```text
hybrid retrieval
metadata filtering by product/region/language
reranking
context construction
citations/evidence
```

## Tool Use

Possible tools:

```text
lookup order
check subscription
create ticket
refund request
reset password flow
schedule callback
```

For risky actions:

```text
human approval
policy engine
authorization checks
audit logs
```

Good line:

> I would separate answer generation from action execution. The LLM can propose actions, but policy and permission checks decide whether the action is allowed.

## Human Escalation

Escalate when:

```text
low confidence
sensitive issue
angry customer
payment/legal/medical/safety issue
policy exception
repeated failure
```

## Safety

```text
PII handling
prompt injection defense
policy compliance
toxicity control
jailbreak detection
safe escalation
```

## Evaluation

```text
Intent accuracy
Answer correctness
Policy compliance
Escalation precision/recall
Human review of sampled conversations
A/B testing against current support flow
```

## Monitoring

```text
CSAT
deflection rate
escalation rate
latency
tool failure rate
policy violation rate
hallucination reports
blocked responses
cost per conversation
```

## Failure Modes

Top 5:

```text
Wrong policy answer
Hallucinated troubleshooting step
Fails to escalate sensitive issue
Incorrect action/tool execution
Leaks PII or account data
```

## Mitigations

```text
Grounded RAG
Policy engine
Human-in-the-loop
Tool permission checks
Audit logs
Output guardrails
```

## Tradeoffs

```text
Automation vs safety
Deflection vs customer trust
Fast response vs verification
LLM flexibility vs deterministic policy rules
Cost vs quality
```

## Final Summary

> For support, I’d combine RAG, policy rules, tool execution, and human escalation. The LLM should help answer and summarize, but sensitive decisions and actions should go through deterministic checks and audit logs.
