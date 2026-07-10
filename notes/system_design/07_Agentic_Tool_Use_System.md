# Agentic Tool-Use System

## Prompt

Design an LLM agent that can use tools to complete tasks, such as searching documents, calling APIs, creating tickets, or updating records.

## Clarifications

Ask:

```text
What tasks should the agent perform?
Which tools/APIs can it access?
Can it take irreversible actions?
Does it need human approval?
What user permissions apply?
What is the acceptable failure risk?
```

## Metrics

### Product

```text
Task completion rate
User satisfaction
Time saved
Human escalation rate
Correction rate
```

### ML

```text
Tool selection accuracy
Argument correctness
Plan success rate
Hallucination rate
Safety violation rate
```

### System

```text
Latency
Tool call success rate
Error rate
Cost per task
Availability
```

## Architecture

```text
User request
→ auth
→ intent/task planner
→ tool selection
→ permission/policy check
→ tool execution
→ observation
→ next step or final answer
→ audit log
```

## Tool Registry

Store for each tool:

```text
name
description
schema
required permissions
risk level
rate limits
allowed users
rollback behavior
```

## Planning

Approaches:

```text
single-step tool call
multi-step planner
ReAct-style loop
workflow graph for predictable tasks
```

Good line:

> For high-risk workflows, I’d prefer constrained workflows over fully open-ended agent planning.

## Safety and Permissioning

Before executing tools:

```text
validate schema
check user permissions
check policy
require confirmation for irreversible actions
log everything
```

Examples requiring confirmation:

```text
send email
refund payment
delete record
change permissions
submit production job
```

## Human-in-the-Loop

Use HITL when:

```text
low confidence
high-risk action
policy exception
sensitive data
irreversible action
```

## Evaluation

```text
Tool selection accuracy
Tool argument accuracy
Task success rate
Number of steps
Human intervention rate
Unsafe action attempts
```

## Monitoring

```text
tool call success/failure
latency per tool
invalid arguments
policy blocks
user confirmations
rollback events
cost
```

## Failure Modes

Top 5:

```text
Wrong tool selected
Wrong arguments passed
Unauthorized action
Infinite/long loop
Prompt injection manipulates tool use
```

## Mitigations

```text
Tool schemas
Policy engine
Permission checks
Step limits
Human confirmation
Prompt injection defense
Audit logs
```

## Tradeoffs

```text
Autonomy vs safety
Flexible agent vs deterministic workflow
More tool access vs risk
Human approval vs speed
Long planning vs latency/cost
```

## Final Summary

> Agent systems should not blindly trust the LLM. The LLM can plan and propose tool calls, but schemas, permissions, policy checks, step limits, and human approval should control execution.
