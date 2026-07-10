# Personalized LLM Assistant

## Prompt

Design a personalized assistant that remembers user preferences, adapts responses, and helps with recurring tasks.

## Clarifications

Ask:

```text
What kind of personalization is needed?
What memories can be stored?
Can users edit/delete memory?
How sensitive is the data?
Is this single-user or enterprise?
What tasks should it perform?
```

## Metrics

### Product

```text
User retention
Task completion
Personalization satisfaction
Reduction in repeated instructions
User trust
Memory edit/delete rate
```

### ML

```text
Memory retrieval precision
Memory retrieval recall
Personalization relevance
Wrong-memory usage rate
Privacy violation rate
```

### System

```text
Latency
Availability
Memory freshness
Cost per interaction
```

## Architecture

```text
User message
→ auth
→ memory retrieval
→ context builder
→ LLM response
→ memory candidate extraction
→ user consent/policy filter
→ memory store update
```

## Memory Types

```text
explicit preferences
stable facts
task history
project context
writing style preferences
tool/workflow preferences
```

Avoid storing:

```text
sensitive attributes unless explicitly requested
short-lived facts
random trivial details
unverified assumptions
```

## Memory Store

Could include:

```text
structured profile store
embedding-based memory search
conversation summaries
task/project records
```

Metadata:

```text
created_at
updated_at
source
confidence
sensitivity level
user-editable flag
```

## Retrieval

```text
retrieve only relevant memories
rank by relevance and freshness
avoid over-personalization
do not inject unrelated private info
```

Good line:

> Personalization should be helpful but not creepy. I’d only retrieve memories relevant to the current task.

## Privacy Controls

```text
user can view memory
edit memory
delete memory
disable memory
sensitive data filters
consent for important memory
audit logs
```

## Evaluation

```text
Does retrieved memory improve answer quality?
Was memory relevant?
Was any wrong memory used?
Human review of personalization examples
A/B test retention and satisfaction
```

## Monitoring

```text
memory retrieval rate
wrong-memory reports
delete/edit requests
privacy complaints
latency
cost
```

## Failure Modes

Top 5:

```text
Uses irrelevant memory
Uses outdated memory
Stores sensitive data incorrectly
Infers personal facts without consent
Memory leak across users
```

## Mitigations

```text
Relevance filtering
Freshness/confidence scoring
User controls
Sensitive data policies
Strict user isolation
```

## Tradeoffs

```text
Personalization vs privacy
Memory recall vs wrong-memory risk
Automation vs user consent
Freshness vs stability
Helpful context vs creepiness
```

## Final Summary

> A personalized assistant needs relevant memory retrieval, careful memory writing, user controls, privacy filters, and strong isolation. The hard part is not storing everything, but storing and retrieving only what is useful and appropriate.
