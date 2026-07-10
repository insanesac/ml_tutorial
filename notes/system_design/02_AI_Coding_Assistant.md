# AI Coding Assistant for Internal Codebases

## Prompt

Design an AI assistant that helps developers understand and modify a large internal codebase.

Example questions:

```text
Where is authentication handled?
How do I add a new payment provider?
Explain this function.
Generate a patch for this bug.
```

## Clarifications

Ask:

```text
Is this for code search, explanation, code generation, or all of them?
Which languages and repositories should we support first?
Should it generate patches or only suggestions?
Do we need repo-level permissions?
What latency target is acceptable in IDE?
Should it run tests or static analysis?
```

## Metrics

### Product

```text
Developer task completion rate
Time saved per task
Suggestion acceptance rate
Code search success rate
Developer satisfaction
Reduction in onboarding time
```

### ML

```text
Retrieval Recall@K for relevant files/functions
Answer correctness
Patch correctness
Compilation/test pass rate
Hallucinated API rate
Citation accuracy: file path + line number
```

### System

```text
p95 latency
Index freshness after commit
Availability
Cost per request
IDE response latency
Error rate
```

## High-Level Architecture

### Offline Repo Indexing

```text
Git repositories
→ repo scanner
→ language detection
→ code parser
→ code chunking
→ metadata extraction
→ embedding generation
→ vector index + lexical index + symbol index
```

### Online Serving

```text
Developer query / selected code
→ auth
→ query understanding
→ retrieve relevant files/functions
→ rerank
→ build context with code snippets
→ LLM explanation or patch generation
→ optional validation
→ response with file/line citations
```

## Code Indexing Pipeline

## Language Parsing

Start simple, improve later.

### MVP

```text
detect language by extension
split by functions/classes using basic rules
store file path and line ranges
```

### Better Version

Use AST-based parsing.

```text
Tree-sitter or language-specific parser
functions
classes
methods
imports
call relationships
symbols
line numbers
```

Interview line:

> I’d avoid blindly splitting code by token count. I’d chunk around natural code units like functions, classes, methods, and modules.

## Comments and Cleaning

Do not remove all comments.

Keep:

```text
docstrings
meaningful comments
README files
tests
config files
examples
```

Remove or deprioritize:

```text
node_modules/
venv/
build/
dist/
target/
__pycache__/
minified files
generated files
large lock files
vendored dependencies
repeated license headers
binary files
```

Good line:

> I’d preserve comments that explain business logic, but filter noisy generated or vendored content.

## Metadata

Store:

```text
repo_name
branch / commit_id
file_path
language
function_name
class_name
line_start / line_end
imports
owner/team
last_modified
permissions
test file relation
```

## Indexes

```text
Vector index for semantic search
BM25 for exact code/token search
Symbol index for functions/classes
Metadata store
Document/code store
```

## Retrieval

```text
Authenticate developer
→ apply repo permissions
→ parse query intent
→ retrieve by vector + BM25 + symbol search
→ deduplicate
→ rerank
→ context construction
```

Query examples:

```text
"where is authentication handled" → semantic + symbol/file search
"AuthMiddleware" → symbol search
"payment provider" → semantic + keyword
```

## Context Construction

For code, include:

```text
relevant function/class
neighboring code
imports
file path
line numbers
related tests
callers/callees if available
```

Avoid dumping huge files into the prompt.

## Generation

Types:

```text
Explanation
Code search answer
Patch generation
Test generation
Refactoring suggestion
```

Prompt constraints:

```text
Use only retrieved code context.
Cite file paths and line numbers.
Do not invent APIs.
For code changes, produce minimal diff.
Mention uncertainty.
```

## Validation

For code generation, optionally run:

```text
syntax check
type check
unit tests
lint
security scan
```

For an interview, say:

> For code modifications, I’d prefer a validate-and-review loop: generate a minimal patch, run tests/static checks, and show the developer the diff rather than auto-committing.

## Evaluation

```text
Relevant file/function retrieval Recall@K
Answer correctness by human review
Patch applies cleanly
Unit tests pass
Build success rate
Suggestion acceptance rate
Hallucinated API rate
Security issue rate
```

## Monitoring

```text
usage by repo/language
latency
index freshness after commits
retrieval empty rate
suggestion acceptance
test pass rate
hallucinated API reports
security blocks
cost per request
```

## Failure Modes

Top 5:

```text
Retrieves wrong file/function
Hallucinates non-existent API
Generates insecure or breaking code
Uses stale code after repo changed
Leaks code across permission boundaries
```

## Mitigations

```text
Hybrid + symbol retrieval
File/line citations
Validation with tests/static analysis
Commit-based indexing
Repo permission filtering
Human review before changes
```

## Tradeoffs

```text
Larger context vs latency/cost
Patch automation vs safety
Fresh indexing vs compute cost
Semantic retrieval vs exact symbol search
Small fast model vs stronger coding model
```

## Final Summary

> A coding assistant is RAG over code, with code-specific parsing, symbol-aware chunking, file/line citations, and optional validation for generated patches.
