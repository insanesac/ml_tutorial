# Beam Search

## Motivation

Greedy decoding always chooses the highest probability token at every step. This local decision may produce a **globally suboptimal** sequence.

Beam Search explores multiple candidate sequences simultaneously.

## Greedy Decoding

```
Step 1: Choose Best Token → Step 2: Choose Best Token → Final Sequence
```

- Fast
- May miss better overall sequences

## Beam Search

Maintain **K** best partial sequences (beam width).

```
Beam Width = 3

Start
  ↓
Candidate A | Candidate B | Candidate C
  ↓ Expand all
  ↓ Keep Best 3
  ↓ Expand Again
  ↓ Repeat
```

## Beam Score

Each sequence accumulates log probabilities:

```
Score = log(p₁) + log(p₂) + ... + log(pₙ)
```

Highest score wins.

## Length Normalization

Longer sequences naturally receive lower log probabilities. Normalize scores by sequence length to avoid bias toward shorter outputs.

## Complexity

| | Complexity |
|---|---|
| Greedy | O(V) |
| Beam Search | O(K × V) |

Where V = vocabulary size, K = beam width

## Advantages

- Better global sequences
- Improved translation quality
- Better summarization

## Disadvantages

- Slower
- Higher memory
- Less diverse outputs
- Still approximate

## Why Modern Chat LLMs Rarely Use Beam Search

Beam Search tends to produce:
- Generic responses
- Less creativity

Modern chat models prefer **temperature sampling**, **top-k**, **top-p** for more natural conversations.

Beam Search remains common in:
- Machine Translation
- Speech Recognition
- OCR
- Sequence Generation

## Why Beam Search Is Still Approximate

Beam Search does **not** guarantee the globally optimal sequence — it's a pruned search, not exhaustive search. At each step it keeps only the top `K` partial sequences, so a sequence that starts with a locally weak prefix but leads to a globally strong continuation can be pruned away before that continuation is ever explored.

**Exhaustive search would be `O(V^N)`** (every possible sequence) — completely infeasible. Beam Search trades optimality for tractability.

---

## Diverse Beam Search

### The Problem: Beam Collapse

Standard beam search often produces `K` nearly-identical sequences that differ by only one or two words, because the highest-probability continuations tend to cluster together — defeating the purpose of exploring diverse hypotheses.

### The Fix

Partition the `K` beams into groups and add a dissimilarity penalty between groups, forcing later groups to diverge from earlier ones:

```
Score = log P(sequence) - λ · similarity(sequence, other_group_sequences)
```

This trades some per-sequence quality for meaningfully different candidate outputs — useful in applications like caption generation or search-result diversification, where you genuinely want distinct alternatives, not near-duplicates.

---

## Combining Beam Search with Sampling

Pure beam search is deterministic and tends toward generic, "safe" text. Hybrid strategies exist:

| Strategy | Idea |
|---|---|
| Stochastic beam search | Sample from the top-K beams instead of always taking the argmax |
| Beam search + top-p filtering | Restrict each expansion step to the nucleus before scoring beams |

**L5 insight:** the fundamental tension is search breadth (beam width) vs. output diversity — wider beams find higher-likelihood sequences, but likelihood and human-perceived quality diverge for open-ended generation (this is precisely why chat models moved to sampling-based decoding, see below).

---

## Why Modern Chat LLMs Rarely Use Beam Search (Deeper Reason)

Beam search directly maximizes sequence *likelihood*. But for open-ended generation, the highest-likelihood sequence is often bland or repetitive — real human text is not the argmax of a language model's distribution, it has natural variance. This is the core reason chat-oriented LLMs prefer temperature/top-k/top-p sampling: they aim to match the *distribution* of plausible human text, not maximize a single sequence's probability.

**Where beam search still wins:** tasks with a single "correct" target and a well-calibrated likelihood, like machine translation or speech-to-text, where you genuinely want the single best hypothesis, not diverse plausible ones.

---

## L5 Interview Q&A

**Q: Why doesn't increasing beam width always improve output quality?**
A: Larger beam width finds sequences with strictly higher (or equal) log-likelihood, but for open-ended generation this often means *more* generic, repetitive text — empirically, translation quality first improves then can degrade with very large beams, because likelihood-maximization and human quality judgments diverge at the extremes.

**Q: How would you implement length normalization and why is it necessary?**
A: Each additional token multiplies the sequence probability by a value `< 1` (since it's a valid probability), so raw log-likelihood sums are biased toward shorter sequences. Length normalization divides the score by sequence length (often length^α for a tunable α) so sequences of different lengths can be fairly compared.

**Q: When would you choose beam search over sampling for an LLM application?**
A: Anytime there's a well-defined "correct" or "best" output and the loss the model was trained on aligns with sequence likelihood — machine translation, ASR transcription, code translation. Avoid it for creative, open-ended, or conversational generation where diversity and naturalness matter more than raw likelihood.

---

## Interview Summary

Beam Search is a decoding algorithm that maintains multiple candidate sequences during generation instead of greedily selecting the highest probability token at each step. By exploring several hypotheses simultaneously, it often produces better overall sequences at the cost of increased computation — but it remains a pruned, approximate search, and for open-ended generation its likelihood-maximizing objective actively works against producing natural, diverse text, which is why sampling-based decoding dominates modern chat LLMs.
