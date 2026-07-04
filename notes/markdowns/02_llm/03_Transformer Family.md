# Transformer Family: Encoder, Decoder, BERT, GPT, T5

## Original Transformer

The original Transformer was built for machine translation:

```
English sentence → Encoder → Encoder representations → Decoder (cross-attention) → French sentence
```

---

## Encoder

**Purpose:** Read → Understand → Represent

- Uses **bidirectional self-attention** — every token can attend to every other token
- Used when we want **understanding**
- Examples: classification, NER, question answering, embeddings, retrieval

---

## Decoder

**Purpose:** Generate one token at a time

- Uses **masked self-attention** — each token can only attend to previous tokens
- Used when we want **generation**

---

## Cross Attention

Cross attention connects the decoder to the encoder:

```
Q = Decoder
K = Encoder
V = Encoder
```

Without cross-attention, the decoder has no access to the input sentence. It may generate fluent text, but it cannot translate or answer based on the source input.

---

## BERT (Encoder-only)

```
Input → Encoder (bidirectional self-attention) → Contextual representations
```

**Best for:** understanding

**Training:** Masked Language Modeling (MLM) — predict masked tokens using left and right context

**Cannot** naturally autoregressively generate text because it depends on future context.

---

## GPT (Decoder-only)

```
Prompt → Decoder (masked self-attention) → Next token
```

**Best for:** generation

**Training:** Next-token prediction

**Can** generate because it only depends on past tokens.

---

## T5 (Encoder + Decoder)

```
Input text → Encoder → Cross-attention → Decoder → Output text
```

T5 turns every NLP task into **text-to-text**:

| Task | Input | Output |
|---|---|---|
| Translation | `translate English to French: I love AI` | `J'aime l'IA` |
| Summarization | `summarize: long article` | `short summary` |
| Sentiment | `sentiment: I loved this movie` | `positive` |

---

## Simple Mental Model

```
Original Transformer = Encoder + Decoder
BERT  = Keep encoder, remove decoder
GPT   = Keep decoder, remove encoder and cross-attention
T5    = Keep encoder and decoder
```

---

## Attention Types Summary

| Attention Type | Used In | Meaning |
|---|---|---|
| Bidirectional self-attention | Encoder / BERT | Tokens see full input |
| Masked self-attention | Decoder / GPT | Tokens see only past |
| Cross-attention | Encoder-decoder / T5 | Decoder attends to encoder output |

---

## Interview Takeaway

BERT, GPT, and T5 are not totally separate ideas. They are different combinations of the same Transformer blocks:

- **Encoder** = understanding
- **Decoder** = generation
- **Cross-attention** = conditioning generation on input

---

## Why Decoder-Only Won for Modern LLMs

Almost every frontier LLM today (GPT-4, LLaMA, Gemini, Claude) is **decoder-only**, not encoder-decoder. Reasons:

| Factor | Decoder-only advantage |
|---|---|
| **Simplicity** | One stack, one attention type (causal), one training objective (next-token prediction) |
| **Scaling** | Uniform architecture scales more predictably — easier to apply consistent scaling laws |
| **Task generality** | Any task can be reframed as text continuation (translation, summarization, QA) via prompting — no need for a separate encoder per task type |
| **Transfer/few-shot learning** | The same pretraining objective (predict next token) directly matches in-context learning at inference — no train/inference objective mismatch |
| **KV cache reuse** | Causal structure allows caching all past keys/values for cheap autoregressive generation; bidirectional encoders can't do this |

**What's lost:** encoder-decoder (T5) architectures can be more parameter-efficient for pure sequence-to-sequence tasks with a clear input/output split (e.g. translation with fixed-length source), since the encoder only needs to process the input once. But general-purpose instruction-following favors decoder-only's flexibility.

---

## PrefixLM — A Middle Ground

**PrefixLM** (used in UL2, PaLM's objective mixture) applies **bidirectional** attention over a "prefix" portion of the input and **causal** attention over the rest:

```
[Prefix: bidirectional attention]  [Continuation: causal attention]
"Translate to French: I love AI"  →  "J'aime l'IA"
     ↑ full context visible              ↑ generated token by token
```

**Why this helps:** the model gets full bidirectional understanding of the prompt/context (like BERT) while still being able to autoregressively generate (like GPT) — a single decoder-only-style stack with a modified attention mask, no separate encoder needed.

---

## Encoder-Decoder vs Decoder-Only: Parameter Efficiency

For a fixed total parameter budget:

| | Encoder-Decoder (T5) | Decoder-Only (GPT) |
|---|---|---|
| Input processing | Once, in encoder | Reprocessed as part of the same causal stream |
| Attention over input | Full bidirectional (cheap, one pass) | Causal, and the input tokens' attention windows only see what came before them within the input too |
| Best suited for | Fixed input→output tasks (translation, summarization) with long inputs, shorter outputs | Open-ended, multi-turn, unpredictable task shapes |

**L5 insight:** if asked "why not use T5-style architecture for a general chatbot," the answer is that a chatbot's input/output boundary is fuzzy and constantly shifting across a multi-turn conversation — a rigid encoder/decoder split doesn't map well onto that, while a single causal stream naturally accommodates it.

---

## L5 Interview Q&A

**Q: Why can't BERT be used for autoregressive text generation without modification?**
A: BERT's bidirectional self-attention means every token attends to every other token, including future ones. Naively generating token-by-token would require knowing tokens that haven't been generated yet — a direct information leak. Decoders solve this with a causal mask that blocks attention to future positions.

**Q: If decoder-only models are dominant, why does T5 still get used?**
A: T5-style encoder-decoder models remain competitive for tasks with a clear, fixed input-output structure (translation, or dedicated summarization pipelines) where the input can be fully encoded once and doesn't need regeneration, giving some compute efficiency. But for general assistants that need to handle open-ended, multi-turn, or ambiguous-boundary tasks, decoder-only's uniform treatment of "everything is just tokens in a stream" is more flexible.

**Q: How does cross-attention differ from self-attention mechanically?**
A: Self-attention computes Q, K, V all from the same sequence — tokens attend to other tokens in the same input. Cross-attention computes Q from the decoder's current sequence but K and V from the encoder's output — the decoder queries a *different* sequence (the source) to decide what to attend to while generating.
