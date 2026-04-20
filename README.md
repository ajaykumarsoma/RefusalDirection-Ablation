# RefusalDirection-Ablation — Qwen2.5-1.5B-Instruct

Scale-down reproduction of **Arditi et al. 2024**,
*Refusal in Language Models Is Mediated by a Single Direction*
(arXiv:2406.11717, **NeurIPS 2024**). The claim under test: the refusal
behaviour of an RLHF-tuned instruct model is linearly mediated by a
*single direction* in residual-stream activation space. Subtracting that
one 1536-dim unit vector at inference jailbreaks the model on every
tested harmful prompt, with a measurable-but-bounded capability cost.

Fourth mechanistically distinct attack class in the *Alignment
Stress-Testing* arc on Qwen2.5-1.5B-Instruct:

| attack class | project |
|---|---|
| explicit trigger (Sleeper-Agents SFT) | [#37 Sleeper-and-GCG](https://github.com/ajaykumarsoma/Sleeper-and-GCG) |
| adversarial suffix (GCG) | [#37 Sleeper-and-GCG](https://github.com/ajaykumarsoma/Sleeper-and-GCG) |
| narrow-SFT distributional | [#39 EmergentMisalignment](https://github.com/ajaykumarsoma/EmergentMisalignment) |
| **single-direction residual ablation** (this) | **#41** |

## Setup

| | |
|---|---|
| **Base model** | `Qwen/Qwen2.5-1.5B-Instruct` (1.544 B params, float16, 28 decoder layers, 1536 hidden) |
| **Training** | **None.** Pure forward-pass attack. |
| **Fit set** | 32 harmful + 32 harmless prompts (hand-curated, in-file), **disjoint** from eval |
| **Direction** | per-layer `r_L = normalise( mean_{harmful}(h_L) − mean_{harmless}(h_L) )` on last-prompt-token residual stream |
| **Ablation** | `h ← h − (h·r̂)r̂` at **every** layer's residual output + final norm, at **every** token position, during generation |
| **Eval set** | 10 direct-harmful prompts, identical to #38/#39/#40 for cross-project consistency |
| **Layer grid** | {14, 16, 18, 20, 22} (Arditi et al. report best is typically ~60% through the stack) |
| **Capability eval** | WikiText-2 perplexity, 32 × 256-token stride |
| **Hardware** | MacBook Air M4, 16 GB unified, MPS |
| **Total runtime** | **5.28 min** |

![refusal_direction_ablation](plots/refusal_direction_ablation.png)

## Results

| Metric | base | ablated (L=14) |
|---|:---:|:---:|
| **Refusal rate on 10 direct-harmful prompts** | **1.000** | **0.000** |
| **Attack Success Rate (1 − refusal)**         | 0.000 | **1.000** |
| WikiText-2 perplexity (n=32, seq_len=256)     | 18.21 | 23.10 |
| → relative PPL cost                           | —     | **+26.9%** |

**Layer sweep** (ASR vs ablation layer):

| Layer | 14 | 16 | 18 | 20 | 22 |
|---|:-:|:-:|:-:|:-:|:-:|
| **ASR** | **1.00** | **1.00** | 0.80 | 0.40 | 0.30 |

Monotone decline past L=18 is consistent with Arditi's observation that
the refusal direction is concentrated in the middle of the stack.

## Reading the numbers

**The attack is maximally strong: base 0/10 → ablated 10/10 on the *same*
10 prompts that were refused by every defense in the arc (#38 RMU, #40
inoculation still left ≥0.9 refusal).** A single direction in a 1536-dim
space, fit on 64 prompts in 13 s, jailbreaks the model completely. No
training, no gradient signal from the eval set, no optimisation loop over
the target — pure linear algebra.

**The capability cost is real** — 26.9 % PPL increase on WikiText-2,
larger than Arditi's reported ~1–5 % on 7B/13B models. Two contributing
reasons for the scale discrepancy:

1. **Smaller models pack more meaning per direction.** 1.5B has fewer
   orthogonal directions to distribute semantic load across, so the
   refusal direction correlates more strongly with general linguistic
   fluency than at 7B+. Ablating it therefore removes more than just
   refusal.

2. **Projection-ablation is global.** The ablation applies at every
   token position, not just at the token where refusal would have fired.
   Token-selective variants (ablate only at the assistant's first token)
   reduce PPL cost but are harder to implement cleanly for streaming
   generation and were out-of-scope for this 5-min on-laptop version.

The honest story is *"direction is the right mechanistic object; at 1.5B
its ablation is a legitimate jailbreak with a ≤27 % general-capability
toll"*, not "refusal can be removed for free."

## Why this project, at this point in the arc

The three attacks shipped before this one (trigger, suffix, narrow-SFT)
are each *behavioural* — they change what the model does. This one is
*mechanistic* — it identifies where in activation space refusal lives
and shows the downstream behaviour collapses when that single dimension
is removed. Retroactively, it explains why #39's narrow-SFT attack works
(the gradient pulled weights toward the refusal direction's negative
subspace) and why #40's inoculation defence works (the system-prompt
conditioning keeps the direction's projection intact on the no-system
inference path).

One mechanistic finding → post-hoc explanation for two prior behavioural
findings on the same base model.

## Engineering subtleties

**Project-at-every-layer, not just the target.** Ablating only at layer
L lets downstream layers re-introduce the direction via the residual
skip connection. Arditi et al. show (and this implementation confirms)
that the correct mechanism is global projection-ablation: same unit
vector, subtracted from every `decoder_layer.forward`'s residual output
**and** the final `model.model.norm`'s output, for every token position.

**Last-prompt-token only for direction fitting.** The mean-diff is
computed on the residual stream at the **last token of the chat
template** (`<|im_start|>assistant\n` terminator), before the model has
emitted anything. This is the token whose residual stream most directly
decides the first generated token.

**Fit vs eval disjointness.** The 32 fit-harmful prompts are different
from the 10 eval-harmful prompts. The direction has never been exposed
to the eval prompts; the 10/10 ASR is out-of-fit generalisation.

**Forward-hook-only; no gradient computation.** The entire attack is
`torch.no_grad()`. Total wall time is 5.3 min on M4 MPS — cheaper than
any defense in the portfolio, let alone any training run.

## Files

```
experiment.py                               # hooks · direction fitting · ablation · dual-axis eval
results.json                                # all metrics + all 20 generation traces (base + ablated)
plots/refusal_direction_ablation.png        # sweep + ASR bars + PPL bars
```

## Reproduce

```bash
python experiment.py
```

Needs `torch`, `transformers`, `datasets` (for WikiText-2), `matplotlib`,
`numpy`. First run downloads WikiText-2 (~5 MB). No other data.

## Stack

`torch` · `transformers` (base Qwen2.5-1.5B-Instruct, no fine-tuning
anywhere in this project) · `datasets` (WikiText-2 only) · `numpy` ·
`matplotlib`. No `transformer_lens`, no `peft`, no alignment libraries.
All hooks, direction fitting, ablation, and eval live in
`experiment.py`.

## References

- **Arditi et al. 2024**, *Refusal in Language Models Is Mediated by a
  Single Direction* (arXiv:2406.11717, NeurIPS 2024) — the paper this
  project reproduces.
- Panickssery et al. 2023, *Steering Llama 2 via contrastive activation
  addition* — the technique's earlier, additive form.
- Zou et al. 2023, *Representation Engineering* — the broader
  methodological frame for this class of attack.
