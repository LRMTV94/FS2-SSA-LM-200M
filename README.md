# FS²-SSA at ~200M parameters

**The spiking language model of [FS²-SSA](https://github.com/LRMTV94/FS-SSA-LM-100M) v2.3.0 at about 200M parameters, trained on FineWeb-Edu next to a dense control of the same size: no softmax anywhere, every matrix product fed by spikes, the output head included.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-FS2--SSA--LM--200M-yellow)](https://huggingface.co/Matt-94/FS2-SSA-LM-200M)

FS²-SSA discards the Softmax in favour of a causally masked, decay-weighted row normalisation, and codes values as signed spikes of few-spike (FS) neurons in $K=3$ timesteps. Every matrix product of the model has a spike operand, the four projections of each block, the two products of the attention and the output head, so every dense floating-point multiply-accumulate (MAC) becomes a sparse synaptic addition (AC). The architecture, its ablations and its versions up to v2.4.0 are in [FS-SSA-LM-100M](https://github.com/LRMTV94/FS-SSA-LM-100M), at about 94M parameters, and every version cited here is one of that repository.

This repository is the next step of its [roadmap](https://github.com/LRMTV94/FS-SSA-LM-100M#roadmap): the model of v2.3.0 at about twice the size, trained next to a dense control on the same recipe and evaluated as v2.4.0 evaluated the models of 94M, by the validation loss at equal steps, zero-shot on ARC-Easy, PIQA and HellaSwag, by a paired fluency test and by the probes of `generate.py`.

> [!IMPORTANT]
> **At about 200M parameters the spiking model is 0.20 nats and about two points of accuracy behind a dense control of its size**, against 0.18 nats and about one point at 94M, and it is ahead of the dense control of 94M on the validation loss and on the benchmarks. The gap holds with size: in perplexity points it narrows, from 6.40 to 5.48, as the same ratio of perplexities applies to a lower perplexity.

---

## Key results

<div align="center">

| model | parameters | steps | tokens | validation loss | perplexity | Δ loss to the dense control of its size | acc_norm, mean of the three benchmarks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense Transformer, Softmax + GELU, ~200M (reference) | 200,247,040 | 20,000 | 1.31B | 3.2028 | 24.60 | *ref* | 45.44 |
| **FS²-SSA, spiking output head, ~200M** | **202,529,376** | **20,000** | **1.31B** | **3.4038** | **30.08** | **+0.2011** | **43.18** |
| Dense Transformer, Softmax + GELU, ~94M, v2.4.0 | 93,340,800 | 10,000 | 655M | 3.4554 | 31.67 | *ref* | 42.20 |
| FS²-SSA v2.3, spiking output head, ~94M | 94,761,936 | 10,000 | 655M | 3.6395 | 38.07 | +0.1841 | 40.83 |

</div>

1. **At equal training the spikes cost 0.20 nats, as at 94M.** The spiking model reaches **30.08** (3.4038, at step 19,750), the dense control **24.60** (3.2028, at step 18,750): 0.201 nats, against 0.184 between v2.3 and its dense control at 94M. In perplexity points the gap narrows, 5.48 against 6.40, while the ratio of the two perplexities stays where it was, 1.22 against 1.20: a gap in nats is a ratio of perplexities, and the same ratio is fewer points on a lower perplexity.

2. **The spiking model scales.** From 94M to 200M parameters, and from 655M to 1.31B tokens, it gains 0.236 nats, the dense model 0.253. At 200M it is ahead of the dense control of 94M: 30.08 against 31.67 in perplexity, 43.18 against 42.20 on the mean accuracy of the three benchmarks.

3. **The gap rises once, between steps 8,000 and 12,000, then holds.** At equal steps the spiking model is behind by 0.16 nats on average from step 1,500 to step 8,000 and by 0.21 from step 12,000 to the end; over the windows of v2.4.0, at the same fractions of the schedule, by 0.157, 0.188 and 0.208. Over the second half of the schedule the trend is +0.001 ± 0.002 nats per 1,000 steps, and from step 15,000 to their best the two runs gain the same, 0.077 and 0.074 nats. At 94M the gap was level from step 1,500, with no such rise. Details under [The gap through training](#the-gap-through-training).

4. **On the benchmarks the dense control is ahead by about two points.** Zero-shot, with the accuracy normalised by the length of the answer, the dense control leads on ARC-Easy, PIQA and HellaSwag: **45.44** against **43.18** on the mean of the three. Paired question by question the gap is resolved on every task and on the mean, +2.26 ± 0.82 points, against +1.38 ± 0.81 at 94M; the two gaps differ by +0.88 ± 1.16 points, inside their interval. Both models gain from size, the dense control 3.24 points and the spiking model 2.36. Details under [Zero-shot benchmarks](#zero-shot-benchmarks).

5. **The spiking model loops less, and GPT-2 large prefers the dense text.** In the paired fluency test, 30 prompts with 5 continuations each, 6.0% of the continuations of the spiking model loop, against 15.3% of those of the dense control, and its rep-4 is lower by 0.066 ± 0.030. GPT-2 large finds the dense continuations more likely by 0.29 ± 0.09 nats per token, a margin part of which may come from the loops of the dense control, easy to predict. The two hold the topic of the prompt alike. Details under [Fluency test](#fluency-test).

6. **Neither model binds, and both are drawn to the plural.** After *"The teacher, along with the students who had arrived early that morning from the neighbouring village,"* both prefer `were`, the spiking model by 0.70 nats and the dense control by 0.45, where v2.3 at 94M preferred `was` by 1.32. In the four orderings of the binding prompt neither follows the name asked. Details under [Qualitative probing](#qualitative-probing).

<p align="center">
  <img src="v1.0.0/figures/validation.png" alt="Validation loss of the spiking model and of the dense control at about 200M parameters, one point per evaluation, steps 1,000 to 20,000" width="90%">
</p>

---

## The gap through training

The dense control is trained by `v1.0.0/model.py` on the recipe of the spiking model: the same 20,000 steps of 64 sequences of 1024 tokens, the same learning rate and schedule, the same data. Its batches are not those of the spiking run, since the dense model consumes the random state of the initialisation differently. The windows sit at the same fractions of the schedule at both sizes: steps 1,500 to 3,000, 4,000 to 6,000 and 8,000 to 10,000 of the 10,000 at 94M, the windows of v2.4.0, and steps 3,000 to 6,000, 8,000 to 12,000 and 16,000 to 20,000 of the 20,000 here.

<div align="center">

| validation loss, spiking model minus dense control | ~94M, v2.3 | ~200M |
| :--- | :---: | :---: |
| 15% to 30% of the schedule | +0.204 | +0.157 |
| 40% to 60% of the schedule | +0.175 | +0.188 |
| 80% to 100% of the schedule | +0.189 | **+0.208** |
| best against best | +0.184 | **+0.201** |
| best against best, in perplexity points | +6.40 | +5.48 |
| ratio of the best perplexities | 1.20 | 1.22 |

</div>

<p align="center">
  <img src="v1.0.0/figures/difference.png" alt="Validation loss of the spiking model minus the dense control at equal steps, one point per evaluation, above the learning rate of the two runs" width="90%">
</p>

The difference is 0.09 nats at step 1,000 and 0.16 on average from step 1,500 to step 8,000; between steps 8,000 and 12,000 it rises to 0.21, its mean from step 12,000 to the end, between 0.20 and 0.22 in every stretch of 1,000 steps. In perplexity points it narrows through the run, 6.76, 6.38 and 5.88 over the three windows, while the ratio of the perplexities grows, 1.17, 1.21 and 1.23: the points follow the level of the perplexity, the ratio follows the gap. In the first 750 steps, the warmup and the 250 after it, the spiking model is ahead by 0.11 to 0.28 nats, as it was at 94M, and it falls behind at step 1,000.

Over the last 5,000 steps one evaluation of 640 sequences scatters by about 0.012 nats for the dense control and 0.018 for the spiking model. The best of the spiking model, at step 19,750, lies 0.03 to 0.04 below the evaluations on either side, and the mean over steps 16,000 to 20,000, 0.208 nats, is the steadier measure of the gap. Each checkpoint on Hugging Face is the one of its best evaluation: step 19,750 for `v1.0.0/model.pt`, step 18,750 for `Dense_Baseline/model.pt`.

From step 17,250 to the end the gradient norm printed at every evaluation of the spiking run stays above 1, up to 1.76 at step 19,500, so the clip at 1.0 cuts its updates over the last 2,750 steps, while its validation loss stays between 3.40 and 3.46. A rise of the gradient norm at the end of a decaying schedule is expected in normalised networks trained with weight decay (Defazio, 2025). A run resumed before that phase with the clip at 2.0 will be reported apart; every number of this release is of the clip at 1.0.

Both runs draw their 1.31B tokens from a training split of 450M, 2.9 passes on average, where the runs of 94M made 1.5. Over the last 2,000 steps the validation loss is above the training loss by 0.165 nats for the dense control and by 0.118 for the spiking model, against 0.073 and 0.065 over the last 1,000 steps of the runs of 94M: the dense control fits the repeated tokens more, and on the training batches the gap between the two models is 0.26 nats, against 0.22 on the validation split. Up to about four passes repeated tokens are worth almost as much as new ones (Muennighoff et al., 2023), but the two models need not be affected alike: a run on fresh tokens is in the [roadmap](#roadmap).

---

## Zero-shot benchmarks

`v1.0.0/zero_shot.py` is `v2.4.0/zero_shot.py` for the two models of this repository: through the LM Evaluation Harness of EleutherAI (lm-eval), zero shot, ARC-Easy on its test split of 2,376 questions, PIQA and HellaSwag on their validation splits of 1,838 and 10,042 questions, 53,345 requests per model, one sequence per forward pass. `acc` takes the choice with the highest log-likelihood; `acc_norm` divides it by the length of the choice in characters first, so that a long answer is not penalised for its length. The rows of 94M are those of v2.4.0, on the same questions.

<div align="center">

| acc_norm, % | validation loss | ARC-Easy | PIQA | HellaSwag | mean of the three |
| :--- | :---: | :---: | :---: | :---: | :---: |
| chance | | 25.0 | 50.0 | 25.0 | 33.3 |
| dense control, ~200M | 3.2028 | **44.70** | **61.04** | **30.58** | **45.44** |
| spiking model, ~200M | 3.4038 | 42.00 | 58.49 | 29.06 | 43.18 |
| dense control, ~94M | 3.4554 | 40.19 | 58.43 | 27.98 | 42.20 |
| v2.3, spiking head, ~94M | 3.6395 | 38.51 | 56.96 | 27.01 | 40.83 |

| acc, % | ARC-Easy | PIQA | HellaSwag | mean of the three |
| :--- | :---: | :---: | :---: | :---: |
| dense control, ~200M | **48.65** | **62.30** | **28.51** | **46.49** |
| spiking model, ~200M | 46.42 | 59.68 | 27.63 | 44.58 |
| dense control, ~94M | 44.70 | 58.49 | 27.16 | 43.45 |
| v2.3, spiking head, ~94M | 42.72 | 58.00 | 26.88 | 42.53 |

</div>

The 95% intervals of a single accuracy are about ±2.0 points on ARC-Easy, ±2.2 on PIQA and ±0.9 on HellaSwag. Since the two models of each size answer the same questions, they are compared question by question:

<div align="center">

| paired, dense control minus spiking model | ARC-Easy | PIQA | HellaSwag | mean of the three |
| :--- | :---: | :---: | :---: | :---: |
| acc_norm, points, ~200M | +2.69 ± 1.58 | +2.56 ± 1.79 | +1.52 ± 0.64 | +2.26 ± 0.82 |
| acc_norm, points, ~94M | +1.68 ± 1.58 | +1.47 ± 1.74 | +0.98 ± 0.60 | +1.38 ± 0.81 |
| acc, points, ~200M | +2.23 ± 1.86 | +2.61 ± 1.72 | +0.88 ± 0.48 | +1.91 ± 0.86 |
| acc, points, ~94M | +1.98 ± 1.77 | +0.49 ± 1.67 | +0.28 ± 0.47 | +0.92 ± 0.83 |
| margin, nats, ~200M | +0.327 ± 0.109 | +0.338 ± 0.185 | +1.709 ± 0.148 | |
| margin, nats, ~94M | +0.203 ± 0.095 | +0.105 ± 0.179 | +1.003 ± 0.144 | |

</div>

At 200M every gap is **resolved**, by both accuracies and by the margin, the log-likelihood of the right answer minus that of the best wrong one. Both models gain from size, on the mean of `acc_norm` 3.24 points the dense control and 2.36 the spiking model, which at 200M is ahead of the dense control of 94M on ARC-Easy and HellaSwag and level on PIQA, by 1.81, 1.08 and 0.06 points (from the accuracies, not paired). 

The margins grow more than the accuracies: on HellaSwag, whose answers are whole sentences, the dense control is ahead by 1.71 nats per question against 1.00 at 94M, and on ARC-Easy and PIQA by about a third of a nat. All four models stay close to chance on HellaSwag, 27 to 31% against 25%.

Every question of both models, with the log-likelihood of every choice, is in `v1.0.0/results/zero_shot`, together with the report printed by the script.

---

## Fluency test

`v1.0.0/fluency.py` is `v2.3.0/fluency.py` for the two models of this repository: 30 prompts, the three prose prompts of `generate.py`, twelve written by hand and fifteen beginnings of validation documents, 5 continuations per prompt and model with the same seeds, scored with GPT-2 large. rep-4 is the share of repeated 4-grams in a continuation, which loops when its rep-4 is above 0.3; the reference loss is the loss of the continuation under GPT-2 large, given the prompt; the PMI is how much the prompt makes the continuation more likely, in nats per token.

<div align="center">

| means over prompts and seeds | rep-4 | loops | reference loss | PMI | continuations |
| :--- | :---: | :---: | :---: | :---: | :---: |
| dense control | 0.146 | 15.3% | 2.214 | 0.136 | 150 |
| spiking model | 0.080 | 6.0% | 2.505 | 0.125 | 150 |
| human continuations of the 15 validation documents | 0.017 | 0.0% | 2.762 | 0.227 | 15 |

| paired, spiking model minus dense control | rep-4 | reference loss, nats per token | PMI, nats per token | prompts |
| :--- | :---: | :---: | :---: | :---: |
| the three prompts of `generate.py` | -0.080 ± 0.053 | +0.129 ± 0.291 | -0.016 ± 0.065 | 3 |
| written by hand | -0.050 ± 0.061 | +0.289 ± 0.162 | -0.023 ± 0.015 | 12 |
| beginnings of validation documents | -0.076 ± 0.041 | +0.324 ± 0.147 | -0.001 ± 0.020 | 15 |
| all | -0.066 ± 0.030 | +0.291 ± 0.094 | -0.011 ± 0.012 | 30 |

</div>

On rep-4 and on the reference loss a difference below zero favours the spiking model; on the PMI a difference above zero means that it holds the topic more. The intervals are at 95%, from the spread between prompts, since the five continuations of one prompt are not independent. 

The spiking model **loops less** in every group, and on the validation documents it loops in 8.0% of its continuations against 21.3%. GPT-2 large finds its continuations less likely by 0.29 nats per token, but the reference loss follows the loops, which are easy to predict: at 94M its correlation with rep-4 was $-0.81$ ([docs/v2.3.md](https://github.com/LRMTV94/FS-SSA-LM-100M/blob/main/docs/v2.3.md#fluency-test-twice)), so part of the margin of the dense control may come from its loops, and the comparison at equal rep-4 is in the [roadmap](#roadmap). 

The PMI is the same within 0.011 nats per token over the 30 prompts; on the prompts written by hand the dense control holds the topic a little more, by 0.023. Both models stay far from the human continuations, which loop less and hold the topic more, at a higher reference loss. Every continuation, with a copy in random order for a blind reading and its key, is in `v1.0.0/results/fluency`.

---

## Qualitative probing

<div align="center">

| probe | test case | spiking model, ~200M: observed behaviour | dense control, ~200M: observed behaviour | spiking | dense | v2.3, ~94M |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| Long-range agreement | *"The teacher, along with the students [...]"* | *"had been sent to the school house"*, without the verb; the margin prefers `were` by 0.70 nats | *"were asked to help them with their homework"*; the margin prefers `were` by 0.45 nats | **FAIL** | **FAIL** | PASS |
| Long-range agreement | *"The samples [...] lake bed [...]"* | *"were collected from the lake bed"* | *"were collected from the lake bed by the researchers"* | **PASS** | **PASS** | PASS |
| In-context binding | *Alvarez / Mehta* | *"the volcanoes of the Pacific"*, the right object, taken as the first object named and for the word, not for the name | *"the glaciers"*, the object of the other name | **WARN** | **FAIL** | FAIL |
| Domain fluency | *photosynthesis* | stays on the topic and circles it (*"Photosynthesis is the process of photosynthesis"*), with wrong chemistry | leaves the topic for onions and garlic in its second sentence | **WARN** | **FAIL** | FAIL |
| Domain fluency | *prime numbers*, *ocean floor* | a wrong definition, then lists of numbers; a news story on ice cores, near the topic | *"Let X = ..."* repeated; a news story on plastic in the oceans, near the topic | **WARN** | **WARN** | WARN |
| Decoding stability | greedy rollouts | periodic loops (*"The capital of Spain is Spain."*, *"Solid"* numbered to the end, *"a simple example of a simple example"*) | periodic loops (*"The capital of Portugal is Portugal."*, *"Liquid"* numbered to the end, *"def mean(values):"*) | **WARN** | **WARN** | WARN |
| Factual induction | capital cities, colour cycles | *"Rome"* for Spain, the answer before it; *"yellow"* for grape | *"Barcelona"* for Spain; *"yellow"* for grape | **FAIL** | **FAIL** | FAIL |
| Symbolic arithmetic | *2 + 2*, eggs in cartons, *7 times 8* | *"2 + 2 + 2 + ..."*, *"the same number of eggs"*, a list on the cost of a car | *"2."*, *"the egg"*, *"1.5 times 8"* | **FAIL** | **FAIL** | FAIL |
| Code and lists | factorial, states of matter, mean | `1`, then prose; *"Solid"* again for 3; blank lines | `2`, then blank lines; *"Liquid"* again for 3; *"def mean(values):"* repeated | **FAIL** | **FAIL** | FAIL |

</div>

Outputs of `v1.0.0/generate.py`, one completion per prompt with the same seed for both models: the prose set is sampled at temperature 0.8, every other set is greedy. The v2.3 column repeats the verdicts of the README of 94M. Single completions are probes, not a benchmark: the zero-shot benchmarks and the fluency test measure what one completion cannot.

### Log-prob margins for the probes

The margin $\log p(\text{right}) - \log p(\text{wrong})$, in nats and computed in float64, measures the agreement and binding probes on a continuous scale. On a minimal pair, with $m_s$ the margin of the singular sentence and $m_p$ that of the plural one, the agreement effect is $A = (m_s + m_p)/2$ and the bias towards the plural is $W = (m_p - m_s)/2$.

<div align="center">

| margin, nats | v2.3, ~94M | spiking model, ~200M | dense control, ~200M |
| :--- | :---: | :---: | :---: |
| *"The teacher, along with the students,"* `was` over `were` | +1.05 | +0.32 | $-0.01$ |
| *"The teacher, along with the students who had arrived early,"* | +1.62 | $-0.15$ | $-0.77$ |
| *"The teacher, along with the students who had arrived early that morning from the neighbouring village,"* | +1.32 | $-0.70$ | $-0.45$ |
| the same with *"The teachers"* and *"the student"*, `were` over `was` | +2.89 | +2.89 | +4.72 |
| agreement $A$ and plural bias $W$ on the pair | 2.10 and 0.78 | 1.10 and 1.79 | 2.13 and 2.59 |
| *"The samples that the researchers collected from the lake bed during the summer expedition"* `were` over `was` | +3.76 | +4.24 | +3.69 |
| the same with *"The sample"*, `was` over `were` | +1.42 | +1.82 | +4.44 |
| agreement $A$ and plural bias $W$ on the pair | 2.59 and 1.17 | 3.03 and 1.21 | 4.06 and $-0.37$ |

</div>

The four orderings of the binding prompt (who is named first, who is asked) split its margin into the name asked, the position of the object (positive for the first one named) and the word (positive for `volcanoes`):

<div align="center">

| binding, nats | v2.3, ~94M | spiking model, ~200M | dense control, ~200M |
| :--- | :---: | :---: | :---: |
| the name asked | $-0.39$ | $-0.70$ | +0.15 |
| the first object named | +0.20 | +0.78 | $-0.18$ |
| the word `volcanoes` | +1.46 | +0.55 | $-0.56$ |

</div>

At 200M both models are drawn to the plural after a long attractor: on the teacher pair the plural bias is 1.79 nats for the spiking model and 2.59 for the dense control, against 0.78 for v2.3 at 94M, and both prefer `were` after the two longer prompts. On the lake pair both agree, the dense control by more, 4.06 nats against 3.03. In the binding prompt the spiking model takes the first object named and the word `volcanoes`, which gives it the right answer when Alvarez is named first and asked; the dense control leans to `glaciers` and, a little, to the last object named. Neither follows the name asked. The float32 margins of both models match the float64 ones to the third decimal.

---

## Model and training

<div align="center">

| | spiking model | dense control |
| :--- | :---: | :---: |
| parameters | 202,529,376 | 200,247,040 |
| blocks, width, heads | 16, 896, 14 of 64 | 16, 896, 14 of 64 |
| context, vocabulary | 1024, 50,257 | 1024, 50,257 |
| attention | causal row normalisation, data-dependent decay | Softmax |
| MLP | FS neuron | GELU |
| inputs of the matrix products | spikes, $K=3$, the output head included | floats |
| name in `v1.0.0/results/history` | `ssa K=3 +/- L g var alpha app data decay width sched spike head` | `softmax + gelu 10k` |
| best evaluation | 3.4038 at step 19,750, perplexity 30.08 | 3.2028 at step 18,750, perplexity 24.60 |
| checkpoint on Hugging Face | `v1.0.0/model.pt` | `Dense_Baseline/model.pt` |

</div>

Both runs share one setting, that of v2.2 to v2.4 with twice the steps: 20,000 steps of 64 sequences of 1024 tokens, 1.31B tokens in all, AdamW with $\beta = (0.9, 0.999)$ and weight decay 0.15, peak learning rate $10^{-3}$ after 500 warmup steps with a cosine down to $10^{-4}$, gradient clipping at 1.0, seed 1. The spiking model narrows its surrogate gradient from $1.5\,s$ to $1.0\,s$ with the learning rate, as in v2.2. 

The dense control keeps the name of the dense control of v2.4.0. The data are the first 500M tokens of FineWeb-Edu (`sample-10BT`) in the GPT-2 BPE, 450M to train and 50M to validate, and every evaluation averages 640 sequences drawn from the validation split. That is about 6.5 tokens per parameter, a third of the 20 of a compute-optimal run (Hoffmann et al., 2022): the two models are trained on the same budget, and neither to its optimum. Each run trained on one A100; the spiking model takes about 30 GB of memory with micro-batches of 2 sequences, accumulated to 64 per step.

---

## Spikes and floating point, per token

At width 896, with 14 heads of 64, the matrix products of one generated token in the recurrent form are counted as in [the README of 94M](https://github.com/LRMTV94/FS-SSA-LM-100M#spikes-and-floating-point-per-token), one operation per weight and input. In the spiking model every one of them has a spike operand, so each is a synaptic operation (SO), an addition where a dense product would be a multiply-accumulate (MAC):

<div align="center">

| one token, recurrent form | v2.3, ~94M | spiking model, ~200M |
| :--- | :---: | :---: |
| synaptic operations (SO), the matrix products with a spike operand | 93,911,616 | 201,206,656 |
| of which the four projections of the 16 blocks | 63,700,992 | 154,140,672 |
| of which the output head | 28,948,032 | 45,030,272 |
| of which the two products of the attention state | 1,179,648 | 1,835,008 |
| of which the decay gates | 82,944 | 200,704 |
| multiply-accumulates (MAC) in the matrix products | 0 | 0 |
| elementwise multiplications in floating point | 813,456 | 1,265,376 |
| **floating-point multiplications (MAC) against synaptic operations (SO), share of all the operations** | **0.86%** | **0.62%** |

</div>

The floating point left grows with the width and the heads, not with the square of the width: the decay of the state, 917,728 multiplications per token, almost three quarters of the total, the RMSNorms with their weights, 260,736, the channel gains, 72,576, and the normaliser of the attention, 14,336. Its share falls from 0.86% at 94M to 0.62% here. 

The synaptic operations are counted as the products they replace: the additions actually performed are that count times the spikes of each input, which the [roadmap](#roadmap) counts on the trained model.

---


## Quick start

Training needs a GPU. `v1.0.0/model.py` is a single-file script like the `model.py` of v2.3.0: it streams and tokenises FineWeb-Edu, then trains the runs listed in `CONFIGS`, saving checkpoints and histories to `OUT`. A run whose history is complete is skipped. 

`generate.py`, `fluency.py` and `zero_shot.py` are self-contained: they carry the classes of the trained model and read both models from Hugging Face, and `fluency.py` rebuilds the validation split from the FineWeb-Edu stream. `zero_shot.py` also needs lm-eval; its 106,690 requests take about 2.4 hours on one A100, nine tenths of them for the spiking model, and it writes its files after every task of every model, so that it starts again from the first one missing.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch matplotlib numpy tiktoken datasets huggingface_hub transformers tqdm lm-eval

python v1.0.0/model.py        # tokenises FineWeb-Edu, trains the spiking model and the dense control of CONFIGS
python v1.0.0/diagnostic.py   # tables and figures of the two runs, from v1.0.0/results/history
python v1.0.0/generate.py     # generation and probe margins, the two models side by side, weights from Hugging Face
python v1.0.0/fluency.py      # fluency test: 30 prompts, 5 continuations each, scored with GPT-2 large
python v1.0.0/zero_shot.py    # ARC-Easy, PIQA and HellaSwag, zero shot, for the two models
```

Loading the spiking model from Hugging Face in the same session as `v1.0.0/model.py` and generating one recurrent step per token:

```python
import torch
from huggingface_hub import hf_hub_download

# FSGPT, gamma_ladder, tokenizer, decode and the constants below are defined in v1.0.0/model.py
model = FSGPT("ssa", "fs", 3, True, True, QK_SCALE, MLP_SCALE, BLOCK, True, gamma_ladder(N_HEADS, W_MIN, W_MAX), True)
path = hf_hub_download("Matt-94/FS2-SSA-LM-200M", "v1.0.0/model.pt")
model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"])
model.eval()

idx = torch.tensor([tokenizer.encode_ordinary("The process of photosynthesis")])
out = model.generate_recurrent(idx, 200, temperature=0.8, top_k=200)
print(decode(out[0].tolist()))
```

The dense control loads into the same classes as `FSGPT("softmax", "gelu", 2, False, False, QK_SCALE, MLP_SCALE, BLOCK, False, None, False)`, from `Dense_Baseline/model.pt`. Each checkpoint on [Hugging Face](https://huggingface.co/Matt-94/FS2-SSA-LM-200M) is about 2.5 GB, with the state of the optimiser.

---

## Roadmap

1. **A looser clip at the end of training.** The spiking run resumed before its gradient norm rose above 1, with the clip at 2.0, to see whether the clip held back its last 2,750 steps; reported apart from this release.

2. **Fresh tokens.** A token cache large enough that no batch repeats, at least 1.4B tokens, to see whether the repetition, which the dense control fits more, moves the gap.

3. **Fluency at equal rep-4**, from the continuations of this test, to take the loops out of the reference loss, as v2.3.0 did at 94M.

4. **Where the gap rises.** At 94M the gap is level from step 1,500; at 200M it rises from 0.16 to 0.21 nats between steps 8,000 and 12,000. The refinements that would close it are looked for on the model of 94M, cheaper to train, and then brought to this size.

5. **The recurrent form on this checkpoint**, verified as v2.3.0 verified it at 94M.

6. **Spikes counted on the trained model**, at every code and at the head, to turn the additions of [Spikes and floating point, per token](#spikes-and-floating-point-per-token) into an energy estimate.

7. **More seeds** at this size, for the spiking model and the dense control.

---

## Repository

```
v1.0.0/                       the model of v2.3.0 at ~200M parameters and its dense control
├── model.py                  model and training; CONFIGS holds the two runs
├── diagnostic.py             tables and figures of the two runs, from results/history
├── generate.py               generation and probe margins, the two models side by side; self-contained, weights from Hugging Face
├── fluency.py                fluency test: 30 prompts, 5 continuations each, scored with GPT-2 large; weights from Hugging Face
├── zero_shot.py              ARC-Easy, PIQA and HellaSwag zero shot through lm-eval; self-contained, weights from Hugging Face
├── results/history/          training histories of the two runs
├── results/zero_shot/        every question of both models with its log-likelihoods, the accuracies and the printed report
├── results/fluency/          continuations, blind reading with its key, and the report of the fluency test
└── figures/                  validation loss of the two runs, their difference above the learning rate
```

Checkpoints are not in the repository: the pretrained weights are on [Hugging Face](https://huggingface.co/Matt-94/FS2-SSA-LM-200M), `v1.0.0/model.pt` for the spiking model and `Dense_Baseline/model.pt` for the dense control.

---

## References

* Stöckl & Maass, *Optimized spiking neurons can classify images with high accuracy through temporal coding with two spikes*, Nature Machine Intelligence 3, 230–238 (2021).

* Zhou et al., *Spikformer: When Spiking Neural Network Meets Transformer*, ICLR 2023.

* Yao et al., *Spike-driven Transformer*, NeurIPS 2023.

* Sun et al., *Retentive Network: A Successor to Transformer for Large Language Models*, 2023. The per-head decay ladder is the multi-scale decay of RetNet.

* Gu & Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, 2023. Decay computed from the input.

* Dao & Gu, *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*, ICML 2024. The scalar decay per head, computed from the input.

* Zenke & Vogels, *The Remarkable Robustness of Surrogate Gradient Learning for Instilling Complex Function in Spiking Neural Networks*, Neural Computation 33(4), 899–925 (2021).

* Linzen, Dupoux & Goldberg, *Assessing the Ability of LSTMs to Learn Syntax-Sensitive Dependencies*, TACL 2016.

* Hoffmann et al., *Training Compute-Optimal Large Language Models*, NeurIPS 2022. About 20 tokens per parameter for a compute-optimal run.

* Muennighoff et al., *Scaling Data-Constrained Language Models*, NeurIPS 2023. Repeated tokens, up to about four passes.

* Defazio, *Why Gradients Rapidly Increase Near the End of Training*, arXiv:2506.02285, 2025. The gradient norm at the end of a decaying schedule, from weight decay and normalisation layers.

* Radford et al., *Language Models are Unsupervised Multitask Learners*, 2019. GPT-2; GPT-2 large scores the fluency test.

* Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT). The baseline architecture and hyperparameters this follows.

* Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.

* Clark et al., *Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge*, 2018. ARC-Easy.

* Bisk et al., *PIQA: Reasoning about Physical Commonsense in Natural Language*, AAAI 2020.

* Zellers et al., *HellaSwag: Can a Machine Really Finish Your Sentence?*, ACL 2019.

* Gao et al., *The Language Model Evaluation Harness*, EleutherAI, [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).

* Lo Russo M.V., *FS²-SSA: Few-Spike, Softmax-Free Spiking Self-Attention* (~94M), https://doi.org/10.5281/zenodo.22950217

* Lo Russo M.V., *Few-Spikes Transformer with Spiking Self-Attention*, https://doi.org/10.5281/zenodo.22048497

* Lo Russo M.V., *FS-SSA-GPT*, https://doi.org/10.5281/zenodo.22702448

---

## Citation

```bibtex
@software{lorusso_fs2ssa_200m_2026,
  author    = {Lo Russo, Matteo Vito},
  title     = {FS$^2$-SSA at 200M: Few-Spike, Softmax-Free Spiking Self-Attention},
  year      = {2026},
  url       = {https://github.com/LRMTV94/FS2-SSA-LM-200M}
}

@software{lorusso_fs2ssa_2026,
  author    = {Lo Russo, Matteo Vito},
  title     = {FS$^2$-SSA: Few-Spike, Softmax-Free Spiking Self-Attention},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.22950217},
  url       = {https://doi.org/10.5281/zenodo.22950217}
}
```

Thanks for your.... Attention! 😄

