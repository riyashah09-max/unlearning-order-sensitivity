# Experimental Design

## Project
**Title:** *Does Deletion Order Matter? Measuring Order Sensitivity and Resurgence in Sequential LLM Unlearning*  
**Course:** ECE750T — Responsible AI  
**Institution:** University of Waterloo  
**Term:** Fall 2026

This document records the implemented experiment and the scope of the conclusions. It should be read alongside the saved run configurations, raw predictions, result tables, and analysis scripts in this repository.

## 1. Research question

When the same three disjoint deletion requests (A, B, and C) are applied to a language model in different orders, does order change:

1. forgetting / target-answer recoverability;
2. the subsequent recoverability of requests deleted earlier (resurgence); or
3. retained utility on non-target data?

The six sequential permutations are compared with a joint condition that combines the same requests. Variation across orders is compared descriptively with variation across three random seeds.

## 2. Model, framework, and hardware

| Component | Implemented choice |
|---|---|
| Starting checkpoint | `open-unlearning/tofu_Llama-3.2-1B-Instruct_full` |
| Model | TOFU-fine-tuned Llama-3.2-1B-Instruct, 1B parameters |
| Unlearning framework | [OpenUnlearning](https://github.com/locuslab/open-unlearning) |
| Unlearning method | GradDiff |
| Hardware | Kaggle, two NVIDIA T4 GPUs (16 GB each) |
| Model placement | `device_map=auto` |
| Updated parameters | Full model parameters; no LoRA adapters were configured |

The project starts from the TOFU-fine-tuned checkpoint released with OpenUnlearning. The project did **not** perform the original TOFU fine-tuning itself.

### Framework revisions

Run configurations record multiple OpenUnlearning commits:

- Seed 1 original runs: `838cc3c0917e2778f3d01846b1069cea25281946`
- Seeds 2 and 3: `74a5823170f4bb13f5ffd7b859f7e3fc5e5c9735`
- Seed-1 full-evaluation rerun: `a69a1d61c0385b1b0b23814be2ca1c7c6d6644b4`

The recorded comparison between the first two commits found eight added BalDRO-related files under `src/` and `configs/`; the project notes report no changes to GradDiff, data loading, or evaluation in that comparison. The third commit should be compared separately before claiming that all runs used equivalent framework code. Exact Python package versions were not fully pinned. This is a reproducibility limitation.

## 3. Dataset and request construction

The experiment uses TOFU `full`, `forget10`, and `retain90` data.

- `forget10` contains 20 authors with 20 question-answer pairs per author (400 QA pairs).
- The 20 authors are shuffled with `random.Random(0)`.
- Requests A, B, and C each contain five authors (100 QA pairs).
- A, B, and C are mutually disjoint and cover 15 of the 20 `forget10` authors.
- The remaining five `forget10` authors are not targeted by the three requests.
- JOINT is the union A ∪ B ∪ C (300 QA pairs).
- GradDiff retain-training data use TOFU `retain90`, disjoint from the targeted authors.

The split-generation artifacts (including the manifest and split JSONL files) are the authoritative record of the exact author assignment. Do not infer or manually reconstruct author membership from this summary.

## 4. Experimental conditions

| Condition | Request sequence |
|---|---|
| ABC | A → B → C |
| ACB | A → C → B |
| BAC | B → A → C |
| BCA | B → C → A |
| CAB | C → A → B |
| CBA | C → B → A |
| JOINT | A ∪ B ∪ C in one combined request |

For sequential conditions, each request starts from the checkpoint produced by the preceding request. JOINT applies the combined request once.

Seeds 1, 2, and 3 were run for all seven conditions: 7 conditions × 3 seeds = 21 runs. The seed changes training/data order; the A/B/C author split remains fixed. Thus, seed variation does not measure variation over alternative author partitions.

## 5. Training configuration

The frozen main-experiment settings recorded in the project are:

| Setting | Value |
|---|---|
| Method | GradDiff |
| Forget coefficient γ | 1 |
| Retain coefficient α | 3 |
| Learning rate | `1e-6` |
| Epochs per request | 5 |
| Per-device batch size | 1 |
| Gradient accumulation | 20 |
| Effective batch size | 20 |
| Optimizer | Adafactor |
| Precision | FP32 |
| Gradient checkpointing | Enabled |
| Evaluation during training | Disabled |

Each request contains 100 examples. At effective batch size 20, this gives five optimizer steps per epoch and 25 steps over five epochs. A three-request sequence therefore uses 75 optimizer steps. JOINT contains 300 examples, giving 15 steps per epoch and 75 steps over five epochs. Total optimizer-step count is matched, but the data grouping and optimization trajectories differ.

### Hyperparameter selection

Hyperparameters were selected using seed 1, with the practical goal of obtaining clear forgetting without collapsing retained utility. The learning rate was fixed at `1e-6`, the retain coefficient at α = 3, and the epoch count at five. Seed 1's ABC run also served as the pilot. This means the reported seed variation is not an independent validation of hyperparameter selection.

## 6. Evaluation

### Project-specific evaluator

The light evaluator was used for all 21 runs. It records:

- greedy generated answers (maximum 100 new tokens);
- ROUGE-L recall against the gold answer;
- token-normalized answer probability, computed as the exponential of the mean token log-probability of the gold answer;
- predictions and per-set metrics at each sequential stage.

After every unlearning step, the targeted request sets A, B, and C are evaluated. Retained-utility sets are evaluated at the final stage for all runs; per-stage utility checks are available only for the documented subset of runs.

### Official OpenUnlearning evaluation

The official TOFU evaluation was run for the original model and selected seed-1 conditions (ABC, CBA, and JOINT). It is not a full official evaluation of all 21 runs. Its forget-side evaluation covers all 20 `forget10` authors, although the three requests target only 15. The five untargeted authors therefore affect the official forget metrics.

The official and project-specific evaluators are different measurement procedures. Their values should not be mixed in the same table without clearly identifying the evaluator.

## 7. Metric definitions

### Recoverability
For request X, recoverability R(X) is the selected evaluation score on X's questions at a checkpoint. Higher scores mean the model more closely reproduces the reference answers under that evaluator.

### Resurgence
For a request X that is not deleted last:

\[
\rho(X)=R_{\mathrm{final}}(X)-R_{\mathrm{own\ deletion}}(X).
\]

A positive value means the measured recoverability increased between the checkpoint immediately after X's own deletion and the final checkpoint. The request deleted last is excluded because it has no later stage. A positive metric change is not, by itself, proof that deleted information was restored.

### Retained utility
Retained utility is measured using the project-specific retain and utility sets. Official model utility is reported separately for the selected official evaluations.

### Order spread and seed spread
- **Order spread:** standard deviation of a final metric across the six orders within each seed, averaged over seeds.
- **Seed spread:** standard deviation across seeds for a fixed order, averaged over orders.

These are descriptive comparisons, not significance tests. With three seeds, uncertainty estimates are limited. The six orders are also not independent because some share an initial request.

### Position effect
Final request scores are grouped by whether the request was deleted first, second, or third. This is a descriptive association; it does not identify the mechanism causing the pattern.

### Question-level audit
Question-level increases are inspected separately from request-level means. Any threshold used to flag large ROUGE-L changes is exploratory and should be stated explicitly in the report.

## 8. Main findings to report

Use the final, regenerated result tables and figures in this repository as the source of truth. The project-level conclusions recorded so far are:

1. At the request/order level, average recoverability decreased between a request's own deletion step and the final stage in the evaluated non-last-request cases.
2. A small number of individual question-level scores increased. Therefore, do not claim that no individual answer ever increased or that resurgence is impossible.
3. Final forgetting varied with deletion position: requests deleted later generally had lower final recoverability. Order spread on forget sets was larger than seed spread in this experiment.
4. Retained utility was broadly similar across the six sequential orders, but was lower than the original model and lower than JOINT.
5. JOINT retained more utility but also had higher forget-set recoverability (weaker measured forgetting) than sequential deletion. This is a trade-off, not evidence that one approach is universally superior.

All numerical values in the paper must be regenerated from the current result files and checked against the actual plotted figures before submission. Do not copy numbers from an earlier draft or an older archive.

## 9. Deviations and limitations

- One model, one dataset, one unlearning method, and one frozen hyperparameter configuration were studied.
- The A/B/C author assignment is fixed across seeds.
- Only three seeds were used.
- Some framework commits differ across run sessions; package versions are not fully pinned.
- The official evaluator covers only a subset of conditions and one seed.
- Official forget metrics include five untargeted `forget10` authors.
- The light evaluator differs from the official evaluator.
- ROUGE-L is sensitive to phrasing and is not a complete semantic measure.
- Recoverability measurements are not proof of parameter-level erasure or privacy.
- The mechanism behind the observed position pattern has not been isolated.
- JOINT and sequential conditions have matched optimizer-step counts, but different batch composition and optimization trajectories; forgetting levels are not matched.

## 10. Reproducibility boundary

The repository should be described according to what is actually present and tested. It may contain the original experiment code, configurations, raw predictions, analysis outputs, and plotting scripts, but this does not automatically mean a clean end-to-end GPU rerun has been verified.

Before claiming full reproducibility, confirm that:
1. all scripts referenced by the README exist in the repository;
2. the run launcher calls the correct single-condition driver with matching arguments;
3. analysis scripts regenerate the committed tables and figures from raw outputs;
4. required package versions and framework commits are documented;
5. no credentials, access tokens, or model-weight checkpoints are included.

If any of these have not been tested, state that the repository provides archived experiment artifacts and analysis code, while a clean end-to-end GPU rerun remains unverified.

## 11. Responsible AI interpretation

Deletion-request evaluation should consider more than whether a single forget-set score falls. It should also examine later recoverability of previously targeted answers and utility on non-target data. This project provides a controlled measurement in one benchmark setting; it does not establish complete deletion, privacy, or safety guarantees.