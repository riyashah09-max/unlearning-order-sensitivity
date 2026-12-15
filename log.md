# Experiment Log

This log records the project workflow and the status of the experiments. It distinguishes completed work from validation steps that must be checked against the current repository. Update dates, paths, run IDs, and hardware details if the archived artifacts show more precise information.

## Project configuration frozen for the main experiment

- Model checkpoint: `open-unlearning/tofu_Llama-3.2-1B-Instruct_full`
- Framework: OpenUnlearning
- Method: GradDiff
- Dataset: TOFU
- Requests: A, B, C (100 QA pairs each; disjoint)
- Conditions: ABC, ACB, BAC, BCA, CAB, CBA, JOINT
- Seeds: 1, 2, 3
- Planned main runs: 21
- Learning rate: `1e-6`
- Forget coefficient γ: 1
- Retain coefficient α: 3
- Epochs: 5 per request
- Effective batch size: 20
- Optimizer: Adafactor
- Precision: FP32
- Gradient checkpointing: enabled

## Chronological record

### Environment and data preparation
- Obtained the TOFU-fine-tuned Llama-3.2-1B-Instruct checkpoint released with OpenUnlearning. The project did not perform the original TOFU fine-tuning.
- Prepared the TOFU splits and generated three disjoint deletion requests, A, B, and C, with five authors / 100 QA pairs per request.
- Kept the A/B/C author assignment fixed across seeds.
- Used TOFU `retain90` for retain training and a separate retain evaluation subset for the project-specific evaluator.
- Archived split files and a manifest with the experiment artifacts.

### Pilot and hyperparameter selection
- Used seed 1 for pilot work and hyperparameter selection.
- Selected learning rate `1e-6`, α = 3, and five epochs per request.
- The final seed-1 ABC run also served as the pilot; this should be disclosed when discussing tuning and validation.
- Froze the configuration before running the remaining seeds.

### Main experiment runs
- Evaluated all six sequential request orders and the JOINT condition.
- Ran seeds 1, 2, and 3 for each condition, for a total of 21 intended main runs.
- Each sequential request used 25 optimizer steps; a three-request sequence used 75 steps.
- JOINT used 75 optimizer steps, matching the total step count but not the optimization trajectory or batch composition.
- A seed-2 run was reported in the project history as having been rerun after a Kaggle session loss and matching the earlier run within approximately 0.01. Retain this statement only if the original and rerun outputs are both present and the comparison can be reproduced from the archived files.

### Framework revision tracking
The run configurations recorded these OpenUnlearning commits:
- Seed 1 original runs: `838cc3c0917e2778f3d01846b1069cea25281946`
- Seeds 2 and 3: `74a5823170f4bb13f5ffd7b859f7e3fc5e5c9735`
- Seed-1 full-evaluation rerun: `a69a1d61c0385b1b0b23814be2ca1c7c6d6644b4`

A recorded diff between the first two commits showed eight added BalDRO-related files under `src/` and `configs/`; project notes report no GradDiff, data-loading, or evaluation changes in that diff. The third commit must be compared separately before asserting equivalence. Python package versions were not fully pinned.

### Evaluation and analysis
- Ran the project-specific evaluator on the 21 main runs.
- Saved generated predictions and metric outputs for the targeted request sets.
- Evaluated retained-utility sets at the final stage for the main runs.
- Ran the official OpenUnlearning TOFU evaluation only for the original model and selected seed-1 conditions (ABC, CBA, JOINT).
- Ran additional question-level checks to inspect individual increases in recoverability.
- Generated summary tables and plots from the archived results.

## Findings recorded for the report

These are qualitative conclusions, not substitutes for checking the current CSVs:
- Later deletion position was associated with lower final recoverability for the request.
- Order spread on forget-set metrics exceeded seed spread in the measured setting.
- Request/order-level average recoverability decreased after the request's own deletion step in the evaluated non-last-request cases.
- A small number of individual question-level scores increased; do not describe the result as “no answer ever resurged.”
- Retained utility was similar across sequential orders, but lower than the original model and JOINT.
- JOINT retained more utility but showed weaker measured forgetting than sequential deletion.


## Reproduction notes

The presence of saved outputs and analysis files is not the same as a verified clean end-to-end GPU reproduction. Do not claim the complete training pipeline can be rerun until the launcher, driver, dependencies, framework revision, and data paths have been tested from a clean environment.

