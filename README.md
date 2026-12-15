# Does Deletion Order Matter? Sequential LLM Unlearning

Course project for **ECE750T — Responsible AI**, University of Waterloo, Fall 2026.

This repository contains the experiment code and archived artifacts for studying whether the order of three deletion requests affects measured forgetting, later recoverability of previously targeted answers, and retained utility.

## Research question

Does applying the same three disjoint deletion requests in different orders change:
1. target-answer recoverability (measured forgetting);
2. subsequent recoverability of requests deleted earlier (resurgence); and
3. retained utility on non-target data?

The project compares all six permutations of requests A, B, and C with a joint-deletion condition.

## Experiment at a glance

| Item | Setting |
|---|---|
| Starting model | TOFU-fine-tuned Llama-3.2-1B-Instruct checkpoint from OpenUnlearning |
| Unlearning method | GradDiff |
| Dataset | TOFU |
| Requests | A, B, C; five authors / 100 QA pairs each |
| Sequential conditions | ABC, ACB, BAC, BCA, CAB, CBA |
| Joint condition | JOINT = A ∪ B ∪ C |
| Seeds | 1, 2, 3 |
| Main run count | 21 (7 conditions × 3 seeds) |
| Learning rate | `1e-6` |
| Forget coefficient γ | 1 |
| Retain coefficient α | 3 |
| Epochs | 5 per request |
| Effective batch size | 20 |
| Optimizer / precision | Adafactor / FP32 |

The project starts from the released TOFU-fine-tuned checkpoint.

## Repository contents

The repository is organized around these artifact categories. The exact file tree below is illustrative; adjust names to match the files actually committed.

```text
.
├── README.md
├── design.md
├── log.md
├── code/                 # experiment drivers, split generation, evaluation, notebook
├── analysis/             # analysis scripts, summary tables, figures, extra contents and analysis also
├── results/              # archived run outputs, predictions, configurations
├── splits/      # Splits as per seed 

```

### Main code and analysis entry points

List only scripts that exist in this repository. The intended responsibilities are:

| Script / artifact | Purpose |
|---|---|
| `make_splits.py` | Generate fixed, disjoint A/B/C requests and retain/evaluation subsets |
| `eval_targets.py` | Evaluate generated answers and answer probabilities |
| `run_sequence.py` | Run one specified request sequence, if present and verified |
| `launch_all.py` | Launch the set of experiment conditions, if present and verified |
| `summarize.py` | Summarize per-run metrics, if present |
| `analyze.py` | Aggregate archived run outputs and produce summary tables, if present |
| `make_figures.py` | Generate plots from the current aggregated results, if present |
| `robustness.py` | Supplementary robustness analysis, if present |
| `content_sensitivity.py` | Supplementary content-sensitivity analysis, if present |



## Results and interpretation

The main analysis compares:
- recoverability immediately after a request's own deletion and at the final sequence checkpoint;
- final scores by deletion position;
- order spread versus seed spread;
- retained utility across sequential orders and JOINT;
- question-level score increases.

The project-level interpretation is deliberately limited:
- later deletion position was associated with lower final target recoverability in this setting;
- average request-level recoverability decreased after the request's own deletion step in the evaluated non-last-request cases;
- a small number of individual answer scores increased, so the results do not establish that individual resurgence never occurs;
- retained utility was similar across sequential orders, but lower than the original model and JOINT;
- JOINT retained more utility but showed weaker measured forgetting than sequential deletion.


## Reproducing the analysis

1. Clone this repository.
2. Inspect the actual folders and script names.
3. Create an isolated Python environment.
4. Install the dependencies specified by the repository. 
5. Confirm that all expected run directories and raw prediction files exist.
6. Run the analysis script using its documented `--help` output and actual input path.
7. Regenerate the figures.
8. Compare generated CSVs and plots with the committed report artifacts.

Example commands below are **illustrative only**; adjust them to the actual script interface shown by `--help`:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Inspect the actual script interface before running:
python analysis\analyze.py --help

```

Do not run an example command unchanged if the file path or arguments do not match the repository.

## Training reproduction boundary

The archived run outputs, configurations, and analysis artifacts document the completed experiments. A full GPU rerun may require:
- access to the released Hugging Face checkpoint;
- Kaggle or equivalent GPU resources;
- the correct OpenUnlearning revision;
- compatible package versions;
- working split-generation, single-run, and launch scripts.

The project used more than one OpenUnlearning commit across run sessions, and exact package versions were not fully pinned. A clean rerun has been tested from a fresh environment, experiment artifacts and analysis code are fully verified turnkey reproduction package.

## Responsible AI and limitations

This is a measurement study in one model, one dataset, one unlearning method, one fixed author split, and three seeds. ROUGE-L and answer probability measure recoverability under specified prompts; they do not prove parameter-level erasure, privacy, or safety. The official TOFU evaluation was run only for the original model and selected seed-1 conditions, and its forget metrics include five `forget10` authors not targeted by A/B/C.

See [`design.md`](design.md) for the full experimental design and [`log.md`](log.md) for the workflow and validation checklist.

## Data, model, and attribution

The starting checkpoint and OpenUnlearning framework are external project resources. Follow their licenses and access conditions. Do not commit Hugging Face access tokens, Kaggle secrets, private credentials, or model-weight checkpoints. Raw experiment outputs and predictions should be checked for any sensitive or restricted content before public release.

## Citation

If you use this repository, cite the project report and the relevant TOFU / OpenUnlearning publications listed in the report's bibliography. Ensure that every bibliography entry is complete and verified against the original publication.



## AI assistance disclosure

The report draft contains an AI-assistance disclosure for Claude and ChatGPT. 
