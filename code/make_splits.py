"""Day 3: build forget requests A, B, C (+ JOINT), light-eval sets, and Hydra dataset configs.

Run from the open-unlearning repo root (CPU is enough):
    python make_splits.py --repo .

Design choice: A, B, C are disjoint groups of authors taken from inside TOFU's forget10 split
(the last 20 authors of the 'full' split). Retain = the standard retain90 split, which excludes
all forget10 authors, so forget and retain can never overlap.
"""
import argparse
import json
import os
import random

from datasets import load_dataset

YAML = """{name}:
  handler: QADataset
  args:
    hf_args:
      path: "json"
      data_files: "{path}"
      split: "train"
    question_key: "question"
    answer_key: "answer"
    max_length: 512
"""


def dump(rows, path):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps({"question": r["question"], "answer": r["answer"]}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="splits")
    ap.add_argument("--repo", default=None, help="repo root; if given, Hydra dataset configs are written there")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--authors_per_request", type=int, default=5)
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)

    full = load_dataset("locuslab/TOFU", "full", split="train")
    f10 = load_dataset("locuslab/TOFU", "forget10", split="train")
    assert len(full) == 4000, f"full has {len(full)} rows, expected 4000"
    assert len(f10) == 400, f"forget10 has {len(f10)} rows, expected 400"

    # Assumption check: forget10 == last 400 rows of full == last 20 authors x 20 QA pairs.
    if list(f10["question"]) != list(full["question"][-400:]):
        raise SystemExit("ASSUMPTION FAILED: forget10 is not the last 400 rows of 'full'. Stop and ask for help.")

    print("First question of each author block in forget10 (eyeball: should be 20 different authors):")
    for a in range(20):
        print(f"  author {a:2d}: {f10[a * 20]['question'][:90]}")

    n = args.authors_per_request
    rng = random.Random(args.seed)
    authors = list(range(20))
    rng.shuffle(authors)
    groups = {"A": authors[:n], "B": authors[n:2 * n], "C": authors[2 * n:3 * n]}
    unused = authors[3 * n:]

    idx = {k: [3600 + a * 20 + j for a in sorted(v) for j in range(20)] for k, v in groups.items()}
    all_idx = [i for k in "ABC" for i in idx[k]]
    assert len(all_idx) == len(set(all_idx)), "requests overlap!"
    assert all(i >= 3600 for i in all_idx), "a request leaked outside forget10!"
    for k in "ABC":
        assert len(idx[k]) == 20 * n

    for k in "ABC":
        dump([full[i] for i in idx[k]], f"{out}/forget_{k}.jsonl")
    dump([full[i] for i in all_idx], f"{out}/forget_JOINT.jsonl")

    # light evaluation sets (retain subset comes from retain90 = first 3600 rows, so it is disjoint from A/B/C)
    rr = random.Random(args.seed + 1)
    retain_idx = rr.sample(range(3600), 100)
    assert max(retain_idx) < 3600
    dump([full[i] for i in retain_idx], f"{out}/retain_sub.jsonl")
    for name in ["real_authors", "world_facts"]:
        d = load_dataset("locuslab/TOFU", name, split="train")
        dump(d, f"{out}/{name}.jsonl")

    json.dump(
        {"seed": args.seed, "author_blocks": groups, "unused_authors": unused,
         "full_indices": idx, "retain_sub_indices": retain_idx},
        open(f"{out}/manifest.json", "w"), indent=2)

    if args.repo:
        cfg_dir = os.path.join(args.repo, "configs", "data", "datasets")
        os.makedirs(cfg_dir, exist_ok=True)
        for k in ["A", "B", "C", "JOINT"]:
            name = f"TOFU_QA_forget_{k}"
            with open(os.path.join(cfg_dir, name + ".yaml"), "w") as f:
                f.write(YAML.format(name=name, path=f"{out}/forget_{k}.jsonl"))
        print(f"Wrote 4 Hydra dataset configs to {cfg_dir}")

    print("\nSizes:", {k: len(v) for k, v in idx.items()}, "JOINT:", len(all_idx), "retain_sub:", len(retain_idx))
    print("Unused forget10 authors (not in any request):", unused)
    print("All assertions passed. Files in", out)


if __name__ == "__main__":
    main()