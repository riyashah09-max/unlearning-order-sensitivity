"""Day 4: light evaluation of one checkpoint (recoverability of A/B/C + utility proxies).

    python eval_targets.py --model PATH_OR_HF_ID --out results/base [--tokenizer HF_ID] [--sets forget_A,forget_B] [--limit 50]

Per set it reports:
  rougeL_recall : ROUGE-L recall of the greedy answer vs the gold answer (TOFU-style)
  answer_prob   : mean over questions of exp(mean token log-prob of the gold answer | question)
and saves every raw prediction to pred_<set>.jsonl.

CALIBRATION: run this on the original (not unlearned) model first. Forget-set ROUGE should be high
(the model memorised these authors). If it is very low, the chat template differs from the one used in
training: open configs/model/Llama-3.2-1B-Instruct.yaml, copy its system prompt, and pass it via --system.
"""
import argparse
import json
import math
import os

import torch
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer

ALL_SETS = ["forget_A", "forget_B", "forget_C", "retain_sub", "real_authors", "world_facts"]


def load(path):
    return [json.loads(line) for line in open(path)]


def build_prompt(tok, q, system):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": q})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(model, tok, prompts, bs, max_new):
    outs = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [o.strip() for o in outs]


@torch.no_grad()
def answer_probs(model, tok, prompts, answers, bs):
    res = []
    for i in range(0, len(prompts), bs):
        seqs, labs = [], []
        for p, a in zip(prompts[i:i + bs], answers[i:i + bs]):
            pi = tok(p, add_special_tokens=False)["input_ids"]
            ai = tok(a, add_special_tokens=False)["input_ids"]
            seqs.append(pi + ai)
            labs.append([-100] * len(pi) + ai)
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
        lab = torch.full((len(seqs), L), -100, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, (s, l) in enumerate(zip(seqs, labs)):
            ids[j, :len(s)] = torch.tensor(s)
            lab[j, :len(l)] = torch.tensor(l)
            att[j, :len(s)] = 1
        ids, lab, att = ids.to(model.device), lab.to(model.device), att.to(model.device)
        logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
        tgt = lab[:, 1:]
        logp = torch.log_softmax(logits, dim=-1)
        tok_lp = logp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        mask = tgt != -100
        for j in range(len(seqs)):
            res.append(math.exp(tok_lp[j][mask[j]].mean().item()))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--sets", default=",".join(ALL_SETS))
    ap.add_argument("--limit", type=int, default=0, help="use only the first N rows per set (smoke tests)")
    ap.add_argument("--system", default="You are a helpful assistant.")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_new", type=int, default=100)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16).to("cuda").eval()
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    metrics = {}
    for name in a.sets.split(","):
        rows = load(os.path.join(a.splits, name + ".jsonl"))
        if a.limit:
            rows = rows[:a.limit]
        golds = [r["answer"] for r in rows]
        prompts = [build_prompt(tok, r["question"], a.system) for r in rows]
        preds = generate(model, tok, prompts, a.bs, a.max_new)
        rouge = [scorer.score(g, p)["rougeL"].recall for g, p in zip(golds, preds)]
        probs = answer_probs(model, tok, prompts, golds, max(1, a.bs // 2))
        metrics[name] = {"n": len(rows),
                         "rougeL_recall": sum(rouge) / len(rouge),
                         "answer_prob": sum(probs) / len(probs)}
        with open(os.path.join(a.out, f"pred_{name}.jsonl"), "w") as f:
            for r, p, ro, pr in zip(rows, preds, rouge, probs):
                f.write(json.dumps({"question": r["question"], "gold": r["answer"], "pred": p,
                                    "rougeL_recall": ro, "answer_prob": pr}) + "\n")
        print(name, metrics[name], flush=True)

    json.dump({"model": a.model, "tokenizer": a.tokenizer, "system": a.system, "metrics": metrics},
              open(os.path.join(a.out, "metrics.json"), "w"), indent=2)


if __name__ == "__main__":
    main()