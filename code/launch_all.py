"""Day 6: run many (order, seed) conditions one after another. Safe to restart: finished runs are skipped.

    python launch_all.py --seeds 1 --epochs 5 --lr 1e-5
    python launch_all.py --seeds 1,2 --orders ABC,JOINT --epochs 5 --lr 1e-5 --gpu 1   # pin to GPU 1

Use the SAME --epochs/--lr (the values frozen after the pilot) for every call.
"""
import argparse
import os
import subprocess
import sys
import time

ALL = ["ABC", "ACB", "BAC", "BCA", "CAB", "CBA", "JOINT"]


def finished(results, order, seed):
    steps = ["JOINT"] if order == "JOINT" else list(order)
    last = f"step{len(steps)}_{steps[-1]}"
    return os.path.exists(os.path.join(results, f"{order}_seed{seed}", last, "metrics.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--orders", default=",".join(ALL))
    ap.add_argument("--epochs", type=float, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--gpu", default=None, help="value for CUDA_VISIBLE_DEVICES, e.g. 0 or 1")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    ap.add_argument("--split_gpus", action="store_true")
    ap.add_argument("--extra", default="", help="extra Hydra overrides (one quoted string), passed to every run")
    a = ap.parse_args()

    env = dict(os.environ)
    if a.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = a.gpu

    todo = [(o, int(s)) for s in a.seeds.split(",") for o in a.orders.split(",")]
    for i, (o, s) in enumerate(todo, 1):
        if finished(a.results, o, s):
            print(f"[{i}/{len(todo)}] {o} seed{s}: already finished, skipping", flush=True)
            continue
        print(f"[{i}/{len(todo)}] {o} seed{s}: starting {time.strftime('%H:%M:%S')}", flush=True)
        cmd = [sys.executable, "run_sequence.py", "--order", o, "--seed", str(s),
               "--epochs", str(a.epochs), "--lr", str(a.lr), "--results", a.results]
        cmd += ["--precision", a.precision]
        if a.split_gpus:
            cmd.append("--split_gpus")
        if a.extra.strip():
            cmd += ["--extra", a.extra]
        if a.tokenizer:
            cmd += ["--tokenizer", a.tokenizer]
        t0 = time.time()
        r = subprocess.run(cmd, env=env)
        print(f"[{i}/{len(todo)}] {o} seed{s}: exit {r.returncode} after {(time.time() - t0) / 60:.1f} min", flush=True)
        if r.returncode != 0:
            raise SystemExit(f"Stopped: {o} seed{s} failed. Read {a.results}/{o}_seed{s}/log.txt, fix, and rerun this same command.")
    print("ALL REQUESTED RUNS FINISHED")


if __name__ == "__main__":
    main()