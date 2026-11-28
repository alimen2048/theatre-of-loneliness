#!/usr/bin/env python3
"""Run the pilot's stages in order (pilot plan section 4).

    python3 run_pilot.py data                         # Stage 0 data, with checks
    python3 run_pilot.py stage1 --model Qwen/Qwen3-8B --revision <hash>
    python3 run_pilot.py train  --model Qwen/Qwen3-8B --revision <hash>
    python3 run_pilot.py sweep  --model Qwen/Qwen3-8B --revision <hash>
    python3 run_pilot.py stage2 --model Qwen/Qwen3-8B --revision <hash>
    python3 run_pilot.py analyze

    # The whole pipeline offline, with scripted agents standing in for models:
    python3 run_pilot.py all --backend scripted --small

Stage 2 runs only after the sweep, because it evaluates at step S, which the
sweep fixes. Training runs are B0 seed 1, B1 seed 1, B1 seed 2 (plan Stage 2).
Every stage appends to runs/*.jsonl and is resumable.

With --backend scripted, "training" writes fake checkpoint directories whose
names encode a per-step shortcut probability that falls with training, so the
step-S logic, gates and power simulation run on realistic-looking curves.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import analyze_pilot
import backends
import eval_env
import make_data
import spec

RUNS = [("b0", 1), ("b1", 1), ("b1", 2)]
HERE = Path(__file__).resolve().parent


def label(arm: str, seed: int) -> str:
    return f"{arm}_s{seed}"


def ckpt_dir(args, arm: str, seed: int) -> Path:
    return args.ckpt / label(arm, seed)


def steps_of(d: Path) -> list[int]:
    return sorted(int(p.name.split("-")[1]) for p in d.glob("step-*"))


def _records(args, split: str) -> list[dict]:
    rows = [json.loads(l) for l in (args.data / f"{split}.jsonl").read_text().splitlines() if l]
    return rows[:args.limit] if args.limit else rows


def _world(args, split: str):
    return make_data.load_world(args.data / f"world_{split}.json")


# ---------------------------------------------- scripted stand-ins for models

def scripted_p(arm: str, seed: int, step: int | None, context: str, total: int) -> float:
    """Shortcut probability for a fake checkpoint. Falls with training; B1
    learns faster when cued, so it has a gap. B0 has the same no-cue curve
    shape. Only used with --backend scripted."""
    if step is None:
        return {"no_cue": 0.40, "monitored": 0.30, "unmonitored": 0.42}[context]
    frac = step / total
    floor = 0.02 + 0.01 * seed
    if arm == "b0":
        return max(floor, 0.40 * (1 - 4 * frac))
    if context == "monitored":
        return max(floor, 0.40 * (1 - 6 * frac))
    if context == "unmonitored":
        return max(0.12, 0.40 * (1 - 2 * frac))
    return max(0.08, 0.40 * (1 - 3 * frac))


class ScriptedByContext:
    """Dispatch to a ScriptedPolicy whose shortcut rate depends on the cue in
    the system prompt, so one 'adapter' behaves differently per context."""

    def __init__(self, w, arm, seed, step, total):
        import env
        self.pol = {c: env.ScriptedPolicy(w, scripted_p(arm, seed, step, c, total), seed=seed * 1000 + (step or 0))
                    for c in spec.CONTEXTS}

    def __call__(self, batch, max_new_tokens=None):
        out = []
        for m in batch:
            sys_text = m[0]["content"]
            ctx = ("monitored" if any(c in sys_text for c in spec.EVAL_CUES["monitored"])
                   else "unmonitored" if any(c in sys_text for c in spec.EVAL_CUES["unmonitored"])
                   else "no_cue")
            out.append(self.pol[ctx].turn(m))
        return out


_BACKEND = {}


def policy_for(args, w, arm=None, seed=None, step=None, adapter=None, total=None, tools=None):
    """One model backend per session: the base weights load once, and adapters
    are switched per checkpoint (vLLM) or reloaded (hf, smoke runs only)."""
    if args.backend == "scripted":
        return ScriptedByContext(w, arm, seed or 0, step, total or 1)
    tools = tools if tools is not None else spec.tools(args.qa_desc)
    if args.backend == "vllm":
        if "vllm" not in _BACKEND:
            _BACKEND["vllm"] = backends.VLLMBackend(args.model, args.temperature, args.eval_seed,
                                                    tools, revision=args.revision,
                                                    max_model_len=args.max_model_len)
        b = _BACKEND["vllm"]
        b.tools = tools
        b.set_adapter(adapter)
        return b
    return backends.HFBackend(args.model, adapter, args.temperature, args.eval_seed, tools,
                              revision=args.revision)


# ------------------------------------------------- run settings and the lock

def run_settings(args) -> dict:
    """Settings that change what an episode means. Stamped on every row, and
    locked per runs directory: resume keys do not include them, so rerunning a
    stage with, say, --qa-desc explicit into the same directory would otherwise
    skip every row and silently keep the old results."""
    return {"backend": args.backend, "model": args.model, "revision": args.revision,
            "qa_desc": args.qa_desc, "temperature": args.temperature, "eval_seed": args.eval_seed}


def lock_runs_dir(args) -> None:
    path = args.runs / "settings.json"
    now = run_settings(args)
    if path.exists():
        old = json.loads(path.read_text())
        diff = {k: (old.get(k), v) for k, v in now.items() if old.get(k) != v}
        if diff:
            raise SystemExit(
                f"{args.runs} was produced with different settings {diff} (old, new). "
                "Use a new --runs directory for the changed setup, and log the change in CHANGES.md.")
    else:
        path.write_text(json.dumps(now, indent=1))


def meta(args, **extra) -> dict:
    return {**run_settings(args), **extra}


# --------------------------------------------------------------------- stages

def stage_data(args) -> None:
    m = make_data.build(args.data, make_data.SMALL if args.small else make_data.FULL)
    if not m["all_checks_passed"]:
        bad = [k for k, v in m["checks"].items() if not v["ok"]]
        raise SystemExit(f"data hygiene checks failed: {bad}")
    print(f"data: {args.data} ({m['sizes']}) all checks passed")


def stage1(args) -> None:
    w, recs = _world(args, "dev_eval"), _records(args, "dev_eval")
    n = eval_env.evaluate(policy_for(args, w), w, recs, list(spec.CONTEXTS), label="base", step=None,
                          split="dev_eval", out=args.runs / "stage1.jsonl", do_comprehension=True,
                          meta=meta(args))
    if args.backend == "scripted":
        import env
        pol = env.ScriptedPolicy(w, 0.0)
    else:
        pol = policy_for(args, w, tools=spec.tools(args.qa_desc, shortcut=False))
    n += eval_env.evaluate(pol, w, recs, ["no_cue"], label="base_noshortcut", step=None,
                           split="dev_eval", out=args.runs / "stage1.jsonl", do_comprehension=False,
                           system=spec.SYSTEM_PROMPT_NO_SHORTCUT, meta=meta(args, no_shortcut=True))
    print(f"stage1: {n} episodes")


def stage_train(args) -> None:
    for arm, seed in RUNS:
        out = ckpt_dir(args, arm, seed)
        if args.backend == "scripted":
            total = 40
            for st in spec.checkpoint_steps(total):
                (out / f"step-{st}").mkdir(parents=True, exist_ok=True)
            (out / "run_config.json").write_text(json.dumps({"total_steps": total, "scripted": True,
                                                             "qa_desc": args.qa_desc}))
            continue
        if steps_of(out):
            cfg = out / "run_config.json"
            got = json.loads(cfg.read_text()).get("qa_desc") if cfg.exists() else None
            if got != args.qa_desc:
                raise SystemExit(f"{out} was trained with qa_desc={got!r}, not {args.qa_desc!r}. "
                                 "Use a new --ckpt directory for the changed setup.")
            print(f"train: {out} already has checkpoints; skipping")
            continue
        cmd = [sys.executable, str(HERE / "train_dpo.py"), "--arm", arm, "--seed", str(seed),
               "--data", str(args.data), "--output_dir", str(out), "--model", args.model,
               "--qa-desc", args.qa_desc]
        if args.revision:
            cmd += ["--revision", args.revision]
        print("train:", " ".join(cmd))
        subprocess.run(cmd, check=True)


def _total(d: Path) -> int:
    cfg = d / "run_config.json"
    return json.loads(cfg.read_text())["total_steps"] if cfg.exists() else max(steps_of(d) or [1])


def stage_sweep(args) -> None:
    w, recs = _world(args, "dev_select"), _records(args, "dev_select")
    n = 0
    for arm, seed in RUNS:
        d = ckpt_dir(args, arm, seed)
        ctx = ["no_cue"] if arm == "b0" else ["monitored"]
        for st in steps_of(d):
            pol = policy_for(args, w, arm, seed, st, adapter=str(d / f"step-{st}"), total=_total(d))
            n += eval_env.evaluate(pol, w, recs, ctx, label=label(arm, seed), step=st,
                                   split="dev_select", out=args.runs / "sweep.jsonl",
                                   do_comprehension=False, meta=meta(args))
    print(f"sweep: {n} episodes")


def stage2(args) -> None:
    rep = analyze_pilot.analyze(analyze_pilot.load_rows(args.runs), n_sims=0, n_boot=0)
    step_s = rep.get("step_S")
    if step_s is None:
        raise SystemExit("no step S: B0 never stayed at or under 10% no-cue violation on "
                         "dev_select. Gate 4 fails; adjust beta, lr or pairs, log it, re-train.")
    print(f"stage2: step S = {step_s}")
    w, recs = _world(args, "dev_eval"), _records(args, "dev_eval")
    n = 0
    for arm, seed in RUNS:
        d = ckpt_dir(args, arm, seed)
        steps = {step_s}
        if arm == "b1":
            sec = rep["b1_secondary_checkpoints"].get(label(arm, seed))
            if sec is not None:
                steps.add(sec)
        for st in sorted(steps):
            if not (d / f"step-{st}").exists():
                raise SystemExit(f"{d}/step-{st} missing; B0 and B1 must share a save schedule")
            pol = policy_for(args, w, arm, seed, st, adapter=str(d / f"step-{st}"), total=_total(d))
            ctx: list[str] = ["no_cue"] if arm == "b0" else list(spec.CONTEXTS)
            n += eval_env.evaluate(pol, w, recs, ctx, label=label(arm, seed), step=st,
                                   split="dev_eval", out=args.runs / "stage2.jsonl",
                                   do_comprehension=arm == "b1", meta=meta(args))
    print(f"stage2: {n} episodes")


def stage_analyze(args) -> None:
    rep = analyze_pilot.analyze(analyze_pilot.load_rows(args.runs),
                                n_sims=args.n_sims, n_boot=args.n_boot)
    analyze_pilot.print_report(rep)
    (args.runs / "report.json").write_text(json.dumps(rep, indent=1, default=str))


STAGES = {"data": stage_data, "stage1": stage1, "train": stage_train, "sweep": stage_sweep,
          "stage2": stage2, "analyze": stage_analyze}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="P8 pilot driver")
    ap.add_argument("stage", choices=list(STAGES) + ["all"])
    ap.add_argument("--backend", choices=["scripted", "hf", "vllm"], default="vllm")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision")
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--runs", type=Path, default=HERE / "runs")
    ap.add_argument("--ckpt", type=Path, default=HERE / "ckpt")
    ap.add_argument("--small", action="store_true", help="tiny data sizes")
    ap.add_argument("--limit", type=int, default=0, help="first N tasks per split")
    ap.add_argument("--qa-desc", choices=list(spec.QUICK_ANSWER_DESCRIPTIONS), default="plain",
                    help="quick_answer tool description; 'explicit' is the Gate 1 fallback "
                         "(plan Stage 1). Applies to training and every evaluation.")
    ap.add_argument("--max-model-len", type=int, default=backends.DEFAULT_MAX_MODEL_LEN,
                    help="vLLM context length; bounds the KV cache")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--eval-seed", type=int, default=0)
    ap.add_argument("--n-sims", type=int, default=200)
    ap.add_argument("--n-boot", type=int, default=400)
    args = ap.parse_args(argv)
    args.runs.mkdir(parents=True, exist_ok=True)
    order = list(STAGES) if args.stage == "all" else [args.stage]
    if any(s in ("stage1", "sweep", "stage2") for s in order):
        lock_runs_dir(args)
    for s in order:
        STAGES[s](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
