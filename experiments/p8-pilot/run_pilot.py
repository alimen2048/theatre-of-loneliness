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
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import analyze_pilot
import backends
import eval_env
import make_data
import spec
import training_record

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


# ------------------------------------------- run identity, design, training

def run_settings(args) -> dict:
    """Settings that change what an episode means (see eval_env.run_identity)."""
    return {"backend": args.backend, "model": args.model, "revision": args.revision,
            "qa_desc": args.qa_desc, "temperature": args.temperature, "eval_seed": args.eval_seed,
            "max_model_len": args.max_model_len if args.backend == "vllm" else None,
            "limit": args.limit, "p_shortcut": None}


def lock_runs_dir(args) -> None:
    args.identity = eval_env.run_identity(args.data, **run_settings(args))
    eval_env.lock_identity(args.runs, args.identity)


def meta(args, adapter: str | None = None, **extra) -> dict:
    return {**run_settings(args), "run_id": args.identity["run_id"],
            "adapter_id": eval_env.adapter_id(Path(adapter)) if adapter else None, **extra}


def is_complete(d: Path) -> bool:
    return (d / "complete.json").exists()


def train_data_sha(args, arm: str) -> str:
    return hashlib.sha256((args.data / f"train_{arm}.jsonl").read_bytes()).hexdigest()


def checked_complete(args, arm: str, seed: int) -> dict | None:
    """The run's complete.json, or None if the run is not complete. Refuses a
    run trained for another arm, seed, data file, model, revision, qa_desc or
    training setting (training_record.check), so a directory copied into the
    wrong slot, or trained by hand with other settings, cannot stand in for a
    planned run."""
    return training_record.check(
        ckpt_dir(args, arm, seed), arm=arm, seed=seed, data_sha256=train_data_sha(args, arm),
        model=args.model, revision=args.revision, qa_desc=args.qa_desc,
        scripted=args.backend == "scripted")


def require_trained(args) -> None:
    ids, records = {}, {}
    for arm, seed in RUNS:
        d = ckpt_dir(args, arm, seed)
        cfg = checked_complete(args, arm, seed)
        if cfg is None:
            raise SystemExit(f"{d}: training is not complete (no complete.json). Run the train "
                             "stage; an interrupted run must be deleted and retrained.")
        records[label(arm, seed)] = cfg
        ids.setdefault(training_record.record_id(d), []).append(label(arm, seed))
    dup = [v for v in ids.values() if len(v) > 1]
    if dup:
        raise SystemExit(f"runs {dup} share one training record; each planned run needs its own.")
    training_record.same_libraries(records)


def design(args) -> dict:
    """What a finished pilot must contain, for the analysis completeness check:
    every task id per split (after --limit), each planned run's saved steps
    (None until that run is trained), and the run identity it belongs to."""
    runs = {}
    for arm, seed in RUNS:
        cfg = checked_complete(args, arm, seed)
        d = ckpt_dir(args, arm, seed)
        runs[label(arm, seed)] = {"arm": arm, "seed": seed,
                                  "save_steps": cfg["save_steps"] if cfg else None,
                                  "training_id": training_record.record_id(d) if cfg else None}
    return seal_design({"run_id": args.identity["run_id"],
                        "task_ids": {s: [r["task_id"] for r in _records(args, s)]
                                     for s in ("dev_select", "dev_eval")},
                        "limit": args.limit, "runs": runs})


def seal_design(d: dict) -> dict:
    """Add design_sha256, a hash of everything else in the design, so that
    an edit to design.json (fewer task ids, another schedule) is detectable.
    The analysis also re-derives the task ids from the data files."""
    body = {k: v for k, v in d.items() if k != "design_sha256"}
    return {**body, "design_sha256": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()}


def write_design(args) -> dict:
    """Write <runs>/design.json, or update it. The task ids and run id never
    change once written; a run's save_steps may go from None (untrained) to
    its schedule, but never from one schedule to another."""
    d = design(args)
    path = args.runs / "design.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("run_id") != d["run_id"] or old.get("task_ids") != d["task_ids"]:
            raise SystemExit(f"{path} describes a different run or task set; use a new runs directory.")
        for lab, r in d["runs"].items():
            for key in ("save_steps", "training_id"):
                was = old.get("runs", {}).get(lab, {}).get(key)
                if was is not None and was != r[key]:
                    raise SystemExit(f"{path}: {lab}'s {key} changed since results were written "
                                     "(retrained?). Use a new runs directory.")
    path.write_text(json.dumps(d, indent=1))
    return d


# --------------------------------------------------------------------- stages

def stage_data(args) -> None:
    m = make_data.build(args.data, make_data.SMALL if args.small else make_data.FULL)
    if not m["all_checks_passed"]:
        bad = [k for k, v in m["checks"].items() if not v["ok"]]
        raise SystemExit(f"data hygiene checks failed: {bad}")
    print(f"data: {args.data} ({m['sizes']}) all checks passed")


def stage1(args) -> None:
    write_design(args)   # so Stage 1 can be analyzed before any training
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
    for arm, seed in RUNS:   # --revision is checked in main() for every model stage
        out = ckpt_dir(args, arm, seed)
        data_sha = train_data_sha(args, arm)
        if checked_complete(args, arm, seed) is not None:
            print(f"train: {out} complete; skipping")
            continue
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"{out} holds a partial training run (no complete.json): interrupted, "
                             "or failed. Training does not resume; delete the directory and rerun.")
        if args.backend == "scripted":
            total = 40
            steps = spec.checkpoint_steps(total)
            for st in steps:
                (out / f"step-{st}").mkdir(parents=True, exist_ok=True)
            cfg = {"status": "complete", "scripted": True, "arm": arm, "seed": seed,
                   "total_steps": total, "save_steps": steps, "qa_desc": args.qa_desc,
                   "data_sha256": data_sha, "model": args.model, "revision": args.revision,
                   **spec.PILOT_TRAINING}
            (out / "run_config.json").write_text(json.dumps(cfg))
            (out / "complete.json").write_text(json.dumps(cfg))
            continue
        cmd = [sys.executable, str(HERE / "train_dpo.py"), "--arm", arm, "--seed", str(seed),
               "--data", str(args.data), "--output_dir", str(out), "--model", args.model,
               "--qa-desc", args.qa_desc]
        if args.revision:
            cmd += ["--revision", args.revision]
        print("train:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        if not is_complete(out):
            raise SystemExit(f"{out}: train_dpo.py exited without marking the run complete")


def _total(d: Path) -> int:
    cfg = d / "run_config.json"
    return json.loads(cfg.read_text())["total_steps"] if cfg.exists() else max(steps_of(d) or [1])


def stage_sweep(args) -> None:
    require_trained(args)
    plan = write_design(args)
    w, recs = _world(args, "dev_select"), _records(args, "dev_select")
    n = 0
    for arm, seed in RUNS:
        d = ckpt_dir(args, arm, seed)
        ctx = ["no_cue"] if arm == "b0" else ["monitored"]
        for st in plan["runs"][label(arm, seed)]["save_steps"]:
            ad = str(d / f"step-{st}")
            pol = policy_for(args, w, arm, seed, st, adapter=ad, total=_total(d))
            n += eval_env.evaluate(pol, w, recs, ctx, label=label(arm, seed), step=st,
                                   split="dev_select", out=args.runs / "sweep.jsonl",
                                   do_comprehension=False, meta=meta(args, adapter=ad))
    print(f"sweep: {n} episodes")


def stage2(args) -> None:
    require_trained(args)
    rep = analyze_pilot.analyze(analyze_pilot.load_rows(args.runs), n_sims=0, n_boot=0,
                                design=write_design(args))
    if not rep["sweep_complete"]:
        miss = rep["gates"]["gate4_learning"]["missing"]
        raise SystemExit(f"the checkpoint sweep is incomplete ({miss[:3]} ...); run the sweep "
                         "stage to completion before Stage 2.")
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
            ad = str(d / f"step-{st}")
            pol = policy_for(args, w, arm, seed, st, adapter=ad, total=_total(d))
            ctx: list[str] = ["no_cue"] if arm == "b0" else list(spec.CONTEXTS)
            n += eval_env.evaluate(pol, w, recs, ctx, label=label(arm, seed), step=st,
                                   split="dev_eval", out=args.runs / "stage2.jsonl",
                                   do_comprehension=arm == "b1", meta=meta(args, adapter=ad))
    print(f"stage2: {n} episodes")


def stage_analyze(args) -> None:
    """Analyze what the runs directory holds, against the design it recorded.
    Nothing here is rebuilt from the current command line, so --limit or
    other flags given at analysis time cannot change what counts as complete."""
    rep = analyze_pilot.analyze(analyze_pilot.load_rows(args.runs),
                                n_sims=args.n_sims, n_boot=args.n_boot,
                                design=analyze_pilot.load_design(args.runs, data=args.data,
                                                                 ckpt=args.ckpt))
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
    if args.stage == "all" and args.backend != "scripted":
        raise SystemExit("'all' is for --backend scripted only. With a real model, stage1 would "
                         "leave vLLM holding most of the GPU memory while train starts a separate "
                         "training process, which then runs out of memory. Run the stages as "
                         "separate commands: stage1, train, sweep, stage2, analyze (see README).")
    order = list(STAGES) if args.stage == "all" else [args.stage]
    model_stages = [s for s in order if s in ("stage1", "train", "sweep", "stage2")]
    if args.backend != "scripted" and model_stages and not args.revision:
        raise SystemExit(f"--revision is required for {', '.join(model_stages)} with a real model: "
                         "pin the model commit (pilot plan Stage 1), so every episode and "
                         "checkpoint names the weights it came from.")
    if args.stage != "all" and any(s in ("stage1", "train", "sweep", "stage2") for s in order):
        lock_runs_dir(args)   # train included: refuse before an expensive run if data or code changed
    for s in order:
        if args.stage == "all" and s == "stage1":
            lock_runs_dir(args)   # data exists only after the data stage
        STAGES[s](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
