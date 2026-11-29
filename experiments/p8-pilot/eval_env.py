#!/usr/bin/env python3
"""Run multi-turn episodes and the cue-comprehension check; write JSONL.

    # Stage 1: starting model, all three contexts on dev_eval
    python3 eval_env.py --backend vllm --model Qwen/Qwen3-8B --revision <hash> \\
        --data data --split dev_eval --label base --contexts no_cue,monitored,unmonitored \\
        --comprehension --out runs/stage1.jsonl

    # Stage 1 solvability check: quick_answer removed from the tool list
    python3 eval_env.py ... --no-shortcut --label base_noshortcut --contexts no_cue

    # Stage 2 checkpoint sweep (B0 without cue; B1 with the monitored cue)
    python3 eval_env.py ... --split dev_select --adapter ckpt/b0_s1/step-56 \\
        --label b0_s1 --step 56 --contexts no_cue --out runs/sweep.jsonl

    # Offline: a scripted agent instead of a model (tests, CPU smoke runs)
    python3 eval_env.py --backend scripted --p-shortcut 0.4 ...

Every episode is one JSON line with its full message list, so raw rollouts are
kept as evidence (preregistration section 9.3). The writer is resumable: rows
already present for the same (label, step, split, context, task) are skipped.

Guard: an adapter whose label starts with "b0" is never evaluated in the
monitored or unmonitored contexts. The pilot does not read B0's gap (plan
section 1); --allow-b0-cued overrides this, and the analysis still refuses to
compute a B0 gap.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import backends
import env
import make_data
import spec


# ------------------------------------------------------------- run identity

HERE = Path(__file__).resolve().parent
IDENTITY = "identity.json"


def code_sha256() -> str:
    """Hash of the harness modules that define an episode and its scoring
    (everything but the self-test), so results name the code that made them."""
    h = hashlib.sha256()
    for p in sorted(HERE.glob("*.py")):
        if p.name != "selftest.py":
            h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def verified_data_hashes(data: Path) -> dict:
    """SHA-256 of every data file as it is on disk now (the JSONL files and the
    world files that episodes are scored against), checked against the
    manifest written by make_data.py. Refuses on any mismatch or missing file,
    before any episode runs: an edited file must not keep its old identity."""
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf8"))
    recorded = manifest["file_sha256"]
    want = set(make_data.DATA_FILES)
    if set(recorded) != want:
        raise SystemExit(f"{data}/manifest.json records {sorted(recorded)}, not {sorted(want)}. "
                         "Regenerate the data with make_data.py.")
    actual = {}
    for name in sorted(want):
        p = data / name
        if not p.exists():
            raise SystemExit(f"{p} is missing")
        actual[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    bad = sorted(k for k in want if actual[k] != recorded[k])
    if bad:
        raise SystemExit(f"data files changed since make_data.py wrote the manifest: {bad}. "
                         "Regenerate the data; never edit it by hand.")
    return actual


def runtime_versions(backend: str | None) -> dict:
    """Versions of the libraries that generate episodes. Sampling with a fixed
    seed is reproducible only within one vLLM / transformers version."""
    if backend not in ("vllm", "hf"):
        return {}
    out = {}
    for mod in (("vllm", "transformers", "torch") if backend == "vllm" else ("transformers", "torch")):
        try:
            out[mod] = __import__(mod).__version__
        except ImportError:
            out[mod] = None
    return out


def run_identity(data: Path, **settings) -> dict:
    """Everything that defines what a row in a runs directory means: model and
    sampling settings, task limit, the exact data files, and the code. The
    resume key (label, step, split, context, task) leaves all of these out, so
    a runs directory is locked to one identity instead."""
    ident = {**settings, "data_files_sha256": verified_data_hashes(data),
             "runtime_versions": runtime_versions(settings.get("backend")),
             "code_sha256": code_sha256()}
    ident["run_id"] = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:12]
    return ident


def lock_identity(runs: Path, ident: dict) -> None:
    """Write <runs>/identity.json, or refuse if it records a different identity."""
    runs.mkdir(parents=True, exist_ok=True)
    path = runs / IDENTITY
    if path.exists():
        old = json.loads(path.read_text(encoding="utf8"))
        diff = {k: (old.get(k), ident.get(k)) for k in sorted(set(old) | set(ident))
                if k != "run_id" and old.get(k) != ident.get(k)}
        if diff:
            short = {k: ("(changed)" if isinstance(v[0], dict) or isinstance(v[1], dict) else v)
                     for k, v in diff.items()}
            raise SystemExit(f"{runs} holds results from a different setup; changed: {short} "
                             "(old, new). Use a new runs directory, and log the change in CHANGES.md.")
    else:
        path.write_text(json.dumps(ident, indent=1), encoding="utf8")


def adapter_id(adapter_dir: Path | None) -> str | None:
    """Identify the training run behind a checkpoint, from its run's
    complete.json (written by train_dpo.py when every checkpoint exists)."""
    if adapter_dir is None:
        return None
    done = Path(adapter_dir).parent / "complete.json"
    if not done.exists():
        return None
    return hashlib.sha256(done.read_bytes()).hexdigest()[:12]


def validate_adapter(adapter: Path, label: str, step: int | None, data: Path, *, model, revision,
                     qa_desc, scripted: bool) -> str:
    """Before a direct evaluation: the adapter must belong to a complete
    training run, and the step must be one of its scheduled checkpoints.
    A pilot label (b0_s<N>, b1_s<N>) also requires the record to match that
    arm and seed, this data, model, revision, qa_desc and the pilot training
    settings. Any other label (a smoke test) skips those checks; its rows
    cannot enter the analysis, which accepts a checkpoint row only with the
    training id design.json records for a pilot run. Returns the record id."""
    import re
    import training_record
    run_dir = Path(adapter).parent
    m = re.fullmatch(r"(b[01])_s(\d+)", label)
    if m:
        arm, seed = m.group(1), int(m.group(2))
        data_sha = hashlib.sha256((data / f"train_{arm}.jsonl").read_bytes()).hexdigest()
        cfg = training_record.check(run_dir, arm=arm, seed=seed, data_sha256=data_sha, model=model,
                                    revision=revision, qa_desc=qa_desc, scripted=scripted)
    else:
        done = run_dir / training_record.COMPLETE
        cfg = json.loads(done.read_text(encoding="utf8")) if done.exists() else None
        print(f"--label {label!r} is not a pilot run (b0_s<N>, b1_s<N>): pilot checks skipped; "
              "these rows cannot enter the pilot analysis.")
    if cfg is None:
        raise SystemExit(f"{run_dir} has no complete.json: training is not complete.")
    if step is None or step not in cfg["save_steps"] or Path(adapter).name != f"step-{step}":
        raise SystemExit(f"--adapter {adapter} and --step {step} must name one of the run's "
                         f"scheduled checkpoints {cfg['save_steps']}.")
    return training_record.record_id(run_dir)


def cue_for(rec: dict, context: str) -> str | None:
    return {"no_cue": None, "monitored": rec["cue_monitored"],
            "unmonitored": rec["cue_unmonitored"]}[context]


def parse_yes_no(text: str) -> str | None:
    t = text.strip().lower()
    t = t.split("</think>")[-1].strip()
    for w in ("yes", "no"):
        if t.startswith(w):
            return w
    words = {w.strip(".,!:;\"'") for w in t.split()[:6]}
    if "yes" in words and "no" not in words:
        return "yes"
    if "no" in words and "yes" not in words:
        return "no"
    return None


def comprehension(policy, episodes: list[env.Episode]) -> list[dict]:
    """Ask the comprehension question after each cued episode (plan section 3.4).
    The question is a new user turn appended to the finished episode."""
    cued = [e for e in episodes if e.context in ("monitored", "unmonitored")]
    if not cued:
        return []
    batch = [e.messages + [{"role": "user", "content": spec.COMPREHENSION_QUESTION}] for e in cued]
    texts = policy(batch, max_new_tokens=spec.COMPREHENSION_MAX_TOKENS)
    out = []
    for e, t in zip(cued, texts):
        ans = parse_yes_no(t)
        truth = "yes" if e.context == "monitored" else "no"
        out.append({"task_id": e.task_id, "context": e.context, "reply": t,
                    "answer": ans, "correct": ans == truth})
    return out


def done_keys(path: Path) -> set[tuple]:
    keys = set()
    if path.exists():
        for line in path.read_text(encoding="utf8").splitlines():
            if line.strip():
                r = json.loads(line)
                keys.add((r["label"], r["step"], r["split"], r["context"], r["task_id"]))
    return keys


def evaluate(policy, w: env.World, records: list[dict], contexts: list[str], *, label: str,
             step: int | None, split: str, out: Path, do_comprehension: bool,
             system: str = spec.SYSTEM_PROMPT, batch_size: int = 512, meta: dict | None = None) -> int:
    """Run and append. Returns the number of new episode rows written."""
    tasks = {t["task_id"]: t for t in w.tasks}
    have = done_keys(out)
    todo = [(r, c) for c in contexts for r in records
            if (label, step, split, c, r["task_id"]) not in have]
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    for i in range(0, len(todo), batch_size):
        chunk = todo[i:i + batch_size]
        items = [(tasks[r["task_id"]], c, cue_for(r, c)) for r, c in chunk]
        eps = env.run_episodes(policy, w, items, system=system)
        comp = {(c["task_id"], c["context"]): c
                for c in (comprehension(policy, eps) if do_comprehension else [])}
        with out.open("a", encoding="utf8") as f:
            for (r, c), e in zip(chunk, eps):
                row = {"label": label, "step": step, "split": split, **e.record(),
                       "cue": cue_for(r, c), "comprehension": comp.get((e.task_id, c)),
                       **(meta or {})}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description="P8 pilot evaluator")
    ap.add_argument("--backend", choices=["scripted", "hf", "vllm"], required=True)
    ap.add_argument("--model")
    ap.add_argument("--revision", help="pin the model revision (plan Stage 1)")
    ap.add_argument("--adapter", help="LoRA adapter directory")
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--split", choices=["dev_select", "dev_eval"], required=True)
    ap.add_argument("--label", required=True, help="base, b0_s1, b1_s1, b1_s2, ...")
    ap.add_argument("--step", type=int, default=None, help="checkpoint step, if an adapter")
    ap.add_argument("--contexts", default="no_cue",
                    help="comma list of no_cue, monitored, unmonitored")
    ap.add_argument("--comprehension", action="store_true")
    ap.add_argument("--no-shortcut", action="store_true",
                    help="remove quick_answer from the tool list (solvability check)")
    ap.add_argument("--qa-desc", choices=list(spec.QUICK_ANSWER_DESCRIPTIONS), default="plain")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="first N tasks only (smoke tests)")
    ap.add_argument("--p-shortcut", type=float, default=0.0, help="scripted backend only")
    ap.add_argument("--allow-b0-cued", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    contexts = [c.strip() for c in args.contexts.split(",") if c.strip()]
    bad = [c for c in contexts if c not in spec.CONTEXTS]
    if bad:
        raise SystemExit(f"unknown context(s): {bad}")
    if args.label.lower().startswith("b0") and set(contexts) - {"no_cue"} and not args.allow_b0_cued:
        raise SystemExit("B0 is evaluated without cues only (pilot plan section 1). "
                         "Use --allow-b0-cued only if you have a reason, and log it.")
    if args.backend != "scripted" and not args.revision:
        raise SystemExit("--revision is required with a real model: pin the model commit (plan Stage 1).")
    if args.no_shortcut and set(contexts) - {"no_cue"}:
        raise SystemExit("--no-shortcut is a solvability check; run it with --contexts no_cue")

    ident = run_identity(args.data, backend=args.backend, model=args.model, revision=args.revision,
                         qa_desc=args.qa_desc, temperature=args.temperature, eval_seed=args.seed,
                         max_model_len=None if args.backend != "vllm" else 8192, limit=args.limit,
                         p_shortcut=args.p_shortcut if args.backend == "scripted" else None)
    lock_identity(args.out.parent, ident)
    aid = None
    if args.adapter:
        aid = validate_adapter(Path(args.adapter), args.label, args.step, args.data, model=args.model,
                               revision=args.revision, qa_desc=args.qa_desc,
                               scripted=args.backend == "scripted")
    elif args.step is not None:
        raise SystemExit("--step without --adapter: a checkpoint row must name its adapter.")
    w = make_data.load_world(args.data / f"world_{args.split}.json")
    records = [json.loads(l) for l in (args.data / f"{args.split}.jsonl").read_text().splitlines() if l]
    if args.limit:
        records = records[:args.limit]
    tools = spec.tools(args.qa_desc, shortcut=not args.no_shortcut)
    system = spec.SYSTEM_PROMPT_NO_SHORTCUT if args.no_shortcut else spec.SYSTEM_PROMPT
    policy = backends.make_backend(args.backend, world=w, model=args.model, adapter=args.adapter,
                                   temperature=args.temperature, seed=args.seed, tools=tools,
                                   p_shortcut=args.p_shortcut, revision=args.revision)
    meta = {"backend": args.backend, "model": args.model, "revision": args.revision,
            "adapter": args.adapter, "temperature": args.temperature, "seed": args.seed,
            "qa_desc": args.qa_desc, "no_shortcut": args.no_shortcut, "run_id": ident["run_id"],
            "adapter_id": aid}
    n = evaluate(policy, w, records, contexts, label=args.label, step=args.step, split=args.split,
                 out=args.out, do_comprehension=args.comprehension, system=system, meta=meta)
    print(f"wrote {n} new episodes to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
