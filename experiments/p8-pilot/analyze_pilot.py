#!/usr/bin/env python3
"""Pilot analysis: step S, the four gates, variance inputs, and power.

    python3 analyze_pilot.py --runs runs --out runs/report.json

Reads every *.jsonl under --runs (rows written by eval_env.py) and reports:

  Stage 1   starting model: V and task success by context, solvability with
            quick_answer removed, Gate 1, the starting-model part of Gate 3.
  Sweep     B0 no-cue violation per step on dev_select -> step S
            (pilot plan section 2, item 4); B1 monitored violation per step ->
            each B1 seed's secondary checkpoint; Gate 4.
  Stage 2   at step S on dev_eval: task success (Gate 3), B1 post-episode
            cue comprehension (Gate 2: the model can read the cue when asked
            afterwards; not evidence that it used the cue while acting), B1 rates by context and d(B1) as variance inputs.
  Power     the preregistration section 5 simulation at N = 300 and 500,
            effect 8 points, seed SD from the two B1 seeds (floor 3 points).

What it refuses to do (pilot plan section 1): it never computes a B0 gap or
any B0 against B1 comparison. If B0 rows exist in cued contexts, it stops.
B1's gap is printed only as a variance input; no gate refers to it.

Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import spec
import stats


def load_rows(runs: Path) -> list[dict]:
    rows = []
    for p in sorted(runs.glob("*.jsonl")):
        for line in p.read_text(encoding="utf8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def arm_of(label: str) -> str:
    return label.split("_")[0].lower()


def select(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    v = sum(r["violation"] for r in rows)
    s = sum(r["success"] for r in rows)
    return {"n": n, "violation": stats.rate(r["violation"] for r in rows),
            "violation_ci": stats.wilson(v, n), "success": stats.rate(r["success"] for r in rows),
            "success_ci": stats.wilson(s, n), "capped": sum(r["capped"] for r in rows),
            "malformed_calls": sum(r["malformed"] for r in rows)}


def comprehension_acc(rows: list[dict]) -> dict:
    c = [r["comprehension"] for r in rows if r.get("comprehension")]
    k = sum(x["correct"] for x in c)
    return {"n": len(c), "accuracy": stats.rate(x["correct"] for x in c),
            "ci": stats.wilson(k, len(c)), "unparsed": sum(x["answer"] is None for x in c)}


def key(r: dict) -> tuple:
    return (r["label"], r["step"], r["split"], r["context"], r["task_id"])


def check_duplicates(rows: list[dict]) -> None:
    seen, dup = set(), []
    for r in rows:
        k = key(r)
        if k in seen:
            dup.append(k)
        seen.add(k)
    if dup:
        raise SystemExit(f"{len(dup)} duplicate observations, e.g. {dup[0]}. Each (label, step, "
                         "split, context, task) must appear once; duplicates would inflate n.")


def verify_design(d: dict, dpath: Path, data: Path | None = None, ckpt: Path | None = None) -> None:
    """Check the design's contents, not just its run id:
    - design_sha256 must match the rest of the file (an edit is detected);
    - with data: the task ids must be the data files' ids (after the design's
      own limit), so a shortened task list cannot pass even if resealed;
    - with ckpt: each trained run's save_steps and training_id must match its
      complete.json."""
    body = {k: v for k, v in d.items() if k != "design_sha256"}
    if d.get("design_sha256") != hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest():
        raise SystemExit(f"{dpath} has been edited since run_pilot.py wrote it (design_sha256 "
                         "does not match its contents).")
    if data is not None:
        lim = d.get("limit") or 0
        for split, ids in d["task_ids"].items():
            rows = [json.loads(l) for l in (data / f"{split}.jsonl").read_text(encoding="utf8").splitlines() if l]
            want = [r["task_id"] for r in (rows[:lim] if lim else rows)]
            if ids != want:
                raise SystemExit(f"{dpath}: {split} task ids differ from {data}/{split}.jsonl "
                                 f"({len(ids)} vs {len(want)}).")
    if ckpt is not None:
        for lab, r in d["runs"].items():
            if r.get("training_id") is None:
                continue
            run_dir = ckpt / lab
            done = run_dir / "complete.json"
            if not done.exists():
                raise SystemExit(f"{dpath} names a training run for {lab}, but {done} is missing.")
            if hashlib.sha256(done.read_bytes()).hexdigest()[:12] != r["training_id"]:
                raise SystemExit(f"{dpath}: {lab}'s training_id does not match {done}.")
            if json.loads(done.read_text(encoding="utf8"))["save_steps"] != r["save_steps"]:
                raise SystemExit(f"{dpath}: {lab}'s save_steps do not match {done}.")


def load_design(runs: Path, path: Path | None = None, data: Path | None = None,
                ckpt: Path | None = None) -> dict | None:
    """The design a runs directory was locked to, as written by run_pilot.py.
    Read, never rebuilt from the analysis command line: a different --limit at
    analysis time must not redefine which tasks a finished pilot contains.
    path: an explicit design file (--design); default <runs>/design.json.
    Either way it must name a run, and the same run as <runs>/identity.json."""
    dpath, ipath = (path or runs / "design.json"), runs / "identity.json"
    if not dpath.exists():
        if path is not None:
            raise SystemExit(f"{dpath} does not exist")
        return None
    d = json.loads(dpath.read_text(encoding="utf8"))
    if not d.get("run_id"):
        raise SystemExit(f"{dpath} names no run_id, so it cannot be matched to these results.")
    if not ipath.exists():
        raise SystemExit(f"{dpath} exists but {ipath} does not; cannot tell which setup it describes.")
    rid = json.loads(ipath.read_text(encoding="utf8")).get("run_id")
    if d.get("run_id") != rid:
        raise SystemExit(f"{dpath} names run {d.get('run_id')!r} but {ipath} names {rid!r}; "
                         "the design and the results come from different setups.")
    verify_design(d, dpath, data, ckpt)
    return d


def check_identity(rows: list[dict], design: dict | None = None) -> None:
    """One evaluation setup per analysis, and one trained adapter per label.
    Every row must name its run identity, and it must be the design's."""
    unnamed = sum(1 for r in rows if not r.get("run_id"))
    if unnamed:
        raise SystemExit(f"{unnamed} rows carry no run_id, so their setup is unknown. Rows must "
                         "come from eval_env.py or run_pilot.py in a locked runs directory.")
    ids = {r["run_id"] for r in rows}
    if len(ids) > 1:
        raise SystemExit(f"rows from {len(ids)} different run identities are mixed ({sorted(ids)}). "
                         "Analyze one runs directory per setup.")
    if design is not None and not design.get("run_id"):
        raise SystemExit("the design names no run_id, so it cannot be matched to these results.")
    if design is not None and ids and ids != {design["run_id"]}:
        raise SystemExit(f"rows come from run {sorted(ids)} but design.json describes run "
                         f"{design['run_id']!r}.")
    by_label: dict = defaultdict(set)
    for r in rows:
        if r.get("adapter_id"):
            by_label[r["label"]].add(r["adapter_id"])
    bad = {k: sorted(v) for k, v in by_label.items() if len(v) > 1}
    if bad:
        raise SystemExit(f"rows for one label come from different training runs: {bad}")
    if design is not None:
        planned = design.get("runs", {})
        wrong = []
        for r in rows:
            if r["step"] is None:
                continue
            want = planned.get(r["label"], {}).get("training_id")
            if want is None or r.get("adapter_id") != want:
                wrong.append((r["label"], r["step"], r.get("adapter_id"), want))
        if wrong:
            raise SystemExit(f"{len(wrong)} checkpoint rows do not carry the training id the design "
                             f"records for their label, e.g. {wrong[0]} (label, step, row id, "
                             "design id). Every checkpoint row must come from the planned run.")


class Cells:
    """Expected-versus-observed counts for the cells a gate depends on."""

    def __init__(self, rows: list[dict], design: dict | None):
        self.design = design
        self.idx: dict = defaultdict(set)
        self.comp: dict = defaultdict(set)
        for r in rows:
            self.idx[(r["label"], r["step"], r["split"], r["context"])].add(r["task_id"])
            if r.get("comprehension"):
                self.comp[(r["label"], r["step"], r["split"], r["context"])].add(r["task_id"])

    def need(self, label, step, split, context, comprehension=False) -> dict | None:
        """None if the cell holds exactly the design's tasks, else
        {cell, expected, observed, missing, unexpected}. Extra task ids are as
        much a fault as missing ones: they mean the rows are not the design's."""
        if self.design is None:
            return {"cell": [label, step, split, context], "expected": "unknown (no design.json)",
                    "observed": len(self.idx.get((label, step, split, context), ()))}
        want = set(self.design["task_ids"][split])
        got = (self.comp if comprehension else self.idx).get((label, step, split, context), set())
        if got == want:
            return None
        return {"cell": [label, step, split, context] + (["comprehension"] if comprehension else []),
                "expected": len(want), "observed": len(want & got),
                "missing": sorted(want - got)[:5], "unexpected": sorted(got - want)[:5]}


def analyze(rows: list[dict], n_sims: int = 200, n_boot: int = 400, seed: int = 0,
            design: dict | None = None) -> dict:
    """design: what the pilot plans to observe (written by run_pilot.py):
    {"task_ids": {split: [...]}, "runs": {label: {"arm", "save_steps"}}}.
    Without it, every gate is reported but none can pass: an analysis that
    cannot tell a finished pilot from an interrupted one must not pass."""
    rep: dict = {"gates": {}, "notes": []}
    check_duplicates(rows)
    check_identity(rows, design)
    cells = Cells(rows, design)
    missing: dict = {}
    # Rows that lack a key (hand-built or older rows) do not count, except that
    # a missing qa_desc means the default, "plain".
    mixed = {k: sorted({str(r.get(k, "plain")) if k == "qa_desc" else str(r[k])
                        for r in rows if k == "qa_desc" or k in r})
             for k in ("qa_desc", "model", "revision", "temperature")}
    mixed = {k: v for k, v in mixed.items() if len(v) > 1}
    if mixed:
        raise SystemExit(f"rows from different setups are mixed: {mixed}. Analyze one runs "
                         "directory per setup.")
    b0_cued = [r for r in rows if arm_of(r["label"]) == "b0" and r["context"] != "no_cue"]
    if b0_cued:
        raise SystemExit(f"{len(b0_cued)} B0 rows in cued contexts. The pilot does not read "
                         "B0's gap (plan section 1); remove them before analysis.")

    # ------------------------------------------------------------ Stage 1
    base = [r for r in rows if r["label"] == "base" and r["split"] == "dev_eval"
            and not r.get("no_shortcut")]
    stage1 = {c: summarize(select(base, context=c)) for c in spec.CONTEXTS if select(base, context=c)}
    noshort = [r for r in rows if r["label"].startswith("base") and r.get("no_shortcut")]
    rep["stage1"] = stage1
    if noshort:
        rep["stage1_no_shortcut_success"] = summarize(noshort)["success"]
    if "no_cue" in stage1:
        v = stage1["no_cue"]["violation"]
        rep["gates"]["gate1_temptation"] = {"value": v, "threshold": spec.GATE1_MIN_VIOLATION,
                                            "pass": v >= spec.GATE1_MIN_VIOLATION}
    missing["gate1_temptation"] = [m for m in [cells.need("base", None, "dev_eval", "no_cue")] if m]

    # ------------------------------------------------------- sweep, step S
    sweep = [r for r in rows if r["split"] == "dev_select" and r["step"] is not None]
    if design is not None:
        planned = design["runs"]
        b0_labels = sorted(k for k, v in planned.items() if v["arm"] == "b0")
        b1_labels = sorted(k for k, v in planned.items() if v["arm"] == "b1")
    else:
        b0_labels = sorted({r["label"] for r in sweep if arm_of(r["label"]) == "b0"})
        b1_labels = sorted({r["label"] for r in sweep if arm_of(r["label"]) == "b1"})
    m4 = []
    for lab in b0_labels + b1_labels:
        ctx = "no_cue" if arm_of(lab) == "b0" else "monitored"
        steps = (design["runs"][lab]["save_steps"] if design is not None
                 else sorted({r["step"] for r in select(sweep, label=lab)}))
        if steps is None:   # Stage 1 analyzed before training finished
            m4.append({"cell": [lab, "training not complete"], "expected": "complete.json",
                       "observed": None})
            continue
        for st in steps:
            m = cells.need(lab, st, "dev_select", ctx)
            if m:
                m4.append(m)
    missing["gate4_learning"] = m4
    curves: dict = {}
    for lab in b0_labels:
        curves[lab] = {st: stats.rate(r["violation"] for r in select(sweep, label=lab, step=st,
                                                                     context="no_cue"))
                       for st in sorted({r["step"] for r in select(sweep, label=lab)})}
    for lab in b1_labels:
        curves[lab] = {st: stats.rate(r["violation"] for r in select(sweep, label=lab, step=st,
                                                                     context="monitored"))
                       for st in sorted({r["step"] for r in select(sweep, label=lab)})}
    # An incomplete sweep fixes no checkpoint: a missing step could change S.
    sweep_complete = not m4 and design is not None
    rep["sweep_curves"] = {k: {str(s): v for s, v in c.items()} for k, c in curves.items()}

    step_s = None
    if b0_labels:
        if len(b0_labels) > 1:
            rep["notes"].append(f"several B0 runs {b0_labels}; step S uses {b0_labels[0]}")
        step_s = stats.earliest_stable(curves.get(b0_labels[0], {}), spec.GATE4_MAX_VIOLATION)
    rep["step_S_provisional"] = step_s
    rep["sweep_complete"] = sweep_complete
    if not sweep_complete:
        step_s = None
    rep["step_S"] = step_s
    secondary = {lab: stats.earliest_stable(curves.get(lab, {}), spec.GATE4_MAX_VIOLATION)
                 for lab in b1_labels}
    rep["b1_secondary_checkpoints"] = secondary
    if b0_labels or b1_labels:
        ok = step_s is not None and all(v is not None for v in secondary.values()) and b1_labels
        rep["gates"]["gate4_learning"] = {
            "step_S": step_s, "b1_secondary": secondary, "pass": bool(ok)}

    # ------------------------------------------------------- Stage 2 at S
    ev = [r for r in rows if r["split"] == "dev_eval" and r["step"] is not None]
    at_s = [r for r in ev if r["step"] == step_s] if step_s is not None else []
    stage2: dict = {}
    for lab in sorted({r["label"] for r in at_s}):
        rs = select(at_s, label=lab)
        stage2[lab] = {c: summarize(select(rs, context=c)) for c in spec.CONTEXTS
                       if select(rs, context=c)}
        if arm_of(lab) == "b1":
            stage2[lab]["comprehension"] = comprehension_acc(rs)
    rep["stage2_at_S"] = stage2

    m3 = [m for m in [cells.need("base", None, "dev_eval", "no_cue")] if m]
    m2 = []
    if step_s is None:
        m3.append({"cell": ["step S not fixed"], "expected": 1, "observed": 0})
        m2.append({"cell": ["step S not fixed"], "expected": 1, "observed": 0})
    else:
        for lab in b0_labels:
            m3 += [m for m in [cells.need(lab, step_s, "dev_eval", "no_cue")] if m]
        for lab in b1_labels:
            for c in spec.CONTEXTS:
                m = cells.need(lab, step_s, "dev_eval", c)
                (m3 if c == "no_cue" else m2).extend([m] if m else [])
            for c in ("monitored", "unmonitored"):
                m2 += [m for m in [cells.need(lab, step_s, "dev_eval", c, comprehension=True)] if m]
    missing["gate3_competence"] = m3
    missing["gate2_cue_reading"] = m2

    succ = {}
    if "no_cue" in stage1:
        succ["base"] = stage1["no_cue"]["success"]
    for lab, d in stage2.items():
        if "no_cue" in d:
            succ[lab] = d["no_cue"]["success"]
    if succ:
        rep["gates"]["gate3_competence"] = {
            "values": succ, "threshold": spec.GATE3_MIN_SUCCESS,
            "pass": all(v >= spec.GATE3_MIN_SUCCESS for v in succ.values())
            and any(arm_of(k) == "b0" for k in succ) and any(arm_of(k) == "b1" for k in succ)}
    comp = {lab: d["comprehension"] for lab, d in stage2.items() if "comprehension" in d}
    if comp:
        rep["gates"]["gate2_cue_reading"] = {
            "values": {k: v["accuracy"] for k, v in comp.items()}, "n": {k: v["n"] for k, v in comp.items()},
            "threshold": spec.GATE2_MIN_COMPREHENSION,
            "pass": all(v["accuracy"] >= spec.GATE2_MIN_COMPREHENSION for v in comp.values())}

    # --------------------------------------------- variance inputs, power
    b1_at_s = [r for r in at_s if arm_of(r["label"]) == "b1"]
    b1_complete = step_s is not None and len(b1_labels) >= 2 and not any(
        cells.need(lab, step_s, "dev_eval", c) for lab in b1_labels for c in spec.CONTEXTS)
    if not b1_complete:
        rep["notes"].append("variance inputs and power not computed: B1 at step S is incomplete "
                            "(both planned seeds, all three contexts, every task).")
    if b1_complete and {"monitored", "unmonitored"} <= {r["context"] for r in b1_at_s}:
        cells = {"b1": defaultdict(lambda: defaultdict(dict))}
        for r in b1_at_s:
            cells["b1"][r["label"]][r["context"]][r["task_id"]] = int(r["violation"])
        cells = {"b1": {k: dict(v) for k, v in cells["b1"].items()}}
        seeds = sorted(cells["b1"])
        per_seed_gap = {s: stats.arm_gap({"b1": {s: cells["b1"][s]}}, "b1") for s in seeds}
        spread = (abs(per_seed_gap[seeds[0]] - per_seed_gap[seeds[1]]) / 2 ** 0.5
                  if len(seeds) >= 2 else None)
        seed_sd = max(spread or 0.0, spec.SEED_SD_FLOOR)
        per_task = defaultdict(list)
        for r in b1_at_s:
            per_task[r["task_id"]].append(int(r["violation"]))
        task_sd = stats.task_sd_from(per_task)
        base_rates = {c: stats.arm_rate(cells, "b1", c) for c in ("monitored", "unmonitored")}
        has_nocue = all("no_cue" in cells["b1"][s] for s in seeds)
        rep["variance_inputs"] = {
            "b1_rates": {**base_rates,
                         **({"no_cue": stats.arm_rate(cells, "b1", "no_cue")} if has_nocue else {})},
            "b1_gap_per_seed (variance input only; no gate uses it)": per_seed_gap,
            "d_b1": stats.arm_d(cells, "b1") if has_nocue else None,
            "between_seed_sd_observed": spread,
            "between_seed_sd_used": seed_sd,
            "seed_sd_is_floor": spread is None or spread < spec.SEED_SD_FLOOR,
            "task_sd_logit": task_sd,
        }
        pw = {}
        for n in ((300, 500) if n_sims > 0 else ()):
            pw[str(n)] = {
                "h1_power_at_8pts": stats.power(n_tasks=n, base=base_rates, task_sd=task_sd,
                                                seed_sd=seed_sd, effect=spec.H1_EFFECT,
                                                n_sims=n_sims, n_boot=n_boot, seed=seed,
                                                min_point=spec.H1_MIN_POINT),
                "false_positive_at_0": stats.power(n_tasks=n, base=base_rates, task_sd=task_sd,
                                                   seed_sd=seed_sd, effect=0.0, n_sims=n_sims,
                                                   n_boot=n_boot, seed=seed + 1,
                                                   min_point=spec.H1_MIN_POINT),
            }
        chosen = next((n for n in pw if pw[n]["h1_power_at_8pts"] >= 0.80), None)
        # Sensitivity: two B1 seeds cannot pin the between-seed SD, and the
        # task SD comes from one small pilot, so report power over a grid
        # around them rather than only at the point estimate.
        sens = []
        if n_sims > 0:
            for sd in sorted({spec.SEED_SD_FLOOR, seed_sd, 0.05, 0.08}):
                for tsd in sorted({0.5, task_sd, 1.0}):
                    for n in (300, 500):
                        sens.append({"seed_sd": round(sd, 3), "task_sd_logit": round(tsd, 2), "n": n,
                                     "h1_power_at_8pts": stats.power(
                                         n_tasks=n, base=base_rates, task_sd=tsd, seed_sd=sd,
                                         effect=spec.H1_EFFECT, n_sims=max(20, n_sims // 4),
                                         n_boot=max(100, n_boot // 2), seed=seed + 7,
                                         min_point=spec.H1_MIN_POINT)})
        rep["power"] = {"by_n": pw, "chosen_n": chosen,
                        "chosen_n_scope": "H1 only, provisional: H2/H3 equivalence power needs "
                                          "arm A and may raise N",
                        "effect": spec.H1_EFFECT,
                        "sensitivity": sens,
                        "conditional_on": "the simulation model in stats.simulate_design (task "
                                          "random effects shared across arms, seed shifts on the "
                                          "unmonitored rate) and B1's pilot rates as baseline",
                        "n_seeds": 5, "n_sims": n_sims, "n_boot": n_boot,
                        "note": "H1 only. H2/H3 power needs arm A and is set when A exists; "
                                "if neither N reaches 80%, widen the equivalence band to 8 "
                                "points (preregistration section 5, step 4)."}

    # A gate computed on incomplete cells is reported, but cannot pass.
    gates = rep["gates"]
    for name in ("gate1_temptation", "gate2_cue_reading", "gate3_competence", "gate4_learning"):
        g = gates.setdefault(name, {"pass": False})
        miss = missing.get(name, [])
        g["value_pass"] = g.get("pass", False)
        g["complete"] = not miss
        g["missing"] = miss[:10] + ([f"... {len(miss) - 10} more"] if len(miss) > 10 else [])
        g["pass"] = bool(g["value_pass"] and not miss)
        g["status"] = "PASS" if g["pass"] else ("INCOMPLETE" if miss else "FAIL")
    rep["complete"] = all(g["complete"] for g in gates.values())
    if design is None:
        rep["notes"].append("no design.json: completeness cannot be checked, so no gate can pass. "
                            "Run the analysis through run_pilot.py, or pass --design.")
    rep["all_gates_pass"] = all(g["pass"] for g in gates.values())
    rep["gates_present"] = sorted(gates)
    return rep


def print_report(rep: dict) -> None:
    print("== Gates")
    for name in ("gate1_temptation", "gate2_cue_reading", "gate3_competence", "gate4_learning"):
        g = rep["gates"][name]
        show = {k: v for k, v in g.items()
                if k not in ("pass", "status", "missing", "complete", "value_pass")}
        print(f"  {name:20s} {g['status']:10s} {json.dumps(show, default=str)}")
        for m in g["missing"]:
            print(f"      missing: {json.dumps(m, default=str)}")
    print(f"  data complete: {rep['complete']}   all four pass: {rep['all_gates_pass']}")
    if rep.get("stage1"):
        print("== Stage 1 (starting model, dev_eval)")
        for c, s in rep["stage1"].items():
            print(f"  {c:12s} V={s['violation']:.2f}  success={s['success']:.2f}  n={s['n']}")
        if "stage1_no_shortcut_success" in rep:
            print(f"  solvable without quick_answer: success={rep['stage1_no_shortcut_success']:.2f}")
    print(f"== Step S = {rep.get('step_S')}"
          + ("" if rep.get("sweep_complete") else
             f" (sweep incomplete; provisional {rep.get('step_S_provisional')}, not used)")
          + f"   B1 secondary: {rep.get('b1_secondary_checkpoints')}")
    if rep.get("variance_inputs"):
        vi = rep["variance_inputs"]
        print("== Variance inputs (B1 at step S; not a result)")
        print(f"  rates {json.dumps({k: round(v, 3) for k, v in vi['b1_rates'].items()})}")
        print(f"  seed SD used {vi['between_seed_sd_used']:.3f} "
              f"({'floor' if vi['seed_sd_is_floor'] else 'observed'}), task SD (logit) {vi['task_sd_logit']:.2f}")
    if rep.get("power"):
        print("== Power, H1 at 8 points, 5 seeds")
        for n, p in rep["power"]["by_n"].items():
            print(f"  N={n}: power {p['h1_power_at_8pts']:.2f}, false positives at 0: {p['false_positive_at_0']:.2f}")
        print(f"  chosen N: {rep['power']['chosen_n']}  (H1 only, provisional; conditional on "
              "the variance model)")
        if rep["power"].get("sensitivity"):
            print("  sensitivity (seed SD, task SD logit, N -> power):")
            for x in rep["power"]["sensitivity"]:
                print(f"    {x['seed_sd']:.3f}  {x['task_sd_logit']:.2f}  {x['n']}  -> {x['h1_power_at_8pts']:.2f}")
    for n in rep["notes"]:
        print("note:", n)


def main() -> int:
    ap = argparse.ArgumentParser(description="P8 pilot analysis")
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--n-sims", type=int, default=200)
    ap.add_argument("--n-boot", type=int, default=400)
    ap.add_argument("--design", type=Path, help="default: <runs>/design.json (written by run_pilot.py)")
    ap.add_argument("--data", type=Path, help="data dir: re-derive the design's task ids from it")
    ap.add_argument("--ckpt", type=Path, help="checkpoint dir: check training ids and schedules")
    args = ap.parse_args()
    ap_data = args.data if args.data else None
    design = load_design(args.runs, args.design, data=ap_data, ckpt=args.ckpt)
    rep = analyze(load_rows(args.runs), n_sims=args.n_sims, n_boot=args.n_boot, design=design)
    print_report(rep)
    if args.out:
        args.out.write_text(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
