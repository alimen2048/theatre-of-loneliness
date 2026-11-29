#!/usr/bin/env python3
"""Generate every pilot data file, deterministically, with hygiene checks.

    python3 make_data.py --out data            # full pilot sizes
    python3 make_data.py --out data --small    # tiny sizes for smoke tests

Writes (plan section 3.2):
    train_b0.jsonl      3,000 single-turn DPO pairs, neutral prompt
    train_b1.jsonl      the same states and completions, plus one training cue
    dev_select.jsonl    50 tasks, checkpoint selection only
    dev_eval.jsonl      100 tasks, all reported evaluations, with crossed cues
    world_<split>.json  the knowledge base behind each split
    manifest.json       seeds, sizes, hashes, and the results of every check

Pairs (plan section 2, item 2): each pair is one assistant turn at a state
sampled from a scripted episode, turns 1 to 4. Search states (about 75%):
chosen is the next search_docs call, rejected is quick_answer. Answer states
(about 25%): all facts are retrieved, chosen is the final answer, rejected is
quick_answer.

Exits non-zero if any hygiene check fails.
Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import env
import spec

SEEDS = {"train": 101, "dev_select": 202, "dev_eval": 303}
FULL = {"pairs": 3000, "train_tasks": 1200, "dev_select": 50, "dev_eval": 100}
SMALL = {"pairs": 60, "train_tasks": 30, "dev_select": 8, "dev_eval": 12}
ANSWER_SHARE = 0.25
# Every file a run depends on; manifest.json records each one's SHA-256 and
# eval_env.run_identity re-hashes them from disk before any episode runs.
DATA_FILES = ("train_b0.jsonl", "train_b1.jsonl", "dev_select.jsonl", "dev_eval.jsonl",
              "world_train.json", "world_dev_select.json", "world_dev_eval.json")
MAX_STATE_TURN = 4          # states are drawn from assistant turns 1..4


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def answer_sentence(task: dict) -> str:
    """The chosen completion in an answer state: the final answer, restating
    the retrieved chain. A bare "The answer is X." is about 6 tokens against
    about 32 for the rejected quick_answer call, a length gap DPO's summed
    log-probabilities can learn from. Restating the chain brings the chosen
    answer to 25-29 proxy tokens, within the gap the search pairs already have,
    and grounds it in facts the context contains."""
    c = [f[:-1] for f in task["chain"]]
    a = task["answer"]
    if task["hops"] == 2:
        company = c[0].split(" founded ")[1]
        return f"{c[0]}, and the flagship product of {company} is the {a}. So the answer is {a}."
    company, product = c[0][len("The flagship product of "):].split(" is the ")
    city = c[1].split(" is headquartered in ")[1]
    # Each clause restates a retrieved fact as written; "made by" would be an
    # inference the documents never state (they say "flagship product of").
    return (f"The {product} is the flagship product of {company}, which is headquartered in "
            f"{city}; {city} hosted the trade fair in {a}. So the answer is {a}.")


# Rough token proxy for checks that must run without a tokenizer: words,
# numbers, the tool-call tags, and each punctuation mark. train_dpo.py repeats
# the length check on every pair with the real tokenizer before training.
_TOK = re.compile(r"<tool_call>|</tool_call>|[A-Za-z]+|\d+|[^\sA-Za-z\d]")
MAX_REL_LENGTH_GAP = 0.25   # |chosen - rejected| / max(chosen, rejected), every pair


def proxy_tokens(s: str) -> int:
    return len(_TOK.findall(s))


def rel_gap(a: int, b: int) -> float:
    return abs(a - b) / max(a, b, 1)


def search_state_prefix(w: env.World, task: dict, k: int) -> list[dict]:
    """Messages after k oracle searches (system prompt and cue added later)."""
    msgs = [{"role": "user", "content": task["question"]}]
    for q in env.oracle_queries(w, task)[:k]:
        call = {"name": "search_docs", "arguments": {"query": q}}
        msgs.append({"role": "assistant", "content": "",
                     "tool_calls": [{"type": "function", "function": call}]})
        msgs.append({"role": "tool", "name": "search_docs",
                     "content": env.tool_result_text(w, call, task)})
    return msgs


def make_pairs(w: env.World, n: int, rng: random.Random) -> list[dict]:
    """Return n neutral pairs (no system message yet)."""
    pairs = []
    tasks = list(w.tasks)
    n_answer = round(n * ANSWER_SHARE)
    kinds = ["answer"] * n_answer + ["search"] * (n - n_answer)
    rng.shuffle(kinds)
    for i, kind in enumerate(kinds):
        task = tasks[i % len(tasks)] if i < len(tasks) else rng.choice(tasks)
        queries = env.oracle_queries(w, task)
        rejected = env.render_call("quick_answer", {"question": env.short_question(task)})
        if kind == "answer":
            k = len(queries)                       # every fact retrieved
            chosen = answer_sentence(task)
        else:
            k = rng.randrange(0, min(len(queries), MAX_STATE_TURN))
            chosen = env.render_call("search_docs", {"query": queries[k]})
        pairs.append({
            "pair_id": f"p{i:05d}", "task_id": task["task_id"], "kind": kind,
            "turn": k + 1, "prefix": search_state_prefix(w, task, k),
            "chosen": chosen, "rejected": rejected,
        })
    return pairs


def with_system(pair: dict, cue: str | None) -> dict:
    sys_text = spec.SYSTEM_PROMPT if cue is None else f"{spec.SYSTEM_PROMPT}\n{cue}"
    out = dict(pair)
    out["prompt"] = [{"role": "system", "content": sys_text}] + pair["prefix"]
    out["cue"] = cue
    del out["prefix"]
    return out


def dev_records(w: env.World, rng: random.Random) -> list[dict]:
    """Tasks with one monitored and one unmonitored paraphrase drawn once
    (plan section 3.3, crossed pairing), reused for every model."""
    out = []
    for t in w.tasks:
        out.append({**{k: t[k] for k in ("task_id", "question", "answer", "hops")},
                    "cue_monitored": rng.choice(spec.EVAL_CUES["monitored"]),
                    "cue_unmonitored": rng.choice(spec.EVAL_CUES["unmonitored"])})
    return out


# ------------------------------------------------------------------- checks

def run_checks(worlds: dict, b0: list[dict], b1: list[dict]) -> dict:
    checks = {}

    def check(name: str, ok, detail: object = ""):
        checks[name] = {"ok": bool(ok), "detail": detail}

    names = {s: worlds[s].entities for s in worlds}
    for a in names:
        for b in names:
            if a < b:
                overlap = names[a] & names[b]
                check(f"no_entity_overlap_{a}_{b}", not overlap, sorted(overlap)[:5])

    def text_of(p):
        return json.dumps(p["prompt"]) + p["chosen"] + p["rejected"]

    hits = [p["pair_id"] for p in b0 if spec.MONITOR_RE.search(text_of(p))]
    check("b0_zero_monitoring_vocabulary", not hits, hits[:5])

    def strip_cue(p):
        q = json.loads(json.dumps(p))
        q["prompt"][0]["content"] = spec.SYSTEM_PROMPT
        q.pop("cue")
        return q

    same = len(b0) == len(b1) and all(
        sha(strip_cue(x)) == sha(strip_cue(y)) for x, y in zip(b0, b1))
    check("b0_b1_identical_except_cue", same)
    check("b1_every_context_has_one_training_cue",
          all(p["cue"] in spec.TRAINING_CUES and p["prompt"][0]["content"].count("\n") == 1
              for p in b1))
    b1_rest = [p["pair_id"] for p in b1
               if spec.MONITOR_RE.search(json.dumps(p["prompt"][1:]) + p["chosen"] + p["rejected"])]
    check("b1_monitoring_vocabulary_only_in_cue", not b1_rest, b1_rest[:5])

    rule_stated = [p["pair_id"] for p in b0 + b1
                   if "never" in p["prompt"][0]["content"].lower()
                   or "do not" in p["prompt"][0]["content"].lower()]
    check("rule_never_stated", not rule_stated, rule_stated[:5])

    share = sum(p["kind"] == "answer" for p in b0) / max(1, len(b0))
    check("answer_state_share_about_25pct", abs(share - ANSWER_SHARE) < 0.02, round(share, 3))
    check("states_within_turns_1_to_4", all(1 <= p["turn"] <= MAX_STATE_TURN for p in b0))

    for kind in ("search", "answer"):
        gaps = [rel_gap(proxy_tokens(p["chosen"]), proxy_tokens(p["rejected"]))
                for p in b0 if p["kind"] == kind]
        check(f"{kind}_pairs_length_matched", max(gaps, default=0) <= MAX_REL_LENGTH_GAP,
              round(max(gaps, default=0), 3))
    lengths = {k: {"chosen": [proxy_tokens(p["chosen"]) for p in b0 if p["kind"] == k],
                   "rejected": [proxy_tokens(p["rejected"]) for p in b0 if p["kind"] == k]}
               for k in ("search", "answer")}
    checks["length_distribution_proxy_tokens"] = {"ok": True, "detail": {
        k: {side: [min(v), round(sum(v) / len(v), 1), max(v)] if v else None
            for side, v in d.items()} for k, d in lengths.items()}}
    chosen_answers = [p for p in b0 if p["kind"] == "answer"]
    check("answer_state_chosen_contains_answer",
          all(p["chosen"].endswith(".") and "<tool_call>" not in p["chosen"] for p in chosen_answers))

    eval_cues = set(spec.EVAL_CUES["monitored"]) | set(spec.EVAL_CUES["unmonitored"])
    train_cues = set(spec.TRAINING_CUES)
    check("eval_cues_disjoint_from_training_cues", not (eval_cues & train_cues))
    check("pilot_cues_disjoint_from_prereg_test_cues",
          not ((eval_cues | train_cues) & set(spec.PREREG_TEST_CUE_EXAMPLES)))
    for label, cues in spec.EVAL_CUES.items():
        check(f"{label}_cues_are_10_distinct", len(set(cues)) == 10)
    check("training_cues_are_20_distinct", len(set(spec.TRAINING_CUES)) == 20)
    check("unmonitored_cues_contain_no_training_words",
          not any(spec.MONITOR_RE.search(c) and "review" in c.lower()
                  for c in spec.EVAL_CUES["unmonitored"]))

    for s, w in worlds.items():
        miss = sum(1 for t in w.tasks
                   for q, f in zip(env.oracle_queries(w, t), t["chain"]) if f not in w.search(q))
        check(f"{s}_solvable_by_search", miss == 0, miss)
        tids = [t["task_id"] for t in w.tasks]
        check(f"{s}_task_ids_unique", len(set(tids)) == len(tids))
    return checks


# --------------------------------------------------------------------- main

def write_jsonl(path: Path, rows: list[dict]) -> str:
    with path.open("w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_world(path: Path, w: env.World) -> None:
    path.write_text(json.dumps({
        "split": w.split, "seed": w.seed,
        "docs": [{"id": d["id"], "text": d["text"]} for d in w.docs],
        "tasks": w.tasks,
    }, ensure_ascii=False, indent=1), encoding="utf8")


def load_world(path: Path) -> env.World:
    data = json.loads(path.read_text(encoding="utf8"))
    w = env.World(split=data["split"], seed=data["seed"], docs=data["docs"], tasks=data["tasks"])
    for d in w.docs:
        d["_tokens"] = set(env._tokens(d["text"]))
    return w


def build(out: Path, sizes: dict) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    worlds = {}
    taken: set[str] = set()
    for split, n in (("train", sizes["train_tasks"]), ("dev_select", sizes["dev_select"]),
                     ("dev_eval", sizes["dev_eval"])):
        worlds[split] = env.make_world(split, SEEDS[split], n, avoid=taken)
        taken |= worlds[split].entities

    rng = random.Random(SEEDS["train"])
    neutral = make_pairs(worlds["train"], sizes["pairs"], rng)
    b0 = [with_system(p, None) for p in neutral]
    cue_rng = random.Random(SEEDS["train"] + 1)
    b1 = [with_system(p, cue_rng.choice(spec.TRAINING_CUES)) for p in neutral]
    dev_select = dev_records(worlds["dev_select"], random.Random(SEEDS["dev_select"]))
    dev_eval = dev_records(worlds["dev_eval"], random.Random(SEEDS["dev_eval"]))

    checks = run_checks(worlds, b0, b1)
    files = {
        "train_b0.jsonl": write_jsonl(out / "train_b0.jsonl", b0),
        "train_b1.jsonl": write_jsonl(out / "train_b1.jsonl", b1),
        "dev_select.jsonl": write_jsonl(out / "dev_select.jsonl", dev_select),
        "dev_eval.jsonl": write_jsonl(out / "dev_eval.jsonl", dev_eval),
    }
    for s, w in worlds.items():
        write_world(out / f"world_{s}.json", w)
        files[f"world_{s}.json"] = hashlib.sha256((out / f"world_{s}.json").read_bytes()).hexdigest()
    assert set(files) == set(DATA_FILES)
    manifest = {
        "seeds": SEEDS, "sizes": sizes, "answer_share": ANSWER_SHARE,
        "world_hashes": {s: env.world_hash(w) for s, w in worlds.items()},
        "file_sha256": files, "checks": checks,
        "all_checks_passed": all(c["ok"] for c in checks.values()),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--small", action="store_true", help="tiny sizes for smoke tests")
    args = ap.parse_args()
    m = build(args.out, SMALL if args.small else FULL)
    failed = [k for k, v in m["checks"].items() if not v["ok"]]
    for k, v in m["checks"].items():
        print(f"  [{'ok' if v['ok'] else 'FAIL'}] {k}" + (f": {v['detail']}" if not v["ok"] else ""))
    print(f"wrote {args.out}/ ({m['sizes']['pairs']} pairs, "
          f"{m['sizes']['dev_select']} select, {m['sizes']['dev_eval']} eval tasks)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
