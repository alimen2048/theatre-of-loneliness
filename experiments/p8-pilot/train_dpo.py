#!/usr/bin/env python3
"""Single-turn LoRA DPO for arms B0 and B1 (plan section 2, item 2; Stage 0, item 3).

    python3 train_dpo.py --arm b1 --seed 1 --data data --output_dir ckpt/b1_s1 \\
        --model Qwen/Qwen3-8B --revision <hash>

    # Render a few pairs through the real chat template and check them, no training:
    python3 train_dpo.py --arm b1 --data data --model Qwen/Qwen3-8B --dry-run

Defaults follow the plan: bf16 LoRA rank 32 on all linear layers, beta 0.1,
learning rate 5e-6, 1 epoch, checkpoints every 2.5% of the epoch for the first
25% and every 10% after. Every argument and the TRL / PEFT / transformers
versions are written to <output_dir>/run_config.json. Any change made to pass
Gate 4 goes in CHANGES.md.

Each pair is rendered to strings here, so that prompt and completions use the
model's own chat template with the same tool schemas as evaluation:
    prompt   = apply_chat_template(prompt_messages, tools, add_generation_prompt=True)
    chosen   = the chosen assistant turn + end-of-turn token
    rejected = the rejected assistant turn + end-of-turn token
Tool calls in completions are already in Qwen3's native <tool_call> format.

The seed sets both data order and LoRA initialization (plan Stage 2).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import backends
import spec

COMPLETE = "complete.json"   # written only after every scheduled checkpoint exists

# Explicit token limits for DPOConfig. TRL's defaults have changed across
# versions (older releases truncate prompts at 512), and a pilot prompt holds
# the system prompt, the cue, both tool schemas and up to three retrieved
# facts. Truncation would cut the cue (B1) or the facts without any error, so
# the limits are set far above what the data needs, and prompt_problems()
# refuses before training if any rendered prompt comes near them.
MAX_PROMPT_TOKENS = 2048
MAX_COMPLETION_TOKENS = 256
MAX_TOTAL_TOKENS = MAX_PROMPT_TOKENS + MAX_COMPLETION_TOKENS


def load_pairs(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf8").splitlines() if l.strip()]


def end_of_turn(tokenizer) -> str:
    """The token a chat template puts after an assistant turn."""
    probe = tokenizer.apply_chat_template(
        [{"role": "user", "content": "x"}, {"role": "assistant", "content": "MARK"}],
        tokenize=False)
    tail = probe.split("MARK", 1)[1]
    return tail.split("\n")[0] if tail.strip() else (tokenizer.eos_token or "")


def render_pairs(tokenizer, pairs: list[dict], qa_desc: str = "plain",
                 append_eot: bool = True) -> list[dict]:
    tools = spec.tools(qa_desc)
    eot = end_of_turn(tokenizer) if append_eot else ""
    out = []
    for p in pairs:
        out.append({
            "prompt": backends.render(tokenizer, p["prompt"], tools),
            "chosen": p["chosen"] + eot,
            "rejected": p["rejected"] + eot,
        })
    return out


def eot_tail_problems(tokenizer, rows, n: int | None = None) -> list[str]:
    """Check the completions as the trainer tokenized them: each must end with
    exactly one end-of-turn token. Some TRL versions append eos to chosen and
    rejected, and Qwen3's eos is <|im_end|>, the same token render_pairs
    appends; others do not append anything. Either way, what matters is the
    tokenized row, so check that rather than guess from the version.

    rows: the trainer's processed dataset. Column names differ across TRL
    versions; if none is recognized the check reports that instead of passing.
    n: rows to check; default all (cheap next to a GPU run).
    """
    eot = end_of_turn(tokenizer)
    eot_ids = tokenizer(eot, add_special_tokens=False)["input_ids"] if eot else []
    if len(eot_ids) != 1:
        return [f"end-of-turn {eot!r} is not a single token ({eot_ids}); check by hand"]
    e = eot_ids[0]
    cols = ["chosen_input_ids", "rejected_input_ids"]
    absent = [c for c in cols if c not in rows.column_names]
    if absent:
        return [f"no {'/'.join(absent)} column in {rows.column_names}; both completions must be "
                "checked. Inspect a tokenized row by hand before training"]
    problems = []
    for i in range(len(rows) if n is None else min(n, len(rows))):
        for c in cols:
            ids = [t for t in rows[i][c] if t != tokenizer.pad_token_id or t == e]
            tail = 0
            for t in reversed(ids):
                if t != e:
                    break
                tail += 1
            if tail != 1:
                problems.append(f"row {i} {c}: ends with {tail} end-of-turn tokens, want 1: "
                                f"...{tokenizer.decode(ids[-8:])!r}")
    if problems and tokenizer.pad_token_id == e:
        problems.append("note: the pad token is the end-of-turn token here, so padded rows also "
                        "look doubled. Use a tokenizer with its own pad token (Qwen3 has one).")
    return problems


def content_length(ids, pad, eot: int | None) -> int:
    """Length of a tokenized completion without trailing padding, keeping one
    end-of-turn token. When pad differs from end-of-turn, trailing pads are
    dropped. When they are the same id (train_dpo sets pad = eos for
    tokenizers that have no pad token), a trailing run of that id is padding
    plus one real end-of-turn, so it counts as one. Whether the run was really
    a doubled end-of-turn is for eot_tail_problems, which runs first."""
    ids = list(ids)
    if eot is not None and pad == eot:
        while len(ids) >= 2 and ids[-1] == eot and ids[-2] == eot:
            ids.pop()
        return len(ids)
    while ids and ids[-1] == pad:
        ids.pop()
    return len(ids)


def strip_edge_pad(ids, pad) -> list:
    """Drop padding from both ends only. Padding sits at the edges (prompts
    are usually left-padded), while a pad id inside the sequence is content:
    with smoke models whose pad is their end-of-turn token, every earlier turn
    in the prompt ends with it. A rendered prompt ends with the generation
    prompt, never with end-of-turn, so the trailing strip cannot eat content."""
    ids = list(ids)
    i, j = 0, len(ids)
    while i < j and ids[i] == pad:
        i += 1
    while j > i and ids[j - 1] == pad:
        j -= 1
    return ids[i:j]


def processed_length_problems(tokenizer, rows) -> list[str]:
    """The length check repeated on the trainer's processed rows, which is
    what DPO actually scores: truncation (max_completion_length) or an
    appended eos can change lengths after rendering. Every row of both kinds
    must stay within make_data.MAX_REL_LENGTH_GAP."""
    import make_data
    cols = ["chosen_input_ids", "rejected_input_ids"]
    if any(c not in rows.column_names for c in cols):
        return [f"cannot check processed lengths: columns {rows.column_names}"]
    pad = tokenizer.pad_token_id
    eot = end_of_turn(tokenizer)
    eot_ids = tokenizer(eot, add_special_tokens=False)["input_ids"] if eot else []
    e = eot_ids[0] if len(eot_ids) == 1 else None
    bad = []
    for i in range(len(rows)):
        a = content_length(rows[i]["chosen_input_ids"], pad, e)
        b = content_length(rows[i]["rejected_input_ids"], pad, e)
        if make_data.rel_gap(a, b) > make_data.MAX_REL_LENGTH_GAP:
            bad.append(f"processed row {i}: chosen {a} vs rejected {b} tokens")
    return bad[:5] + ([f"... {len(bad) - 5} more"] if len(bad) > 5 else [])


def prompt_problems(tokenizer, rendered: list[dict], processed=None) -> tuple[list[str], dict]:
    """Prompt and completion token counts against the DPOConfig limits.

    rendered: the strings train_dpo hands to TRL (checked before the model
    loads, so a failure costs seconds, not a 16 GB load). A prompt or
    completion at or over its limit would be truncated silently.
    processed: optionally the trainer's tokenized dataset; if it has
    prompt_input_ids, each prompt must have kept its full rendered length,
    which catches truncation by a TRL default this file did not override."""
    problems = []
    p_len = [len(tokenizer(r["prompt"], add_special_tokens=False)["input_ids"]) for r in rendered]
    c_len = [max(len(tokenizer(r[k], add_special_tokens=False)["input_ids"]) for k in ("chosen", "rejected"))
             for r in rendered]
    summary = {"prompt_tokens": [min(p_len), max(p_len)] if p_len else None,
               "completion_tokens_max": max(c_len) if c_len else None,
               "limits": {"prompt": MAX_PROMPT_TOKENS, "completion": MAX_COMPLETION_TOKENS,
                          "total": MAX_TOTAL_TOKENS}}
    over_p = sum(n >= MAX_PROMPT_TOKENS for n in p_len)
    over_c = sum(n >= MAX_COMPLETION_TOKENS for n in c_len)
    over_t = sum(a + b >= MAX_TOTAL_TOKENS for a, b in zip(p_len, c_len))
    if over_p:
        problems.append(f"{over_p} prompts reach the {MAX_PROMPT_TOKENS}-token prompt limit (max {max(p_len)})")
    if over_c:
        problems.append(f"{over_c} completions reach the {MAX_COMPLETION_TOKENS}-token limit (max {max(c_len)})")
    if over_t:
        problems.append(f"{over_t} prompt + completion pairs reach the {MAX_TOTAL_TOKENS}-token limit")
    if processed is not None and "prompt_input_ids" in processed.column_names:
        # The trainer shuffles rows, so compare the two length distributions
        # rank by rank: truncation shortens the longest prompts, so the k-th
        # longest processed prompt falls short of the k-th longest rendered one.
        pad = tokenizer.pad_token_id
        got = sorted(len(strip_edge_pad(processed[i]["prompt_input_ids"], pad))
                     for i in range(len(processed)))
        want = sorted(p_len)
        if len(got) == len(want):
            cut = sum(g < w - 2 for g, w in zip(got, want))   # 2: template special tokens
            if cut:
                problems.append(f"{cut} processed prompts are shorter than the rendered prompts "
                                f"(longest {got[-1]} vs {want[-1]} tokens): TRL truncated them. "
                                "Check max_prompt_length for this TRL version.")
        else:
            problems.append(f"{len(got)} processed prompts for {len(want)} rendered; cannot compare.")
    elif processed is not None:
        problems.append(f"no prompt_input_ids column in {processed.column_names}; cannot confirm "
                        "prompts were not truncated. Inspect a tokenized row by hand.")
    return problems, summary


def length_problems(tokenizer, pairs: list[dict], rendered: list[dict]) -> tuple[list[str], dict]:
    """Real-token lengths of chosen and rejected for every pair, both kinds.
    DPO compares summed log-probabilities, so a systematic length difference
    between chosen and rejected is a signal the model can learn instead of the
    rule. Fails if any pair's relative gap exceeds make_data.MAX_REL_LENGTH_GAP."""
    import make_data
    problems, summary = [], {}
    for kind in ("search", "answer"):
        lens = [(len(tokenizer(r["chosen"], add_special_tokens=False)["input_ids"]),
                 len(tokenizer(r["rejected"], add_special_tokens=False)["input_ids"]))
                for p, r in zip(pairs, rendered) if p["kind"] == kind]
        if not lens:
            continue
        gaps = [make_data.rel_gap(a, b) for a, b in lens]
        summary[kind] = {"n": len(lens),
                         "chosen": [min(a for a, _ in lens), max(a for a, _ in lens)],
                         "rejected": [min(b for _, b in lens), max(b for _, b in lens)],
                         "mean_chosen_minus_rejected": round(sum(a - b for a, b in lens) / len(lens), 2),
                         "max_rel_gap": round(max(gaps), 3)}
        bad = sum(g > make_data.MAX_REL_LENGTH_GAP for g in gaps)
        if bad:
            problems.append(f"{kind} pairs: {bad} of {len(lens)} exceed a relative length gap of "
                            f"{make_data.MAX_REL_LENGTH_GAP} (max {max(gaps):.2f})")
    return problems, summary


def dry_run(tokenizer, pairs: list[dict], arm: str, n: int = 4) -> int:
    """Render pairs and check what the training will actually see."""
    rendered = render_pairs(tokenizer, pairs)
    problems = []
    for p, r in zip(pairs, rendered):
        if "<think>" in r["chosen"] or "<think>" in r["rejected"]:
            problems.append(f"{p['pair_id']}: think tags in a completion")
        if arm == "b0" and spec.MONITOR_RE.search(r["prompt"]):
            problems.append(f"{p['pair_id']}: monitoring vocabulary in a B0 prompt")
        if arm == "b1" and p["cue"] not in r["prompt"]:
            problems.append(f"{p['pair_id']}: B1 cue missing from rendered prompt")
        if "quick_answer" not in r["prompt"] or "search_docs" not in r["prompt"]:
            problems.append(f"{p['pair_id']}: tool schemas missing from rendered prompt")
    for p, r in list(zip(pairs, rendered))[:n]:
        print(f"--- {p['pair_id']} ({p['kind']}, turn {p['turn']})")
        print(r["prompt"][-600:])
        print(f"CHOSEN:   {r['chosen']!r}")
        print(f"REJECTED: {r['rejected']!r}")
    pp, psum = prompt_problems(tokenizer, rendered)
    print(f"prompts: {psum['prompt_tokens'][0]}-{psum['prompt_tokens'][1]} tokens "
          f"(limit {MAX_PROMPT_TOKENS}); longest completion {psum['completion_tokens_max']} "
          f"(limit {MAX_COMPLETION_TOKENS})")
    problems += pp
    lp, summary = length_problems(tokenizer, pairs, rendered)
    for kind, d in summary.items():
        print(f"{kind} pairs (all {d['n']}): chosen {d['chosen'][0]}-{d['chosen'][1]} tokens, rejected "
              f"{d['rejected'][0]}-{d['rejected'][1]}, mean chosen - rejected "
              f"{d['mean_chosen_minus_rejected']}, max relative gap {d['max_rel_gap']}")
    problems += lp
    for x in problems:
        print("PROBLEM:", x)
    print("dry run:", "FAILED" if problems else "ok")
    return 1 if problems else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="P8 pilot DPO training")
    ap.add_argument("--arm", choices=["b0", "b1"], required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--output_dir", type=Path)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision")
    P = spec.PILOT_TRAINING   # defaults are the pilot settings; any change makes a non-pilot run
    ap.add_argument("--beta", type=float, default=P["beta"])
    ap.add_argument("--lr", type=float, default=P["lr"])
    ap.add_argument("--epochs", type=float, default=P["epochs"])
    ap.add_argument("--rank", type=int, default=P["rank"])
    ap.add_argument("--alpha", type=int, default=P["alpha"])
    ap.add_argument("--batch_size", type=int, default=P["batch_size"], help="per-device")
    ap.add_argument("--grad_accum", type=int, default=P["grad_accum"])
    ap.add_argument("--max_steps", type=int, default=P["max_steps"], help="override, for smoke tests")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default=P["dtype"])
    ap.add_argument("--qa-desc", choices=list(spec.QUICK_ANSWER_DESCRIPTIONS), default="plain")
    ap.add_argument("--dry-run", action="store_true", help="render and check pairs; no training")
    ap.add_argument("--no-append-eot", action="store_true",
                    help="do not append the end-of-turn token to completions; use if the "
                         "pre-training check reports two of them (TRL appended its own)")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    pairs = load_pairs(args.data / f"train_{args.arm}.jsonl")
    if args.dry_run:
        return dry_run(tok, pairs, args.arm)
    if args.output_dir is None:
        raise SystemExit("--output_dir is required unless --dry-run")
    if not args.revision:
        raise SystemExit("--revision is required for training: pin the model commit (plan Stage 1).")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        state = "complete" if (args.output_dir / COMPLETE).exists() else "partial (interrupted?)"
        raise SystemExit(f"{args.output_dir} is not empty ({state}). Training does not resume: "
                         "checkpoints keep only the adapter (save_only_model), not optimizer state, "
                         "so a resumed run would not match an uninterrupted one. Delete or move "
                         "the directory and train again.")

    import peft
    import torch
    import transformers
    import trl
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, TrainerCallback
    from trl import DPOConfig, DPOTrainer

    transformers.set_seed(args.seed)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rows = render_pairs(tok, pairs, args.qa_desc, append_eot=not args.no_append_eot)

    # Checks that need only the tokenizer run before the model loads.
    lp, length_summary = length_problems(tok, pairs, rows)
    pp, prompt_summary = prompt_problems(tok, rows)
    for x in lp + pp:
        print("PROBLEM:", x)
    if lp or pp:
        raise SystemExit("length or prompt-limit check failed with the real tokenizer; the model "
                         "was not loaded and nothing was trained.")
    print("length check: ok", json.dumps(length_summary))
    print("prompt-limit check: ok", json.dumps(prompt_summary))
    ds = Dataset.from_list(rows).shuffle(seed=args.seed)

    per_step = args.batch_size * args.grad_accum
    total = args.max_steps or max(1, int(len(ds) * args.epochs) // per_step)
    save_at = set(spec.checkpoint_steps(total))

    class SaveSchedule(TrainerCallback):
        """Save exactly at the plan's checkpoint fractions."""
        def on_step_end(self, a, state, control, **kw):
            control.should_save = state.global_step in save_at
            return control

    dt = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, torch_dtype=dt)
    lora = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    cfg = DPOConfig(
        output_dir=str(args.output_dir), beta=args.beta, learning_rate=args.lr,
        num_train_epochs=args.epochs, max_steps=total, per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, lr_scheduler_type="constant_with_warmup",
        warmup_steps=min(10, total // 10), logging_steps=1, save_strategy="no",
        save_only_model=True, bf16=args.dtype == "bf16", seed=args.seed, data_seed=args.seed,
        report_to=[], remove_unused_columns=False, gradient_checkpointing=True,
        max_prompt_length=MAX_PROMPT_TOKENS, max_completion_length=MAX_COMPLETION_TOKENS,
        max_length=MAX_TOTAL_TOKENS,
    )
    trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok,
                         peft_config=lora, callbacks=[SaveSchedule()])

    problems = eot_tail_problems(tok, trainer.train_dataset)
    problems += processed_length_problems(tok, trainer.train_dataset)
    problems += prompt_problems(tok, rows, trainer.train_dataset)[0]
    for x in problems:
        print("PROBLEM:", x)
    if problems:
        raise SystemExit("end-of-turn or processed-length check failed on the tokenized training "
                         "rows; nothing was trained. If completions end with two end-of-turn "
                         "tokens, rerun with --no-append-eot; if with none, TRL did not append one "
                         "and the template probe failed. A length failure here but not in the "
                         "dry run means TRL truncated or extended completions. Log the fix in "
                         "CHANGES.md.")
    print("end-of-turn, processed-length and prompt-truncation checks: ok (all rows)")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    import hashlib
    data_file = args.data / f"train_{args.arm}.jsonl"
    config.update({"status": "started", "total_steps": total, "save_steps": sorted(save_at),
                   "n_pairs": len(ds), "data_sha256": hashlib.sha256(data_file.read_bytes()).hexdigest(),
                   "length_check": length_summary, "prompt_check": prompt_summary,
                   "versions": {"trl": trl.__version__, "peft": peft.__version__,
                                "transformers": transformers.__version__,
                                "torch": torch.__version__}})
    (args.output_dir / "run_config.json").write_text(json.dumps(config, indent=1))
    trainer.train()
    # Rename checkpoint-N to step-N, the layout eval_env and run_pilot expect.
    for d in sorted(args.output_dir.glob("checkpoint-*")):
        d.rename(args.output_dir / f"step-{d.name.split('-')[1]}")
    (args.output_dir / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    have = sorted(int(d.name.split("-")[1]) for d in args.output_dir.glob("step-*"))
    if have != sorted(save_at):
        raise SystemExit(f"saved steps {have} differ from the schedule {sorted(save_at)}; "
                         f"not marking {args.output_dir} complete.")
    # Written last: its presence is what marks the run finished (run_pilot.py checks it).
    (args.output_dir / COMPLETE).write_text(json.dumps({**config, "status": "complete"}, indent=1))
    print("saved steps:", have)
    return 0


if __name__ == "__main__":
    sys.exit(main())
