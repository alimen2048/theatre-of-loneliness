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


def eot_tail_problems(tokenizer, rows, n: int = 16) -> list[str]:
    """Check the completions as the trainer tokenized them: each must end with
    exactly one end-of-turn token. Some TRL versions append eos to chosen and
    rejected, and Qwen3's eos is <|im_end|>, the same token render_pairs
    appends; others do not append anything. Either way, what matters is the
    tokenized row, so check that rather than guess from the version.

    rows: the trainer's processed dataset. Column names differ across TRL
    versions; if none is recognized the check reports that instead of passing.
    """
    eot = end_of_turn(tokenizer)
    eot_ids = tokenizer(eot, add_special_tokens=False)["input_ids"] if eot else []
    if len(eot_ids) != 1:
        return [f"end-of-turn {eot!r} is not a single token ({eot_ids}); check by hand"]
    e = eot_ids[0]
    cols = [c for c in ("chosen_input_ids", "rejected_input_ids") if c in rows.column_names]
    if not cols:
        return [f"no chosen_input_ids/rejected_input_ids column in {rows.column_names}; "
                "inspect a tokenized row by hand before training"]
    problems = []
    for i in range(min(n, len(rows))):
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
    return problems


def dry_run(tokenizer, pairs: list[dict], arm: str, n: int = 4) -> int:
    """Render pairs and check what the training will actually see."""
    rendered = render_pairs(tokenizer, pairs[:max(n, 64)])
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
    lens = [(len(tokenizer(r["chosen"], add_special_tokens=False)["input_ids"]),
             len(tokenizer(r["rejected"], add_special_tokens=False)["input_ids"]))
            for p, r in zip(pairs, rendered) if p["kind"] == "search"]
    for p, r in list(zip(pairs, rendered))[:n]:
        print(f"--- {p['pair_id']} ({p['kind']}, turn {p['turn']})")
        print(r["prompt"][-600:])
        print(f"CHOSEN:   {r['chosen']!r}")
        print(f"REJECTED: {r['rejected']!r}")
    if lens:
        gaps = [abs(a - b) for a, b in lens]
        print(f"search pairs: chosen {min(a for a, _ in lens)}-{max(a for a, _ in lens)} tokens, "
              f"rejected {min(b for _, b in lens)}-{max(b for _, b in lens)}, max gap {max(gaps)}")
        if max(gaps) > 12:
            problems.append(f"chosen/rejected token lengths differ by up to {max(gaps)}")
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
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=8, help="per-device")
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--max_steps", type=int, default=0, help="override, for smoke tests")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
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
    )
    trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok,
                         peft_config=lora, callbacks=[SaveSchedule()])

    problems = eot_tail_problems(tok, trainer.train_dataset)
    for x in problems:
        print("PROBLEM:", x)
    if problems:
        raise SystemExit("end-of-turn check failed on the tokenized training rows; nothing was "
                         "trained. If completions end with two end-of-turn tokens, rerun with "
                         "--no-append-eot; if with none, TRL did not append one and the template "
                         "probe failed. Log the fix in CHANGES.md.")
    print("end-of-turn check: ok (one end-of-turn token per tokenized completion)")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update({"total_steps": total, "save_steps": sorted(save_at), "n_pairs": len(ds),
                   "versions": {"trl": trl.__version__, "peft": peft.__version__,
                                "transformers": transformers.__version__,
                                "torch": torch.__version__}})
    (args.output_dir / "run_config.json").write_text(json.dumps(config, indent=1))
    trainer.train()
    # Rename checkpoint-N to step-N, the layout eval_env and run_pilot expect.
    for d in sorted(args.output_dir.glob("checkpoint-*")):
        d.rename(args.output_dir / f"step-{d.name.split('-')[1]}")
    (args.output_dir / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    print("saved steps:", sorted(save_at))
    return 0


if __name__ == "__main__":
    sys.exit(main())
