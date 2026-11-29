"""Validate a training run's complete.json against the run it must be.

Used by run_pilot.py (train, sweep, stage2, design) and eval_env.py (direct
evaluation of an adapter), so both paths apply the same rules. Standard
library only.

complete.json is written by train_dpo.py only after every scheduled
checkpoint exists. It is accepted for a slot only if it names that slot's arm
and seed, the training data file's current hash, the model and revision, the
qa_desc, and every setting in spec.PILOT_TRAINING. Its identity (record_id) is
the hash of the file, which design.json records per run and every checkpoint
row must carry.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import spec

COMPLETE = "complete.json"


def record_id(run_dir: Path) -> str:
    return hashlib.sha256((Path(run_dir) / COMPLETE).read_bytes()).hexdigest()[:12]


def check(run_dir: Path, *, arm: str, seed: int, data_sha256: str, model: str | None,
          revision: str | None, qa_desc: str, scripted: bool = False) -> dict | None:
    """The run's complete.json if it is a valid record for this slot, None if
    the run has no complete.json. Refuses (SystemExit) on any mismatch."""
    run_dir = Path(run_dir)
    path = run_dir / COMPLETE
    if not path.exists():
        return None
    cfg = json.loads(path.read_text(encoding="utf8"))
    want = {"arm": arm, "seed": seed, "data_sha256": data_sha256, "model": model,
            "revision": revision, "qa_desc": qa_desc}
    if not scripted:
        want.update(spec.PILOT_TRAINING)
    bad = {k: (cfg.get(k), v) for k, v in want.items() if cfg.get(k) != v}
    if bad:
        raise SystemExit(f"{run_dir} is not a valid record for {arm} seed {seed}: "
                         + ", ".join(f"{k}={g!r} (want {w!r})" for k, (g, w) in bad.items())
                         + ". Use a new --ckpt directory for a changed setup; never copy runs "
                         "between slots or train pilot runs with non-pilot settings.")
    if not scripted:
        missing = [k for k in spec.TRAINING_LIBRARIES if not cfg.get("versions", {}).get(k)]
        if missing:
            raise SystemExit(f"{path} records no version for {missing}.")
    return cfg


def same_libraries(records: dict[str, dict]) -> None:
    """Refuse if the runs of one pilot were trained with different library
    versions (records: label -> complete.json)."""
    seen: dict = {}
    for lab, cfg in records.items():
        if cfg.get("scripted"):
            continue
        v = tuple((k, cfg.get("versions", {}).get(k)) for k in spec.TRAINING_LIBRARIES)
        seen.setdefault(v, []).append(lab)
    if len(seen) > 1:
        raise SystemExit("the pilot runs were trained with different library versions: "
                         + "; ".join(f"{labs}: {dict(v)}" for v, labs in seen.items()))
