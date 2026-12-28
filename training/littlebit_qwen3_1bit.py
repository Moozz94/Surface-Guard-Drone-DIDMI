"""
Drone-Only Knowledge Distillation + 1.0-bit LittleBit QAT Runner for Qwen3-1.7B.

IMPORTANT:
  - SamsungLabs/LittleBit is CC BY-NC 4.0 -> use strictly for LEARNING / R&D experiments.
  - Targets Transformer/LLM nn.Linear layers (Qwen3 is officially supported by LittleBit).
  - Real-time collision avoidance (high-speed oncoming objects / TTC) and flight control
    MUST run in fast deterministic/vision specialists (30-60+ Hz), NOT inside a 10B-15B LLM!
  - Local Windows GTX 960M cannot run torch+cu128 LittleBit QAT -> run on Colab/Kaggle Linux CUDA
    (L4/A100 preferred because LittleBit main.py uses bf16=True).

Usage:
  1) Preview drone-only multi-specialist distillation corpus on CPU:
       python training/littlebit_qwen3_1bit.py --dry-run --out-dir runs/lb_preview
  2) Pack HF Dataset + print/run LittleBit 1.0-bit command on Linux CUDA GPU:
       python training/littlebit_qwen3_1bit.py --pack-dataset --littlebit-dir /content/LittleBit --run
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from training.qlora_worldstate_qwen import generate_balanced_dataset

COORD_SYSTEM = (
    "You are DIDMI's advisory drone coordinator. Fuse compact specialist reports "
    "(surface_guard, daa_obstacle_ttc, rth_battery) into strict JSON: "
    '{"action":"CONTINUE|AVOID_LEFT|AVOID_RIGHT|CLIMB_CLEAR|HOLD|ABORT_WATER|DIVERT_PICKUP|EMERGENCY_PERCH|LAND_OK",'
    '"rth_possible":bool,"pilot_pickup_required":bool,"reason":"concise 1-line logic"}. '
    "Never bypass hard safety/collision vetoes."
)


def generate_multi_specialist_corpus(out_jsonl: Path, sg_count: int = 300, daa_count: int = 200, seed: int = 42) -> int:
    """Combine Surface Guard rules + multi-specialist detect-and-avoid (DAA) / rendezvous cases."""
    rng = random.Random(seed)
    tmp_sg = out_jsonl.parent / "_sg_tmp.jsonl"
    generate_balanced_dataset(tmp_sg, count=sg_count, seed=seed)
    rows = [json.loads(line) for line in tmp_sg.read_text(encoding="utf-8").splitlines() if line.strip()]
    tmp_sg.unlink(missing_ok=True)

    # Preview full-DIDMI multi-specialist reasoning (collision avoidance, TTC, combined conflicts)
    for _ in range(daa_count):
        bearing = rng.choice(["FRONT", "LEFT", "RIGHT"])
        closing_mps = round(rng.uniform(2.0, 18.0), 1)
        dist_m = round(rng.uniform(4.0, 45.0), 1)
        ttc_s = round(dist_m / max(0.1, closing_mps), 2)
        sf = rng.choice(["SAFE_LAND", "WATER", "LOOSE_CANOPY", "SINKHOLE"])
        batt = round(rng.uniform(4.0, 90.0), 1)
        rth_need = round(rng.uniform(10.0, 60.0), 1)
        rth_ok = batt > rth_need
        pickup = not rth_ok

        if ttc_s <= 2.5:
            if bearing == "LEFT":
                act = "AVOID_RIGHT"
            elif bearing == "RIGHT":
                act = "AVOID_LEFT"
            else:
                act = "CLIMB_CLEAR"
            why = f"High-speed oncoming object {bearing} (TTC={ttc_s}s, {closing_mps} m/s) -> immediate {act}; surface={sf}."
        elif sf == "WATER" and not rth_ok:
            act = "ABORT_WATER"
            why = f"No immediate collision (TTC={ttc_s}s), WATER below and RTH unreachable -> abort water landing, divert for pilot pickup."
        elif not rth_ok:
            act = "DIVERT_PICKUP"
            why = f"RTH unreachable (batt={batt}% < need={rth_need}%); clear path (TTC={ttc_s}s) -> divert to safe pickup spot."
        elif sf != "SAFE_LAND":
            act = "HOLD"
            why = f"Clear TTC ({ttc_s}s) but unsafe surface {sf}; hold/relocate."
        else:
            act = "CONTINUE"
            why = f"Nominal multi-specialist state (TTC={ttc_s}s, RTH OK, {sf})."

        payload = {
            "surface_guard": {"surface_type": sf, "is_solid": sf == "SAFE_LAND"},
            "daa_obstacle": {"bearing": bearing, "dist_m": dist_m, "closing_mps": closing_mps, "ttc_s": ttc_s},
            "rth_battery": {"battery_pct": batt, "rth_need_pct": rth_need, "rth_possible": rth_ok, "pilot_pickup_required": pickup},
        }
        target = {
            "action": act,
            "rth_possible": rth_ok,
            "pilot_pickup_required": pickup,
            "reason": why,
        }
        rows.append({"messages": [
            {"role": "system", "content": COORD_SYSTEM},
            {"role": "user", "content": json.dumps(payload, separators=(",", ":"))},
            {"role": "assistant", "content": json.dumps(target, separators=(",", ":"))},
        ]})

    rng.shuffle(rows)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return len(rows)


def pack_for_littlebit(jsonl_path: Path, dataset_dir: Path, model_id: str, seq_len: int = 256) -> None:
    """Tokenize and pack distilled JSONL into a Dataset.save_to_disk folder for LittleBit --dataset_dir."""
    from datasets import Dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    texts = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        msgs = json.loads(line)["messages"]
        try:
            texts.append(tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False))
        except TypeError:
            texts.append(tok.apply_chat_template(msgs, tokenize=False))

    enc = tok(texts, truncation=True, padding="max_length", max_length=seq_len)
    labels = [[t if m == 1 else -100 for t, m in zip(ids, mask)] for ids, mask in zip(enc["input_ids"], enc["attention_mask"])]
    ds = Dataset.from_dict({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels})
    dataset_dir.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(dataset_dir))
    print(f"Packed {len(ds)} examples (seq_len={seq_len}) -> {dataset_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Drone-distilled 1.0-bit LittleBit QAT runner for Qwen3-1.7B")
    ap.add_argument("--model-id", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/littlebit_didmi"))
    ap.add_argument("--littlebit-dir", type=Path, default=Path("/content/LittleBit"))
    ap.add_argument("--sg-count", type=int, default=300)
    ap.add_argument("--daa-count", type=int, default=200)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--dry-run", action="store_true", help="Generate corpus JSONL only (CPU)")
    ap.add_argument("--pack-dataset", action="store_true", help="Tokenize into LittleBit --dataset_dir")
    ap.add_argument("--run", action="store_true", help="Execute LittleBit main.py (single Linux CUDA GPU)")
    args = ap.parse_args()

    jsonl_path = args.out_dir / "didmi_distill_corpus.jsonl"
    ds_dir = args.out_dir / "packed_dataset"
    total = generate_multi_specialist_corpus(jsonl_path, sg_count=args.sg_count, daa_count=args.daa_count)
    print(f"Generated {total} drone-distilled multi-specialist examples -> {jsonl_path}")
    if args.dry_run:
        return

    if args.pack_dataset or args.run:
        pack_for_littlebit(jsonl_path, ds_dir, args.model_id)

    cmd = [
        sys.executable, str(args.littlebit_dir / "main.py"),
        "--model_id", args.model_id,
        "--dataset_dir", str(ds_dir),
        "--save_dir", str(args.out_dir / "outputs"),
        "--f_name", "qwen3_1p7b_didmi_1bit",
        "--num_train_epochs", str(args.epochs),
        "--per_device_train_batch_size", "2",
        "--gradient_accumulation_steps", "4",
        "--lr", "4e-5",
        "--report", "tensorboard",
        "--quant_func", "SmoothSign",
        "--quant_mod", "LittleBitLinear",
        "--eff_bit", "1.0",
        "--residual", "True",
        "--use_itq", "True",
        "--teacher_offload", "accelerate",
        "--ce_chunk_size", "256",
        "--empty_cache_steps", "10",
    ]
    print("LittleBit 1.0-bit command:\n  " + " ".join(cmd))
    if args.run:
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
