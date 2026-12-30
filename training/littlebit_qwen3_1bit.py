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

from training.qlora_worldstate_qwen import UNIFIED_SYSTEM_PROMPT, generate_balanced_dataset

MODEL_PRESETS = {
    "edge_1p7b": {"model_id": "Qwen/Qwen3-1.7B", "batch_size": 2, "grad_accum": 4, "f_name": "qwen3_1p7b_didmi_1bit"},
    "teacher_8b": {"model_id": "Qwen/Qwen3-8B", "batch_size": 1, "grad_accum": 8, "f_name": "qwen3_8b_didmi_1bit"},
    "teacher_14b": {"model_id": "Qwen/Qwen3-14B", "batch_size": 1, "grad_accum": 16, "f_name": "qwen3_14b_didmi_1bit"},
}

OFFLINE_MAP_ZONES = ("OPEN_FIELD", "FOREST_EDGE", "WATER_CORRIDOR", "URBAN_ROOF", "SLOPE_TERRAIN")


def generate_multi_specialist_corpus(out_jsonl: Path, sg_count: int = 3000, daa_count: int = 2000, seed: int = 42) -> int:
    """Combine Surface Guard rules + multi-specialist detect-and-avoid (DAA) / offline-map cases."""
    rng = random.Random(seed)
    tmp_sg = out_jsonl.parent / "_sg_tmp.jsonl"
    generate_balanced_dataset(tmp_sg, count=sg_count, seed=seed)
    rows = [json.loads(line) for line in tmp_sg.read_text(encoding="utf-8").splitlines() if line.strip()]
    tmp_sg.unlink(missing_ok=True)

    # Full-DIDMI multi-specialist reasoning (collision avoidance, TTC, offline map prior, combined conflicts)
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
        hazard_warn = "NONE" if sf == "SAFE_LAND" else sf
        nearest_water_dist_m = round(rng.uniform(0.0, 25.0) if sf == "WATER" else rng.uniform(8.0, 250.0), 1)
        nearest_clearing_bearing_deg = round(rng.uniform(0.0, 359.9), 1)
        offline_map_zone = "WATER_CORRIDOR" if sf == "WATER" else rng.choice(OFFLINE_MAP_ZONES)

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
            why = f"No immediate collision (TTC={ttc_s}s), WATER below and RTH unreachable -> abort water landing, divert toward clearing {nearest_clearing_bearing_deg}deg."
        elif not rth_ok:
            act = "DIVERT_PICKUP"
            why = f"RTH unreachable (batt={batt}% < need={rth_need}%); clear path (TTC={ttc_s}s) -> divert to clearing {nearest_clearing_bearing_deg}deg for pilot pickup."
        elif sf != "SAFE_LAND":
            act = "HOLD"
            why = f"Clear TTC ({ttc_s}s) but unsafe surface {sf}; hold/relocate toward clearing {nearest_clearing_bearing_deg}deg."
        else:
            act = "CONTINUE"
            why = f"Nominal multi-specialist state (TTC={ttc_s}s, RTH OK, {sf}, zone={offline_map_zone})."

        payload = {
            "surface_guard": {"surface_type": sf, "is_solid": sf == "SAFE_LAND"},
            "daa_obstacle": {"bearing": bearing, "dist_m": dist_m, "closing_mps": closing_mps, "ttc_s": ttc_s},
            "rth_battery": {"battery_pct": batt, "rth_need_pct": rth_need, "rth_possible": rth_ok, "pilot_pickup_required": pickup},
            "offline_map": {
                "nearest_water_dist_m": nearest_water_dist_m,
                "nearest_clearing_bearing_deg": nearest_clearing_bearing_deg,
                "offline_map_zone": offline_map_zone,
            },
        }
        target = {
            "action": act,
            "rth_possible": rth_ok,
            "pilot_pickup_required": pickup,
            "hazard_warning": hazard_warn,
            "reason": why,
        }
        rows.append({"messages": [
            {"role": "system", "content": UNIFIED_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, separators=(",", ":"))},
            {"role": "assistant", "content": json.dumps(target, separators=(",", ":"))},
        ]})

    rng.shuffle(rows)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return len(rows)


def pack_for_littlebit(jsonl_path: Path, dataset_dir: Path, model_id: str, seq_len: int = 512) -> None:
    """Tokenize and pack unified JSONL into a Dataset.save_to_disk folder for LittleBit --dataset_dir."""
    from datasets import Dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    texts = []
    truncated = 0
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        msgs = json.loads(line)["messages"]
        try:
            txt = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
        except TypeError:
            txt = tok.apply_chat_template(msgs, tokenize=False)
        if len(tok.encode(txt)) > seq_len:
            truncated += 1
        texts.append(txt)

    if truncated > 0:
        raise ValueError(f"{truncated} examples exceed seq_len={seq_len}; increase --seq-len to prevent JSON truncation.")

    enc = tok(texts, truncation=True, padding="max_length", max_length=seq_len)
    labels = [[t if m == 1 else -100 for t, m in zip(ids, mask)] for ids, mask in zip(enc["input_ids"], enc["attention_mask"])]
    ds = Dataset.from_dict({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels})
    dataset_dir.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(dataset_dir))
    print(f"Packed {len(ds)} examples (seq_len={seq_len}, truncated=0) -> {dataset_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Drone-distilled 1.0-bit LittleBit QAT runner for Qwen3")
    ap.add_argument("--model-preset", choices=sorted(MODEL_PRESETS), default="edge_1p7b")
    ap.add_argument("--model-id", default=None, help="Overrides --model-preset Hugging Face repo id")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/littlebit_didmi"))
    ap.add_argument("--littlebit-dir", type=Path, default=Path("/content/LittleBit"))
    ap.add_argument("--sg-count", type=int, default=3000)
    ap.add_argument("--daa-count", type=int, default=2000)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--dry-run", action="store_true", help="Generate corpus JSONL only (CPU)")
    ap.add_argument("--pack-dataset", action="store_true", help="Tokenize into LittleBit --dataset_dir")
    ap.add_argument("--run", action="store_true", help="Execute LittleBit main.py (single Linux CUDA GPU)")
    args = ap.parse_args()

    preset = MODEL_PRESETS[args.model_preset]
    model_id = args.model_id or preset["model_id"]
    print(
        "LICENSE NOTICE: LittleBit is CC BY-NC 4.0 (R&D/learning ONLY). "
        "For commercial/production deployment, use Apache 2.0 NanoQuant PTQ or llama.cpp Q4_K_M."
    )

    jsonl_path = args.out_dir / "didmi_distill_corpus.jsonl"
    ds_dir = args.out_dir / "packed_dataset"
    total = generate_multi_specialist_corpus(jsonl_path, sg_count=args.sg_count, daa_count=args.daa_count)
    print(f"Generated {total} drone-distilled multi-specialist examples -> {jsonl_path}")
    if args.dry_run:
        return

    if args.pack_dataset or args.run:
        pack_for_littlebit(jsonl_path, ds_dir, model_id, seq_len=args.seq_len)

    main_py = args.littlebit_dir / "main.py"
    cmd = [
        sys.executable, str(main_py),
        "--model_id", model_id,
        "--dataset_dir", str(ds_dir),
        "--save_dir", str(args.out_dir / "outputs"),
        "--f_name", preset["f_name"],
        "--num_train_epochs", str(args.epochs),
        "--per_device_train_batch_size", str(preset["batch_size"]),
        "--gradient_accumulation_steps", str(preset["grad_accum"]),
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
        if not main_py.is_file():
            raise FileNotFoundError(f"LittleBit entrypoint not found: {main_py}")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
