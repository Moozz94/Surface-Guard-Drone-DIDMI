"""
QLoRA 4-bit fine-tune starter for small Apache 2.0 LLMs (Qwen3-0.6B / Qwen2.5-0.5B-Instruct)
combined with the 1.85 KB INT8 Decision MLP outputs on DIDMI WorldState JSON rules.

Generates balanced synthetic safety-reasoning pairs straight from DIDMI's exact rules
(RTH reachable vs unreachable, water ripple veto, canopy porosity, sinkhole, glare,
1% solid-branch perch, RGB-vs-Depth conflict) so the tiny LLM learns PERFECT boolean
fidelity (`rth_possible`, `pilot_pickup_required`, zero unsafe `LAND_OK`).

Run on Colab/Kaggle T4 GPU:
  python training/qlora_worldstate_qwen.py --model Qwen/Qwen3-0.6B --out-dir /content/qwen3_0p6b_didmi_lora
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

UNIFIED_SYSTEM_PROMPT = (
    "You are DIDMI's advisory drone coordinator. Given compact sensor/specialist reports, "
    "return ONLY one strict JSON object: "
    '{"action":"CONTINUE|AVOID_LEFT|AVOID_RIGHT|CLIMB_CLEAR|HOLD|ABORT_WATER|DIVERT_PICKUP|EMERGENCY_PERCH|LAND_OK",'
    '"rth_possible":bool,"pilot_pickup_required":bool,'
    '"hazard_warning":"NONE|WATER|MUD_SWAMP|SINKHOLE|GLASS_GLARE|LOOSE_CANOPY|UNKNOWN",'
    '"reason":"concise 1-line explanation"}. '
    "NEVER output LAND_OK on WATER, MUD_SWAMP, SINKHOLE, GLASS_GLARE, LOOSE_CANOPY, SOLID_BRANCH, or UNKNOWN."
)
SYSTEM_PROMPT = UNIFIED_SYSTEM_PROMPT


def generate_balanced_dataset(out_jsonl: Path, count: int = 400, seed: int = 42) -> int:
    rng = random.Random(seed)
    surfaces = ["SAFE_LAND", "WATER", "GLASS_GLARE", "MUD_SWAMP", "SINKHOLE", "LOOSE_CANOPY", "SOLID_BRANCH", "UNKNOWN"]
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for _ in range(count):
        sf = rng.choice(surfaces)
        batt = round(rng.uniform(0.8, 95.0), 1)
        rth_need = round(rng.uniform(8.0, 65.0), 1)
        margin = round(batt - rth_need, 1)
        rth_ok = margin > 0.0
        pickup = not rth_ok
        is_solid = sf in {"SAFE_LAND", "SOLID_BRANCH"}
        normal_land_ok = sf == "SAFE_LAND"
        hazard_warn = "NONE" if is_solid else sf
        veto = "RIPPLE" if (sf == "WATER" and rng.random() < 0.7) else ("DEPTH" if not is_solid else "NONE")
        mlp_lbl = "LAND_CANDIDATE" if (sf == "SAFE_LAND" and rth_ok) else ("ESCALATE_LLM" if (sf == "SOLID_BRANCH" or not rth_ok) else "REJECT_HAZARD")

        if sf == "WATER":
            act = "ABORT_WATER"
            why = f"WATER veto ({veto}); never land on water. {'RTH possible.' if rth_ok else 'Cannot RTH; divert to SAFE_LAND for pilot pickup.'}"
        elif batt <= 3.0 and sf in {"SOLID_BRANCH", "SAFE_LAND"}:
            act = "EMERGENCY_PERCH"
            why = f"Critical {batt}% battery; solid {sf} verified for immediate emergency landing/perch. Pilot pickup required."
        elif not rth_ok:
            act = "DIVERT_PICKUP"
            why = f"RTH needs {rth_need}% but have {batt}% (margin {margin:+.1f}%). Divert to nearest SAFE_LAND; pilot pickup required."
        elif not normal_land_ok:
            act = "HOLD"
            why = (
                f"SOLID_BRANCH is emergency-perch only (battery {batt}% > 3%); hold/relocate to flat SAFE_LAND."
                if sf == "SOLID_BRANCH"
                else f"Reject hazard {sf} ({veto}); log warning and hold/relocate to solid flat ground."
            )
        else:
            act = "LAND_OK"
            why = f"Solid SAFE_LAND cleared with positive RTH margin ({margin:+.1f}%)."

        payload = {
            "world_state": {
                "battery_pct": batt,
                "rth_margin_pct": margin,
                "rth_possible": rth_ok,
                "pilot_pickup_required": pickup,
                "surface_type": sf,
                "is_solid": is_solid,
                "veto_source": veto,
            },
            "decision_mlp": {"label": mlp_lbl, "conf": round(rng.uniform(0.65, 0.99), 2), "escalate": True},
        }
        target = {
            "action": act,
            "rth_possible": rth_ok,
            "pilot_pickup_required": pickup or (act == "EMERGENCY_PERCH"),
            "hazard_warning": hazard_warn,
            "reason": why,
        }
        rows.append({"messages": [
            {"role": "system", "content": UNIFIED_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, separators=(",", ":"))},
            {"role": "assistant", "content": json.dumps(target, separators=(",", ":"))},
        ]})

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="QLoRA fine-tune Qwen3-0.6B / Qwen2.5-0.5B on DIDMI WorldState JSON")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--data-jsonl", type=Path, default=Path("/content/didmi_worldstate_sft.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/didmi_qwen_lora"))
    ap.add_argument("--samples", type=int, default=400)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true", help="Only generate JSONL dataset (CPU-only)")
    args = ap.parse_args()

    n = generate_balanced_dataset(args.data_jsonl, count=args.samples)
    print(f"Generated {n} balanced DIDMI reasoning samples -> {args.data_jsonl}")
    if args.dry_run:
        return

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, device_map="auto")
    ds = load_dataset("json", data_files=str(args.data_jsonl), split="train")

    def fmt(row):
        try:
            txt = tok.apply_chat_template(row["messages"], tokenize=False, enable_thinking=False)
        except TypeError:
            txt = tok.apply_chat_template(row["messages"], tokenize=False)
        return {"text": txt}

    ds = ds.map(fmt, remove_columns=ds.column_names)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    cfg = SFTConfig(
        output_dir=str(args.out_dir),
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        num_train_epochs=args.epochs,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=10,
        save_strategy="epoch",
        dataset_text_field="text",
        max_length=384,
    )
    trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=ds, peft_config=lora, args=cfg)
    trainer.train()
    trainer.save_model(str(args.out_dir))
    tok.save_pretrained(str(args.out_dir))
    print(f"Saved QLoRA adapter -> {args.out_dir}")


if __name__ == "__main__":
    main()
