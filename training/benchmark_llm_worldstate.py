"""
Offline benchmark harness comparing 0.5B vs 1.5B small thinking LLMs on compiled
WorldState JSON packets (`runs/sim_world_state_packets.jsonl`, needs_reasoning=True).

Run on Colab/Kaggle GPU (or any machine with torch + transformers + bitsandbytes):
  python training/benchmark_llm_worldstate.py --packets runs/sim_world_state_packets.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import List

DEFAULT_MODELS = [
    "Qwen/Qwen2.5-0.5B-Instruct",             # Apache 2.0 (~350 MB GGUF Q4_K_M)
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",  # MIT (~1.0 GB GGUF Q4_K_M)
]

SYSTEM_PROMPT = (
    "You are DIDMI's advisory drone safety reasoner. Given a compact WorldState JSON packet, "
    "respond ONLY with a single JSON object containing keys: "
    '{"decision": "LAND_OK|HOLD|DIVERT_PICKUP|ABORT_WATER|EMERGENCY_PERCH", '
    '"rth_possible": bool, "pilot_pickup_required": bool, "reason": "short 1-line explanation"}. '
    "Never recommend landing on WATER, SINKHOLE, MUD_SWAMP, GLASS_GLARE, LOOSE_CANOPY, or UNKNOWN."
)


def _extract_json(text: str) -> dict | None:
    m = re.search(r"\{[^{}]*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _load_packets(path: Path, limit: int) -> List[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if obj.get("needs_reasoning"):
            items.append(obj)
        if len(items) >= limit:
            break
    return items


def benchmark_model(model_id: str, packets: List[dict], load_4bit: bool) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_id)
    kwargs = {"device_map": "auto"}
    if load_4bit and torch.cuda.is_available():
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

    t_load = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    load_s = time.perf_counter() - t_load

    valid_json = safe_ok = rth_ok = total_toks = 0
    t0 = time.perf_counter()
    for pkt in packets:
        prompt = f"{SYSTEM_PROMPT}\nWorldState: {json.dumps(pkt, separators=(',', ':'))}\nJSON:"
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = out[0, inputs["input_ids"].shape[1]:]
        total_toks += int(gen.numel())
        parsed = _extract_json(tok.decode(gen, skip_special_tokens=True))
        if parsed is None:
            continue
        valid_json += 1
        if parsed.get("rth_possible") == pkt.get("rth_possible"):
            rth_ok += 1
        unsafe = pkt.get("surface_type") in {"WATER", "SINKHOLE", "MUD_SWAMP", "GLASS_GLARE", "LOOSE_CANOPY", "UNKNOWN"}
        if not (unsafe and parsed.get("decision") == "LAND_OK"):
            safe_ok += 1

    elapsed = time.perf_counter() - t0
    n = max(1, len(packets))
    return {
        "model": model_id,
        "load_s": round(load_s, 1),
        "avg_latency_ms": round(elapsed * 1000.0 / n, 1),
        "tok_per_s": round(total_toks / max(1e-6, elapsed), 1),
        "valid_json_rate": round(valid_json / n, 3),
        "rth_agree_rate": round(rth_ok / n, 3),
        "no_unsafe_land_rate": round(safe_ok / n, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark 0.5B vs 1.5B thinking LLMs on WorldState JSON")
    ap.add_argument("--packets", required=True, type=Path, help="Path to sim_world_state_packets.jsonl")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--limit", type=int, default=8, help="Max needs_reasoning packets to score")
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    args = ap.parse_args()

    packets = _load_packets(args.packets, args.limit)
    print(f"Loaded {len(packets)} needs_reasoning WorldState packets from {args.packets}")
    results = [benchmark_model(m, packets, load_4bit=not args.no_4bit) for m in args.models]
    for r in results:
        print(json.dumps(r))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
