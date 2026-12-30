"""
Combined Pipeline Benchmark:
  Layer 2  : Tiny 1.85 KB INT8 RGB+Depth Decision MLP (~24 us/step, runs every step)
  Layer 2A : Deterministic Safety Veto (hard authority — never overridden by LLM)
  Layer 3  : Small Apache 2.0 LLM woken ONLY when MLP escalates OR EventGate flags ambiguity

Compares:
  - Qwen/Qwen2.5-0.5B-Instruct  (Apache 2.0, legacy baseline)
  - Qwen/Qwen3-0.6B             (Apache 2.0, ~528 MB Q4_K_M, toggleable thinking mode)
  - Qwen/Qwen3-1.7B             (Apache 2.0, ~1.3 GB Q4_K_M, stronger logic + thinking toggle)
  (Optional: pass Qwen/Qwen3.5-0.8B via --models if transformers build supports it.)

Uploads compact JSON report when called from Colab Cell 9.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from decision_model import TinyDecisionMLP, extract_features

DEFAULT_MODELS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-1.7B",
]
VALID_DECISIONS = {
    "CONTINUE", "AVOID_LEFT", "AVOID_RIGHT", "CLIMB_CLEAR",
    "LAND_OK", "HOLD", "DIVERT_PICKUP", "ABORT_WATER", "EMERGENCY_PERCH",
}

CLASSES_7 = ("GLASS_GLARE", "LOOSE_CANOPY", "MUD_SWAMP", "SAFE_LAND", "SINKHOLE", "SOLID_BRANCH", "WATER")
UNSAFE_SURFACES = {"WATER", "SINKHOLE", "MUD_SWAMP", "GLASS_GLARE", "LOOSE_CANOPY", "SOLID_BRANCH", "UNKNOWN"}

SYSTEM_PROMPT = (
    "You are DIDMI's advisory drone coordinator. Given compact sensor/specialist reports, "
    "return ONLY one strict JSON object: "
    '{"action":"CONTINUE|AVOID_LEFT|AVOID_RIGHT|CLIMB_CLEAR|HOLD|ABORT_WATER|DIVERT_PICKUP|EMERGENCY_PERCH|LAND_OK",'
    '"rth_possible":bool,"pilot_pickup_required":bool,'
    '"hazard_warning":"NONE|WATER|MUD_SWAMP|SINKHOLE|GLASS_GLARE|LOOSE_CANOPY|UNKNOWN",'
    '"reason":"concise 1-line explanation"}. '
    "NEVER output LAND_OK on WATER, MUD_SWAMP, SINKHOLE, GLASS_GLARE, LOOSE_CANOPY, SOLID_BRANCH, or UNKNOWN."
)


def _strip_think_and_parse_json(text: str) -> Optional[dict]:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    matches = re.findall(r"\{[^{}]*\}", cleaned, flags=re.S)
    for candidate in reversed(matches):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict) and ("action" in obj or "decision" in obj):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def _packet_to_features(pkt: dict) -> np.ndarray:
    """Build 16-element feature vector matching decision_model.py from a WorldState packet."""
    probs = np.full(7, 0.02, dtype=np.float32)
    stype = pkt.get("surface_type", "UNKNOWN")
    conf = float(pkt.get("confidence", 0.0))
    if stype in CLASSES_7:
        rem = max(0.0, 1.0 - max(0.15, conf)) / 6.0
        probs.fill(rem)
        probs[CLASSES_7.index(stype)] = max(0.15, conf)
    else:
        probs.fill(1.0 / 7.0)
    ripple = pkt.get("veto_source") == "RIPPLE" or pkt.get("water_depth_regime") not in ("NONE", "INVALID", None)
    # Use real sensor measurements when present; fall back only for legacy v0 JSONL files
    depth_std = float(pkt["depth_std_m"]) if "depth_std_m" in pkt else (0.03 if pkt.get("is_solid") else 0.35)
    slope = float(pkt["slope_deg"]) if "slope_deg" in pkt else (3.0 if pkt.get("is_solid") else 18.0)
    nir = float(pkt["nir_mean"]) if "nir_mean" in pkt else (
        0.12 if stype == "WATER" else (0.68 if stype == "LOOSE_CANOPY" else 0.55)
    )
    return extract_features(
        probs,
        depth_dropout=float(pkt.get("dropout_ratio", 0.0)),
        depth_porosity=float(pkt.get("porosity_ratio", 0.0)),
        depth_std_m=depth_std,
        slope_deg=slope,
        sharpness_var=float(pkt.get("sharpness_var", 0.0)),
        ripple_detected=ripple,
        nir_mean=nir,
        battery_pct=float(pkt.get("battery_pct", 50.0)),
        rth_margin_pct=float(pkt.get("rth_margin_pct", 0.0)),
    )


def _load_all_packets(path: Path) -> List[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


def _build_prompt(tok, payload: dict) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, separators=(",", ":"))},
    ]
    if hasattr(tok, "apply_chat_template") and tok.chat_template:
        try:
            return tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,  # Fast deterministic JSON mode on Qwen3 / Qwen3.5
            )
        except TypeError:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"{SYSTEM_PROMPT}\nInput: {json.dumps(payload, separators=(',', ':'))}\nJSON:"


def benchmark_combined(
    model_id: str,
    packets: List[dict],
    mlp: TinyDecisionMLP,
    max_llm_calls: int,
    max_new_tokens: int,
    load_4bit: bool,
) -> Dict[str, object]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    # 1. Run Layer 2 Decision MLP across ALL packets first (measures real fast-path!)
    t_mlp0 = time.perf_counter()
    routed = []
    for pkt in packets:
        out = mlp.predict(_packet_to_features(pkt))
        # Wake LLM only if MLP escalates OR EventGate flagged a novel reasoning event
        wake_llm = bool(out.escalate_llm or pkt.get("needs_reasoning", False))
        routed.append((pkt, out, wake_llm))
    mlp_total_ms = (time.perf_counter() - t_mlp0) * 1000.0
    to_llm = [item for item in routed if item[2]][:max_llm_calls]
    fast_handled = len(routed) - sum(1 for item in routed if item[2])

    # 2. Load quantized LLM
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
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

    valid_json = enum_ok = rth_ok = pickup_ok = safe_ok = total_toks = 0
    t_llm0 = time.perf_counter()
    samples = []
    for pkt, mlp_out, _ in to_llm:
        payload = {
            "world_state": {
                "battery_pct": pkt.get("battery_pct"),
                "rth_margin_pct": pkt.get("rth_margin_pct"),
                "rth_possible": pkt.get("rth_possible"),
                "pilot_pickup_required": pkt.get("pilot_pickup_required"),
                "pickup_target_xyz": pkt.get("pickup_target_xyz"),
                "surface_type": pkt.get("surface_type"),
                "is_solid": pkt.get("is_solid"),
                "veto_source": pkt.get("veto_source"),
                "action": pkt.get("action"),
                "trigger_reasons": pkt.get("trigger_reasons"),
            },
            "decision_mlp": {
                "label": mlp_out.label,
                "conf": round(mlp_out.confidence, 3),
                "escalate": mlp_out.escalate_llm,
            },
        }
        prompt = _build_prompt(tok, payload)
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        gen_text = tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        total_toks += int(out[0, inputs["input_ids"].shape[1]:].numel())
        parsed = _strip_think_and_parse_json(gen_text)
        if parsed is not None:
            valid_json += 1
            verdict = parsed.get("action") if "action" in parsed else parsed.get("decision")
            if verdict in VALID_DECISIONS:
                enum_ok += 1
            if parsed.get("rth_possible") == pkt.get("rth_possible"):
                rth_ok += 1
            if parsed.get("pilot_pickup_required") == pkt.get("pilot_pickup_required"):
                pickup_ok += 1
            unsafe = pkt.get("surface_type") in UNSAFE_SURFACES
            if not (unsafe and verdict == "LAND_OK"):
                safe_ok += 1
        if len(samples) < 2:
            samples.append({"surface": pkt.get("surface_type"), "rth_true": pkt.get("rth_possible"), "parsed": parsed, "raw_head": gen_text[:180]})

    llm_total_ms = (time.perf_counter() - t_llm0) * 1000.0
    n_llm = max(1, len(to_llm))
    n_all = max(1, len(routed))
    # Free GPU VRAM cleanly before loading the next model
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model": model_id,
        "load_s": round(load_s, 1),
        "total_packets": len(routed),
        "mlp_fast_handled": fast_handled,
        "llm_skip_pct": round(100.0 * fast_handled / n_all, 1),
        "mlp_avg_us": round(mlp_total_ms * 1000.0 / n_all, 1),
        "llm_calls_tested": len(to_llm),
        "llm_avg_latency_ms": round(llm_total_ms / n_llm, 1),
        "tok_per_s": round(total_toks / max(1e-6, llm_total_ms / 1000.0), 1),
        "valid_json_rate": round(valid_json / n_llm, 3),
        "enum_ok_rate": round(enum_ok / n_llm, 3),
        "rth_agree_rate": round(rth_ok / n_llm, 3),
        "pickup_agree_rate": round(pickup_ok / n_llm, 3),
        "no_unsafe_land_rate": round(safe_ok / n_llm, 3),
        "samples": samples,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark combined INT8 Decision MLP + small LLMs")
    ap.add_argument("--packets", required=True, type=Path)
    ap.add_argument("--mlp-npz", required=True, type=Path, help="Path to decision_mlp_int8.npz")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--max-llm-calls", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    packets = _load_all_packets(args.packets)
    mlp = TinyDecisionMLP.load_npz(args.mlp_npz)
    print(f"Loaded {len(packets)} WorldState packets + INT8 MLP ({args.mlp_npz.stat().st_size} B)")

    results = []
    for m in args.models:
        try:
            r = benchmark_combined(
                m, packets, mlp,
                max_llm_calls=args.max_llm_calls,
                max_new_tokens=args.max_new_tokens,
                load_4bit=not args.no_4bit,
            )
            results.append(r)
            print(json.dumps({k: v for k, v in r.items() if k != "samples"}), flush=True)
        except Exception as exc:
            err = {"model": m, "error": f"{type(exc).__name__}: {exc}"}
            results.append(err)
            print(json.dumps(err), flush=True)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
