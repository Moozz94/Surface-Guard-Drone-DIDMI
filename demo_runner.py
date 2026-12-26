"""
Quick CPU-only standalone demo for didmi-surface-guard.
Walks through: Dry Land -> Water -> Loose Leafy Canopy -> Solid Wood Branch (1% Emergency Perch).
"""
from __future__ import annotations

import numpy as np
from battery_rth_guard import GuardConfig
from flight_loop_hook import SurfaceGuardModule

try:
    import cv2
except ImportError:
    cv2 = None


def _synthetic_patch(kind: str, alt_m: float):
    h, w = 36, 36
    rng = np.random.default_rng(7)
    if kind == "SAFE_LAND":
        rgb = np.clip(
            np.full((h, w, 3), (145, 138, 120), dtype=np.int16) + rng.integers(-8, 9, size=(h, w, 3)),
            0, 255,
        ).astype(np.uint8)
        depth = np.full((h, w), alt_m, dtype=np.float32) + rng.normal(0, 0.01, (h, w)).astype(np.float32)
        nir = np.full((h, w), 0.62, dtype=np.float32)
    elif kind == "WATER":
        rgb = np.full((h, w, 3), (40, 85, 135), dtype=np.uint8)
        depth = np.full((h, w), np.nan, dtype=np.float32)
        nir = np.full((h, w), 0.10, dtype=np.float32)
    elif kind == "LOOSE_CANOPY":
        rgb = np.full((h, w, 3), (45, 145, 45), dtype=np.uint8)
        depth = np.full((h, w), alt_m, dtype=np.float32)
        depth[rng.random((h, w)) < 0.32] = alt_m + 1.8  # fall-through gaps
        nir = np.full((h, w), 0.72, dtype=np.float32)
    else:  # SOLID_BRANCH
        rgb = np.full((h, w, 3), (45, 140, 45), dtype=np.uint8)
        depth = np.full((h, w), alt_m + 1.4, dtype=np.float32)
        nir = np.full((h, w), 0.70, dtype=np.float32)
        bark = np.clip(
            np.full((12, 24, 3), (118, 86, 62), dtype=np.int16) + rng.integers(-12, 13, size=(12, 24, 3)),
            0, 255,
        ).astype(np.uint8)
        rgb[12:24, 6:30] = bark
        depth[12:24, 6:30] = alt_m
        nir[12:24, 6:30] = 0.42
    return rgb, depth, nir


def main() -> None:
    cfg = GuardConfig(total_flight_time_s=100.0, reserve_buffer_s=4.0, warn_margin_s=10.0)
    mod = SurfaceGuardModule(home_xyz=(0.0, 0.0, 2.0), cfg=cfg)

    phases = [
        ("Cruise over Dry Land",        (2.0,  0.0, 2.0), 80.0, "SAFE_LAND",    9.81),
        ("Crossing Water (50% Recalc)", (10.0, 0.0, 2.0), 50.2, "WATER",        9.81),
        ("Low Battery over Canopy",     (18.0, 0.0, 1.5),  2.5, "LOOSE_CANOPY", 9.81),
        ("1% Perch on Solid Branch",    (20.0, 0.0, 1.2),  0.95, "SOLID_BRANCH", 9.81),
        ("Branch Contact -> Disarm",    (20.0, 0.0, 1.0),  0.85, "SOLID_BRANCH", 15.8),
    ]

    last_frame = None
    for title, xyz, batt, surf, accel in phases:
        mod.guard.set_battery_pct(batt)
        canvas = np.full((260, 500, 3), 35, dtype=np.uint8) if cv2 is not None else None
        decision, hud_img = mod.step(
            dt=0.15,
            drone_xyz=xyz,
            capture_fn=lambda s=surf, z=xyz[2]: _synthetic_patch(s, z),
            imu_accel_norm=accel,
            render_frame_bgr=canvas,
        )
        print(f"=== {title} ===")
        print(mod.hud_summary(decision))
        print(f"  ACTION    : {decision.action.value} | RESCAN={decision.request_camera_rescan}\n")
        if hud_img is not None:
            last_frame = hud_img

    if cv2 is not None and last_frame is not None:
        cv2.imwrite("hud_preview.png", last_frame)
        print("Saved HUD preview to hud_preview.png")


if __name__ == "__main__":
    main()
