"""
Operator UI Display for Battery, Landing Prediction, and Return-to-Home (RTH).
Works with OpenCV (for video/live sim HUD) and pure text (for headless CLI logs).
"""
from __future__ import annotations

import numpy as np
from contracts import AlertLevel, TelemetryHUDData

try:
    import cv2
except ImportError:
    cv2 = None


def format_hud_text(hud: TelemetryHUDData) -> str:
    """Compact single-block terminal readout for headless runs."""
    land_str = (
        f"{hud.nearest_spot_dist_m:.1f}m | {hud.time_to_land_s:.1f}s | {hud.battery_needed_land_pct:.1f}% batt"
        if hud.time_to_land_s is not None and hud.battery_needed_land_pct is not None and hud.nearest_spot_dist_m is not None
        else "UNAVAILABLE (RECALCULATING)"
    )
    solid_tag = "SOLID" if hud.is_solid else "UNSAFE/POROUS"
    rth_tag = "OK" if hud.rth_possible else "CANNOT RTH"
    pickup_line = (
        f"\n  PICKUP    : PILOT PICKUP REQUIRED -> ({hud.pickup_target_xyz[0]:.1f}, {hud.pickup_target_xyz[1]:.1f}, {hud.pickup_target_xyz[2]:.1f}m)"
        if hud.pilot_pickup_required and hud.pickup_target_xyz is not None
        else ("\n  PICKUP    : PILOT PICKUP REQUIRED (searching safe spot)" if hud.pilot_pickup_required else "")
    )
    return (
        f"[BATT {hud.battery_pct:5.1f}% | {hud.remaining_flight_s:5.1f}s rem] "
        f"[SURF {hud.surface_type.value} ({solid_tag}) | {hud.stage.value}]\n"
        f"  LAND SPOT : {land_str}\n"
        f"  RTH HOME  : {hud.rth_dist_m:.1f}m | {hud.rth_time_s:.1f}s | "
        f"Need {hud.rth_battery_needed_pct:.1f}% (Margin {hud.rth_battery_margin_pct:+.1f}%) [{rth_tag}]\n"
        f"  ALERT     : {hud.alert_level.value} | {hud.status_message}{pickup_line}"
    )


def draw_hud_overlay(frame_bgr: np.ndarray, hud: TelemetryHUDData) -> np.ndarray:
    """Draws the RTH, Landing Time/Battery, and Surface Solidity HUD onto an OpenCV frame."""
    if cv2 is None:
        return frame_bgr

    out = frame_bgr.copy()
    _, w = out.shape[:2]
    panel_w, panel_h = min(460, w - 16), 178
    overlay = out.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.75, out, 0.25, 0, out)

    alert_colors = {
        AlertLevel.NOMINAL: (80, 220, 100),
        AlertLevel.LOW_BATTERY_WARN: (0, 210, 255),
        AlertLevel.PREDICTION_UNCERTAIN: (0, 165, 255),
        AlertLevel.RTH_ACTIVE: (255, 200, 60),
        AlertLevel.SAFE_LAND_DIVERT: (0, 140, 255),
        AlertLevel.CRITICAL_PERCH_SEARCH: (0, 80, 255),
        AlertLevel.TERMINAL_PERCH: (40, 40, 255),
    }
    accent = alert_colors.get(hud.alert_level, (220, 220, 220))
    cv2.rectangle(out, (8, 8), (8 + panel_w, 8 + panel_h), accent, 2)

    land_line = (
        f"LAND: {hud.nearest_spot_dist_m:.1f}m | {hud.time_to_land_s:.1f}s | Need {hud.battery_needed_land_pct:.1f}%"
        if hud.time_to_land_s is not None and hud.battery_needed_land_pct is not None and hud.nearest_spot_dist_m is not None
        else "LAND: UNPREDICTABLE - RESCANNING"
    )
    solid_str = "SOLID" if hud.is_solid else "NO-LAND/POROUS"
    rth_flag = "OK" if hud.rth_possible else "NO RTH - PICKUP"
    lines = [
        (f"BATT: {hud.battery_pct:5.1f}%  ({hud.remaining_flight_s:.1f}s left)  [{hud.alert_level.value}]", accent),
        (f"SURF: {hud.surface_type.value} ({solid_str}) | {hud.stage.value}", (235, 235, 235)),
        (land_line, (120, 240, 180) if hud.prediction_reliable else (0, 165, 255)),
        (f"RTH : {hud.rth_dist_m:.1f}m | {hud.rth_time_s:.1f}s | Need {hud.rth_battery_needed_pct:.1f}% [{rth_flag}]", (255, 220, 120) if hud.rth_possible else (40, 80, 255)),
        (f"RTH MARGIN: {hud.rth_battery_margin_pct:+.1f}%  {'[RESCAN]' if hud.rescan_triggered else ''}", (80, 220, 100) if hud.rth_battery_margin_pct > 2 else (40, 80, 255)),
        (hud.status_message[:62], (210, 210, 210)),
    ]

    y = 30
    for text, color in lines:
        cv2.putText(out, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA)
        y += 26
    return out
