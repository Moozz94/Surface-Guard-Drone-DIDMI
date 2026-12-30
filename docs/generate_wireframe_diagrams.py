"""
Generate 5 crisp 2D blueprint/wireframe engineering diagrams for DIDMI Surface Guard README.
Pure Pillow + NumPy (2x supersampled -> LANCZOS downsample for sharp anti-aliased strokes).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent / "images"
W, H = 2800, 1576  # 2x supersample -> saved at 1400 x 788

# Blueprint Wireframe Palette
BG = (10, 16, 28)
GRID_MINOR = (19, 30, 50)
GRID_MAJOR = (28, 46, 74)
PANEL = (14, 23, 40)
BORDER = (52, 92, 138)
CYAN = (66, 214, 255)
CYAN_DIM = (34, 112, 146)
GREEN = (74, 232, 148)
AMBER = (255, 198, 72)
RED = (255, 92, 108)
PURPLE = (180, 140, 255)
TEXT = (228, 238, 252)
MUTED = (142, 168, 200)


def _font(size: int, mono: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [r"C:\Windows\Fonts\consolab.ttf", r"C:\Windows\Fonts\consola.ttf", r"C:\Windows\Fonts\lucon.ttf"]
        if mono
        else [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    for c in candidates:
        p = Path(c)
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


F_TITLE = _font(48, mono=False)
F_SUB = _font(26, mono=True)
F_H = _font(28, mono=True)
F_B = _font(23, mono=True)
F_S = _font(19, mono=True)


def _canvas(title: str, subtitle: str, fig_tag: str) -> Tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    # Blueprint grid
    for x in range(0, W, 50):
        col = GRID_MAJOR if x % 200 == 0 else GRID_MINOR
        d.line([(x, 0), (x, H)], fill=col, width=2 if x % 200 == 0 else 1)
    for y in range(0, H, 50):
        col = GRID_MAJOR if y % 200 == 0 else GRID_MINOR
        d.line([(0, y), (W, y)], fill=col, width=2 if y % 200 == 0 else 1)

    # Outer engineering frame
    d.rectangle([36, 36, W - 36, H - 36], outline=BORDER, width=3)
    d.line([(36, 152), (W - 36, 152)], fill=BORDER, width=2)
    d.text((76, 54), title, fill=TEXT, font=F_TITLE)
    d.text((78, 112), subtitle, fill=CYAN, font=F_SUB)
    # Corner tag
    d.rectangle([W - 260, 56, W - 72, 126], outline=CYAN, width=2, fill=PANEL)
    d.text((W - 236, 76), fig_tag, fill=CYAN, font=F_H)
    return img, d


def _box(d: ImageDraw.ImageDraw, xy: Sequence[int], label: str = "", lines: Sequence[str] = (), outline=CYAN, fill=PANEL, width=3, title_color=None) -> None:
    x0, y0, x1, y1 = xy
    d.rectangle([x0, y0, x1, y1], fill=fill, outline=outline, width=width)
    # Wireframe corner ticks
    t = 14
    for cx, cy, sx, sy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        d.line([(cx, cy), (cx + sx * t, cy)], fill=outline, width=width + 2)
        d.line([(cx, cy), (cx, cy + sy * t)], fill=outline, width=width + 2)
    ty = y0 + 18
    if label:
        d.text((x0 + 22, ty), label, fill=title_color or outline, font=F_H)
        ty += 40
    for ln in lines:
        d.text((x0 + 22, ty), ln, fill=TEXT, font=F_B)
        ty += 30


def _dashed(d: ImageDraw.ImageDraw, p0, p1, fill=CYAN_DIM, width=3, dash=18, gap=12):
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    s = 0.0
    while s < dist:
        e = min(dist, s + dash)
        d.line([(x0 + ux * s, y0 + uy * s), (x0 + ux * e, y0 + uy * e)], fill=fill, width=width)
        s += dash + gap


def _arrow(d: ImageDraw.ImageDraw, p0, p1, fill=CYAN, width=4, head=18):
    d.line([p0, p1], fill=fill, width=width)
    ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    a1 = (p1[0] - head * math.cos(ang - 0.42), p1[1] - head * math.sin(ang - 0.42))
    a2 = (p1[0] - head * math.cos(ang + 0.42), p1[1] - head * math.sin(ang + 0.42))
    d.polygon([p1, a1, a2], fill=fill)


def _draw_drone_side(d: ImageDraw.ImageDraw, cx: int, cy: int, scale: float = 1.0, col=CYAN):
    s = scale
    # Main fuselage wireframe
    d.rectangle([cx - int(72 * s), cy - int(22 * s), cx + int(72 * s), cy + int(22 * s)], outline=col, width=4, fill=PANEL)
    # Arms + motors
    for sx in (-1, 1):
        ax = cx + int(sx * 165 * s)
        d.line([(cx + int(sx * 72 * s), cy), (ax, cy)], fill=col, width=5)
        d.rectangle([ax - int(18 * s), cy - int(26 * s), ax + int(18 * s), cy + int(10 * s)], outline=col, width=3, fill=PANEL)
        # Spinning rotor disc wireframe
        d.line([(ax - int(68 * s), cy - int(32 * s)), (ax + int(68 * s), cy - int(32 * s))], fill=AMBER, width=4)
        # Landing skids
        d.line([(cx + int(sx * 55 * s), cy + int(22 * s)), (cx + int(sx * 72 * s), cy + int(66 * s))], fill=col, width=4)
    d.line([(cx - int(96 * s), cy + int(66 * s)), (cx + int(96 * s), cy + int(66 * s))], fill=col, width=4)
    # Downward sensor pod
    d.rectangle([cx - int(28 * s), cy + int(22 * s), cx + int(28 * s), cy + int(48 * s)], outline=GREEN, width=3, fill=PANEL)


def _save(img: Image.Image, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    small = img.resize((W // 2, H // 2), Image.Resampling.LANCZOS)
    p = OUT_DIR / name
    small.save(p, optimize=True)
    print(f"Saved {p.name} ({p.stat().st_size:,} B, {small.size[0]}x{small.size[1]})")


# ---------------------------------------------------------------------------
# FIG 01 — 2D Side-Elevation & Top-Down Sensor Sensing Wireframe
# ---------------------------------------------------------------------------
def fig01_sensors():
    img, d = _canvas(
        "DIDMI SURFACE GUARD — 2D SENSOR SENSING WIREFRAME",
        "ENU / FLU Coordinate Frame  |  SI Internal Units (m, s, rad, rad/s)  |  Advisory Sensors Only",
        "FIG 01",
    )
    # Left panel: Side elevation
    _box(d, [72, 190, 1740, 1490], "SIDE ELEVATION — DOWNWARD SENSING CONES & PROPWASH", outline=BORDER, fill=(11, 19, 34), title_color=TEXT)
    cx, cy = 890, 445
    _draw_drone_side(d, cx, cy, scale=1.45, col=CYAN)

    ground_y = 1230
    # Ground wireframe line
    d.line([(120, ground_y), (1680, ground_y)], fill=GREEN, width=4)
    for hx in range(130, 1680, 42):
        d.line([(hx, ground_y), (hx - 20, ground_y + 28)], fill=(45, 130, 90), width=2)

    # RGB Frustum (wide cyan)
    d.polygon([(cx - 18, cy + 72), (cx + 18, cy + 72), (cx + 430, ground_y), (cx - 430, ground_y)], outline=CYAN, width=3)
    # Depth / Rangefinder cone (green dashed)
    _dashed(d, (cx, cy + 72), (cx - 260, ground_y), fill=GREEN, width=4)
    _dashed(d, (cx, cy + 72), (cx + 260, ground_y), fill=GREEN, width=4)
    # NIR narrow band (purple dashed)
    _dashed(d, (cx, cy + 72), (cx - 115, ground_y), fill=PURPLE, width=3, dash=10, gap=10)
    _dashed(d, (cx, cy + 72), (cx + 115, ground_y), fill=PURPLE, width=3, dash=10, gap=10)

    # Propwash downwash vectors
    for ox in (-240, -170, 170, 240):
        px = cx + ox
        for wy in range(cy + 30, ground_y - 60, 120):
            _arrow(d, (px, wy), (px + (8 if ox > 0 else -8), wy + 72), fill=AMBER, width=3, head=14)

    # Altitude dimension line
    dim_x = 240
    d.line([(dim_x, cy + 70), (dim_x, ground_y)], fill=TEXT, width=3)
    d.line([(dim_x - 18, cy + 70), (dim_x + 18, cy + 70)], fill=TEXT, width=3)
    d.line([(dim_x - 18, ground_y), (dim_x + 18, ground_y)], fill=TEXT, width=3)
    d.text((dim_x + 24, (cy + ground_y) // 2 - 20), "alt_agl_m", fill=AMBER, font=F_H)
    d.text((dim_x + 24, (cy + ground_y) // 2 + 18), "S1 > S2 > S3", fill=MUTED, font=F_S)

    # Footprint patch markers on ground
    d.rectangle([cx - 430, ground_y - 10, cx + 430, ground_y + 10], outline=CYAN, width=3)
    d.text((cx - 420, ground_y + 42), "RGB NADIR PATCH  [224x224 uint8 -> EffNet-B0 FP32]", fill=CYAN, font=F_S)
    d.text((cx - 255, ground_y + 78), "DEPTH GRID  [dropout | porosity | std_m | slope_deg]", fill=GREEN, font=F_S)
    d.text((cx - 195, ground_y + 114), "NIR / NDWI_lite  [water spectral veto]", fill=PURPLE, font=F_S)

    # FLU axis inset (top-right inside side view)
    ax0, ay0 = 1480, 390
    _arrow(d, (ax0, ay0), (ax0 + 130, ay0), fill=RED, width=4)
    _arrow(d, (ax0, ay0), (ax0, ay0 - 130), fill=GREEN, width=4)
    d.text((ax0 + 140, ay0 - 16), "+X (Fwd/E)", fill=RED, font=F_S)
    d.text((ax0 - 20, ay0 - 166), "+Z (Up, vz>0 climb)", fill=GREEN, font=F_S)
    d.ellipse([ax0 - 14, ay0 - 14, ax0 + 14, ay0 + 14], outline=CYAN, width=3)
    d.text((ax0 - 65, ay0 + 24), "+Y Left/North", fill=CYAN, font=F_S)

    # Callout labels in side panel
    d.text((120, 260), "ROTOR PROPWASH DOWNWASH", fill=AMBER, font=F_B)
    d.text((120, 294), "Induces capillary ripples on", fill=MUTED, font=F_S)
    d.text((120, 322), "still water during Stage 3", fill=MUTED, font=F_S)

    d.text((1250, 960), "IMU CONTACT AXIS", fill=AMBER, font=F_B)
    d.text((1250, 994), "||accel|| spike verifies", fill=MUTED, font=F_S)
    d.text((1250, 1022), "touchdown -> CUT_MOTORS", fill=MUTED, font=F_S)

    # Right panel: Top-down + live telemetry packet
    _box(d, [1780, 190, 2728, 760], "TOP-DOWN SCAN FOOTPRINT (2D)", outline=BORDER, fill=PANEL, title_color=TEXT)
    tx, ty = 2254, 495
    d.ellipse([tx - 210, ty - 210, tx + 210, ty + 210], outline=CYAN_DIM, width=2)
    d.rectangle([tx - 150, ty - 150, tx + 150, ty + 150], outline=CYAN, width=3)
    for g in range(-150, 151, 50):
        d.line([(tx + g, ty - 150), (tx + g, ty + 150)], fill=(25, 65, 95), width=1)
        d.line([(tx - 150, ty + g), (tx + 150, ty + g)], fill=(25, 65, 95), width=1)
    # 4 quad rotors top-down
    for rx, ry in ((-88, -88), (88, -88), (-88, 88), (88, 88)):
        d.line([(tx, ty), (tx + rx, ty + ry)], fill=CYAN, width=4)
        d.ellipse([tx + rx - 38, ty + ry - 38, tx + rx + 38, ty + ry + 38], outline=AMBER, width=3)
    d.ellipse([tx - 16, ty - 16, tx + 16, ty + 16], outline=GREEN, width=3, fill=PANEL)
    d.text((1820, 710), "target_offset_xy in [-1, 1]  |  NFZ/NLZ radius check", fill=MUTED, font=F_S)

    # Live feature packet readout
    _box(
        d,
        [1780, 795, 2728, 1490],
        "22-DIM SMART FEATURE VECTOR (float32 [0..1])",
        [
            "[00..06] RGB 7-class probs (T=0.95):",
            "         GLASS | CANOPY | MUD | SAFE",
            "         SINKHOLE | BRANCH | WATER",
            "[07]     depth_dropout_ratio",
            "[08]     depth_porosity_ratio",
            "[09]     depth_std_m / 0.50",
            "[10]     slope_deg / 45.0",
            "[11]     sharpness_var / 200.0",
            "[12]     ripple_flag  (4-frame FFT)",
            "[13]     nir_mean  (NDWI_lite)",
            "[14..15] battery_pct, rth_margin_pct",
            "[16..17] rth_possible, critical<=3%",
            "[18..19] rgb_top_conf, rgb_entropy",
            "[20..21] in_no_land_zone, in_no_fly",
            "",
            "WorldState gate: ~300 B / 68% drop",
        ],
        outline=CYAN,
    )
    _save(img, "01_drone_sensor_wireframe.png")


# ---------------------------------------------------------------------------
# FIG 02 — 3-Stage Progressive Surface Verification Wireframe
# ---------------------------------------------------------------------------
def fig02_stages():
    img, d = _canvas(
        "3-STAGE PROGRESSIVE VERIFICATION & PROPWASH TEST",
        "Continuous Hazard Rejection  |  4-Frame Ripple FFT  |  Automatic Wave-Off & Blacklist",
        "FIG 02",
    )
    stages = [
        (
            [76, 200, 700, 980],
            CYAN,
            "STAGE 1: MACRO SCREEN",
            [
                "High-altitude fast pass",
                "",
                "• RGB 7-class screen",
                "• NIR / NDWI_lite wet",
                "• Depth dropout ratio",
                "• Macro flatness check",
                "",
                "Rejects obvious:",
                "  WATER, large glare,",
                "  steep rough slopes",
            ],
            "ALT: HIGH -> MID",
        ),
        (
            [740, 200, 1364, 980],
            AMBER,
            "STAGE 2: HOVER CHECK",
            [
                "Intensive stabilized scan",
                "",
                "• Sinkhole concavity",
                "• Specular glass glare",
                "• Dark wet mud/swamp",
                "• Leaf canopy porosity",
                "• Rigid wood ridge test",
                "",
                "Keeps brown dirt slope",
                "as UNSAFE_ROUGH",
            ],
            "ALT: MID -> LOW",
        ),
        (
            [1404, 200, 2028, 980],
            PURPLE,
            "STAGE 3: PROPWASH TEST",
            [
                "Pre-touchdown solidity",
                "",
                "• 4-frame burst capture",
                "• Raw flicker/jitter",
                "• Gravity-capillary FFT",
                "  dispersion ripple test",
                "• Branch rigidity check",
                "",
                "Catches still mirror",
                "water BEFORE contact!",
            ],
            "ALT: LOW (IGE)",
        ),
        (
            [2068, 200, 2724, 980],
            GREEN,
            "OUTCOME / FAIL-SAFE",
            [
                "Deterministic priority:",
                "",
                "1. SAFE_LAND -> LAND_OK",
                "2. <=3% batt + rigid",
                "   SOLID_BRANCH -> PERCH",
                "3. Hazard / ripple ->",
                "   WAVE_OFF_CLIMB +",
                "   blacklist zone JSONL",
                "4. IMU contact spike ->",
                "   CUT_MOTORS_DISARM",
            ],
            "LOCKED SAFETY GATE",
        ),
    ]
    for box, col, title, lines, badge in stages:
        _box(d, box, title, lines, outline=col)
        d.rectangle([box[0] + 22, box[3] - 78, box[2] - 22, box[3] - 22], outline=col, width=2, fill=BG)
        d.text((box[0] + 40, box[3] - 64), badge, fill=col, font=F_B)
    for x in (700, 1364, 2028):
        _arrow(d, (x + 2, 590), (x + 38, 590), fill=TEXT, width=5)

    # Bottom strip: 4-frame FFT waveform wireframe + RTH backtracking diagram
    _box(d, [76, 1030, 1380, 1488], "STAGE 3 — 4-FRAME PROPWASH RIPPLE FFT (CONCEPTUAL)", outline=PURPLE)
    bx, by, bw, bh = 120, 1130, 1200, 260
    d.rectangle([bx, by, bx + bw, by + bh], outline=GRID_MAJOR, width=2, fill=BG)
    d.line([(bx, by + bh // 2), (bx + bw, by + bh // 2)], fill=GRID_MAJOR, width=2)
    pts_calm = []
    pts_rip = []
    for i in range(0, bw, 6):
        t = i / bw
        pts_calm.append((bx + i, by + bh // 2 + int(6 * math.sin(t * 14))))
        pts_rip.append((bx + i, by + bh // 2 - int(72 * math.sin(t * 46) * (0.45 + 0.55 * math.sin(t * math.pi)))))
    d.line(pts_calm, fill=CYAN_DIM, width=3)
    d.line(pts_rip, fill=RED, width=4)
    d.text((bx + 20, by + 18), "SOLID GROUND: flat spectrum (no dispersion peak)", fill=CYAN, font=F_S)
    d.text((bx + 20, by + bh - 40), "STILL WATER + PROPWASH: coherent ripple peak -> ABORT_WATER", fill=RED, font=F_S)
    d.text((120, 1420), "Note: water check executes BEFORE sharpness gate (mirror water has sharp ~ 0).", fill=AMBER, font=F_S)

    _box(d, [1420, 1030, 2724, 1488], "BATTERY PER-1% RECALC & RTH BREADCRUMB BACKTRACKING", outline=AMBER)
    # Path breadcrumbs
    pts = [(1510, 1360), (1710, 1290), (1950, 1210), (2210, 1265), (2490, 1190)]
    for i in range(len(pts) - 1):
        _dashed(d, pts[i], pts[i + 1], fill=CYAN, width=4)
    for i, (px, py) in enumerate(pts):
        col = GREEN if i == 0 else (RED if i == len(pts) - 1 else CYAN)
        d.ellipse([px - 16, py - 16, px + 16, py + 16], outline=col, width=4, fill=PANEL)
    d.text((1462, 1390), "HOME (pinned)", fill=GREEN, font=F_S)
    d.text((2380, 1135), "WAVE_OFF / DIVERT", fill=RED, font=F_S)
    # Blacklisted hazard circle
    d.ellipse([2410, 1245, 2570, 1405], outline=RED, width=3)
    d.line([(2435, 1270), (2545, 1380)], fill=RED, width=3)
    d.line([(2545, 1270), (2435, 1380)], fill=RED, width=3)
    d.text((1465, 1110), "Every -1% batt -> multi-frame rescan + HUD update", fill=TEXT, font=F_S)
    d.text((1465, 1144), "If rth_margin <= 0% -> DIVERT_PICKUP + warn pilot", fill=AMBER, font=F_S)
    d.text((1465, 1428), "Exported hazard zones -> mission_hazards_overlay.jsonl", fill=MUTED, font=F_S)
    _save(img, "02_3stage_descent_verification.png")


# ---------------------------------------------------------------------------
# FIG 03 — Training Data & License-Clean Split Wireframe
# ---------------------------------------------------------------------------
def fig03_data_pipeline():
    img, d = _canvas(
        "TRAINING DATA PIPELINE & LICENSE-CLEAN SPLIT STRATEGY",
        "Strict Image-ID / Trajectory Splits (Zero Frame Leakage)  |  Commercial-Clean Sources Only",
        "FIG 03",
    )
    # Column 1: Raw sources
    _box(
        d, [72, 200, 900, 460],
        "1. STARTER_206 (CURATED)",
        [
            "206 Wikimedia imgs (7 classes)",
            "74 permissive + 142 CC BY-SA",
            "Split: manifest.csv (161 / 45)",
            "Covers rare GLARE/SINKHOLE/BRANCH",
        ],
        outline=CYAN,
    )
    _box(
        d, [72, 490, 900, 770],
        "2. FLOODNET v1.0 (CDLA-Perm-1.0)",
        [
            "398 real UAV mask/image pairs",
            "Purity >= 88% | <= 4 crops/img",
            "IDs: 3/5/8->WATER, 4/9->SAFE,",
            "     6->LOOSE_CANOPY",
            "Split: md5(img_id)[0] % 5 == 0",
        ],
        outline=GREEN,
    )
    _box(
        d, [72, 800, 900, 1070],
        "3. TARTANAIR V2 (CC BY 4.0)",
        [
            "7,234 nadir RGB + float32 Depth",
            "Paired safely by (traj, stem)",
            "Train: P000, P001, P003",
            "Val  : P004 (held-out, n=384)",
        ],
        outline=AMBER,
    )
    _box(
        d, [72, 1100, 900, 1295],
        "4. TRAPS + PHYSICS PROFILES",
        [
            "Deceptive RGB-vs-Depth, mirror",
            "water, NFZ/NLZ, <=3% batt perch",
            "Hook: --real-pairs-npz ready",
        ],
        outline=PURPLE,
    )
    _box(
        d, [72, 1325, 900, 1490],
        "EXCLUDED: UAVid-2020",
        [
            "CC BY-NC-SA 4.0 (NON-COMMERCIAL)",
            "NEVER mixed into training runs!",
        ],
        outline=RED, fill=(32, 12, 18),
    )

    # Arrows to Stage 1 & Stage 2
    _arrow(d, (900, 330), (1055, 420), fill=CYAN, width=4)
    _arrow(d, (900, 620), (1055, 490), fill=GREEN, width=4)
    _arrow(d, (900, 935), (1055, 960), fill=AMBER, width=4)
    _arrow(d, (900, 1195), (1055, 1090), fill=PURPLE, width=4)

    # Column 2: Stage 1 + Stage 2 training
    _box(
        d, [1060, 250, 1920, 740],
        "STAGE 1: VISION TRAINING (T4)",
        [
            "Arch  : efficientnet_b0 (locked)",
            "Input : 224x224 RGB (AMP FP16)",
            "Loss  : CE + 0.05 label smooth",
            "Sample: 1 / sqrt(class_count)",
            "Select: 0.5*F1 + 0.5*wk - 2*FS",
            "Calib : temp scaling (T = 0.95)",
            "",
            "Export: FP32 ONNX (16.04 MB)",
            "  val_acc=0.8828 | F1=0.8070",
            "  Static INT8 rejected (0.5481)",
        ],
        outline=CYAN,
    )
    _arrow(d, (1490, 740), (1490, 845), fill=CYAN, width=5)
    d.text((1512, 772), "7-class probs (jittered on train)", fill=CYAN, font=F_S)

    _box(
        d, [1060, 850, 1920, 1380],
        "STAGE 2: SMART DECISION MLP",
        [
            "Model : 22 -> 64 -> 32 -> 7 ReLU",
            "Split : Fit + 15% Cal + Untouched",
            "        Val (2,480 total samples)",
            "        P004=384 | wiki=696",
            "        traps_val=1,400",
            "Weight: 1.35x ESCALATE boost",
            "Calib : T = 1.15 | floor = 0.78",
            "",
            "Export: smart_mlp_final_int8.npz",
            "  6.1 KB | 59.7 us | 0 haz FS",
        ],
        outline=GREEN,
    )

    # Column 3: Packaging & distribution
    _arrow(d, (1920, 495), (2065, 560), fill=CYAN, width=4)
    _arrow(d, (1920, 1115), (2065, 960), fill=GREEN, width=4)
    _box(
        d, [2070, 340, 2728, 1210],
        "HOSTING & PACKAGING",
        [
            "GITHUB (Code & Docs Only)",
            "Moozz94/Surface-Guard-",
            "Drone-DIDMI (NO weights/data)",
            "",
            "HUGGING FACE (Weights/Data)",
            "SamuelMoozz/didmi-surface-",
            "guard-models:",
            "  v2-final-vision/",
            "  v2-final-decision/",
            "  README.md (Model Card)",
            "  hf_quickstart.py",
            "  release_manifest.json",
            "",
            "LOCAL RELEASE ZIP (dist/)",
            "didmi-surface-guard-v2-",
            "bundle.zip (gitignored)",
            "",
            "NOTE: Flip HF repo Public",
            "only after license review!",
        ],
        outline=AMBER,
    )
    _box(
        d, [1060, 1410, 2728, 1490],
        "",
        ["DATA HONESTY: starter_206 depth/NIR/ripple pairings & traps are ASSUMED/SYNTHETIC — swap via --real-pairs-npz before flight."],
        outline=AMBER, fill=(28, 22, 12), width=2,
    )
    _save(img, "03_training_data_pipeline.png")


# ---------------------------------------------------------------------------
# FIG 04 — Locked 2-Stage Zero-LLM Architecture & Outer Safety Gates
# ---------------------------------------------------------------------------
def fig04_architecture():
    img, d = _canvas(
        "LOCKED 2-STAGE ZERO-LLM ARCHITECTURE & SAFETY GATES",
        "Fast Deterministic Hot Path (19.7 ms + 60 us)  |  Hard Outer Gates Always Win Over ML",
        "FIG 04",
    )
    # Row 1: Inputs
    _box(d, [76, 220, 560, 460], "RGB CAMERA", ["Nadir patch", "224x224 uint8", "ImageNet norm"], outline=CYAN)
    _box(d, [76, 510, 560, 810], "DEPTH / PHYSICS", ["dropout, porosity", "depth_std, slope", "sharpness_var", "4-frame ripple FFT", "nir_mean (NDWI)"], outline=GREEN)
    _box(d, [76, 860, 560, 1140], "FLIGHT & ZONES", ["battery_pct", "rth_margin_pct", "rth_possible", "critical <= 3%", "manual NLZ / NFZ"], outline=AMBER)

    # Row 2: Stage 1 Vision
    _arrow(d, (560, 340), (650, 340), fill=CYAN, width=5)
    _box(
        d, [656, 210, 1240, 470],
        "STAGE 1: VISION ONNX",
        [
            "efficientnet_b0 FP32",
            "16.04 MB | T = 0.95",
            "Colab CPU: 19.71 ms",
            "7 probs + conf + ent",
        ],
        outline=CYAN,
    )

    # Merge into 22-dim feature vector
    _arrow(d, (948, 470), (948, 565), fill=CYAN, width=5)
    _arrow(d, (560, 660), (650, 660), fill=GREEN, width=5)
    _arrow(d, (560, 990), (740, 990), fill=AMBER, width=4)
    d.line([(740, 990), (740, 790)], fill=AMBER, width=4)
    _arrow(d, (740, 790), (740, 760), fill=AMBER, width=4)

    _box(
        d, [656, 570, 1240, 754],
        "FEATURE PACKER",
        [
            "extract_smart_features()",
            "22 float32 in [0, 1]",
            "NaN/Inf -> safe guard",
        ],
        outline=PURPLE,
    )

    # Stage 2 SmartDecisionMLP
    _arrow(d, (1240, 662), (1325, 662), fill=PURPLE, width=5)
    _box(
        d, [1330, 505, 1930, 825],
        "STAGE 2: SMART MLP INT8",
        [
            "22 -> 64 -> 32 -> 7 ReLU",
            "6.1 KB pure-NumPy NPZ",
            "59.7 us | zero ML deps",
            "T = 1.15 | floor = 0.78",
            "Output: 7-action probs",
        ],
        outline=GREEN,
    )

    # Outer safety gates (authoritative!)
    _box(
        d, [1330, 210, 2005, 455],
        "HARD OUTER SAFETY GATES",
        [
            "1. Manual NFZ / NLZ keep-out",
            "2. apply_safety_veto(): WATER,",
            "   RIPPLE, DROPOUT, SINKHOLE",
            "3. Solid-branch ridge check",
        ],
        outline=RED, fill=(32, 12, 18), width=4,
    )
    _arrow(d, (1630, 455), (1630, 502), fill=RED, width=4)
    _arrow(d, (1930, 662), (2060, 662), fill=GREEN, width=5)
    d.line([(2005, 332), (2360, 332)], fill=RED, width=4)
    _arrow(d, (2360, 332), (2360, 540), fill=RED, width=4)

    # LandingHead -> SafetyArbiter -> Motors
    _box(
        d, [2065, 545, 2724, 800],
        "LANDING HEAD + ARBITER",
        [
            "ML may VETO / DOWNGRADE",
            "never upgrades unsafe patch",
            "Priority: NFZ > Guard >",
            "  TTC Avoid > Direction",
            "Clamped by MovabilityEnv",
        ],
        outline=AMBER,
    )
    _arrow(d, (2394, 800), (2394, 920), fill=AMBER, width=5)
    _box(
        d, [2065, 925, 2724, 1140],
        "BOUNDED VELOCITY CMD",
        [
            "VelocityCmd (ENU / FLU, SI)",
            "vx, vy, vz, yaw_rate",
            "Pilot override & watchdog",
            "always active!",
        ],
        outline=GREEN,
    )

    # Deferred Stage 3 async LLM
    _dashed(d, (1630, 825), (1630, 1190), fill=PURPLE, width=4)
    _arrow(d, (1630, 1150), (1630, 1205), fill=PURPLE, width=4)
    _box(
        d, [656, 1210, 2000, 1465],
        "STAGE 3 (DEFERRED): ASYNC LLM ESCALATION",
        [
            "Wakes ONLY on ESCALATE_UNCERTAIN / novel WorldState JSON (0.2-2 Hz)",
            "Candidate: Apache 2.0 Qwen3-0.6B / Qwen3-1.7B (Q4_K_M / NanoQuant)",
            "LittleBit 1-bit QAT kept strictly for R&D (CC BY-NC 4.0).",
        ],
        outline=PURPLE, fill=(18, 16, 32),
    )

    # 7-Action legend box
    _box(
        d, [76, 1210, 560, 1465],
        "7-ACTION SPACE",
        [
            "0 LAND_OK   4 HOLD",
            "1 PERCH     5 REJECT",
            "2 DIVERT    6 ESCALATE",
            "3 ABORT_WATER",
        ],
        outline=CYAN,
    )
    _save(img, "04_model_and_safety_architecture.png")


# ---------------------------------------------------------------------------
# FIG 05 — v1 -> v2 T4 Training & Safety Benchmark Wireframe Dashboard
# ---------------------------------------------------------------------------
def fig05_benchmark():
    img, d = _canvas(
        "V1 -> V2 TESLA T4 BENCHMARK & SAFETY VERIFICATION",
        "Real Numbers from models/final-v2/v2-final-decision/benchmark_report.json  |  29/29 Pytest Pass",
        "FIG 05",
    )

    def bar_chart(box, title, groups, max_val=1.0, fmt="{:.1%}"):
        _box(d, box, title, outline=BORDER, fill=PANEL, title_color=TEXT)
        x0, y0, x1, y1 = box[0] + 70, box[1] + 95, box[2] - 50, box[3] - 95
        d.line([(x0, y1), (x1, y1)], fill=MUTED, width=3)
        for frac in (0.25, 0.5, 0.75, 1.0):
            yy = int(y1 - frac * (y1 - y0))
            d.line([(x0, yy), (x1, yy)], fill=GRID_MAJOR, width=1)
        ng = len(groups)
        gw = (x1 - x0) / max(1, ng)
        for gi, (gname, bars) in enumerate(groups):
            gx = x0 + gi * gw
            nb = len(bars)
            bw = int((gw * 0.68) / nb)
            start = gx + (gw - nb * bw) / 2
            for bi, (lbl, val, col) in enumerate(bars):
                bx0 = int(start + bi * bw + 4)
                bx1 = int(start + (bi + 1) * bw - 4)
                bh = int((min(val, max_val) / max_val) * (y1 - y0))
                by0 = y1 - bh
                d.rectangle([bx0, by0, bx1, y1], fill=(col[0] // 4, col[1] // 4, col[2] // 4), outline=col, width=3)
                d.text((bx0 + 2, by0 - 30), fmt.format(val), fill=col, font=F_S)
            d.text((int(gx + gw * 0.14), y1 + 14), gname, fill=TEXT, font=F_S)

    # Top-left: Vision v1 vs v2
    bar_chart(
        [72, 200, 1365, 810],
        "STAGE 1 VISION — efficientnet_b0 FP32 ONNX",
        [
            ("val_acc", [("v1", 0.7111, AMBER), ("v2", 0.8828, CYAN)]),
            ("macro_f1", [("v1", 0.7392, AMBER), ("v2", 0.8070, CYAN)]),
            ("INT8 acc", [("v1", 0.4222, RED), ("v2", 0.5481, RED)]),
        ],
    )
    d.text((100, 765), "Legend:  AMBER=v1 (starter val)   CYAN=v2 (MD5 FloodNet+starter)   RED=INT8 (rejected)", fill=MUTED, font=F_S)

    # Top-right: Decision MLP v1 vs v2
    bar_chart(
        [1415, 200, 2728, 810],
        "STAGE 2 DECISION — SmartDecisionMLP INT8 (6.1 KB)",
        [
            ("Comb Acc", [("v1", 0.9681, AMBER), ("v2", 0.9746, GREEN)]),
            ("Macro F1", [("v1", 0.9646, AMBER), ("v2", 0.9695, GREEN)]),
            ("P004", [("v1", 0.9453, AMBER), ("v2", 0.9427, GREEN)]),
            ("wiki_val", [("v1", 0.9167, AMBER), ("v2", 0.9411, GREEN)]),
            ("traps", [("v1", 1.0, AMBER), ("v2", 1.0, GREEN)]),
        ],
    )
    d.text((1445, 765), "Legend:  AMBER=v1 (T=1.05, floor=0.65)   GREEN=v2 (T=1.15, floor=0.78, 1.35x ESCALATE)", fill=MUTED, font=F_S)

    # Bottom-left: Safety false-safe reduction
    _box(d, [72, 855, 1365, 1485], "SAFETY METRICS — FALSE LAND_OK REDUCTION", outline=GREEN)
    rows = [
        ("Vision false_safe rate", "8.1% (3/37)", "5.3% (8/151)", GREEN),
        ("MLP hard-hazard FS", "0 / 2480", "0 / 2480", GREEN),
        ("MLP ESCALATE -> LAND_OK", "20 leaks", "7 leaks (-65%)", GREEN),
        ("MLP INT8 drop vs FP32", "0.0000", "0.0000", CYAN),
        ("MLP ECE (calibrated)", "0.0137", "0.0128", CYAN),
        ("P004 / traps FS", "0 / 0", "0 / 0", GREEN),
    ]
    ry = 945
    d.text((106, ry - 32), f"{'METRIC':<29s} {'V1':<15s} V2", fill=AMBER, font=F_B)
    d.line([(100, ry), (1330, ry)], fill=BORDER, width=2)
    ry += 22
    for m, v1, v2, col in rows:
        d.text((106, ry), f"{m:<29s} {v1:<15s} {v2}", fill=col, font=F_B)
        d.line([(100, ry + 48), (1330, ry + 48)], fill=GRID_MAJOR, width=1)
        ry += 68
    d.text((106, 1418), "Outer NFZ/NLZ + apply_safety_veto() always override ML outputs.", fill=AMBER, font=F_S)

    # Bottom-right: Deployment footprint & latency
    _box(d, [1415, 855, 2728, 1485], "FOOTPRINT, LATENCY & RUNTIME STATUS", outline=CYAN)
    cards = [
        ([1455, 935, 2050, 1135], CYAN, "STAGE 1 VISION ONNX", ["16.04 MB FP32", "19.71 ms (Colab CPU)", "max_diff = 0.00000"]),
        ([2090, 935, 2688, 1135], GREEN, "STAGE 2 SMART MLP INT8", ["6.1 KB pure-NumPy NPZ", "59.7 us (Colab CPU)", "0 ML library deps"]),
        ([1455, 1170, 2050, 1370], AMBER, "LOCAL VERIFICATION", ["29 / 29 pytest PASSED", "3 / 3 closed-loop sim", "7 / 7 safety scenarios"]),
        ([2090, 1170, 2688, 1370], PURPLE, "STAGE 3 (DEFERRED)", ["Qwen3-0.6B / 1.7B", "Async on ESCALATE", "Full DIDMI phase"]),
    ]
    for cbox, ccol, ctitle, clines in cards:
        _box(d, cbox, ctitle, clines, outline=ccol, width=2)
    d.text((1455, 1418), "HF Repo: SamuelMoozz/didmi-surface-guard-models  (v2-final-vision / v2-final-decision)", fill=CYAN, font=F_S)
    _save(img, "05_v2_benchmark_wireframe.png")


def main() -> None:
    fig01_sensors()
    fig02_stages()
    fig03_data_pipeline()
    fig04_architecture()
    fig05_benchmark()


if __name__ == "__main__":
    main()
