"""
Water-Ripple Depth Estimation, Near-Water Ground-Effect (IGE) Advisory,
Image Sharpness Check, and Non-Negotiable Advisory/Veto Safety Gate.

Pure NumPy + stdlib. All internal units are SI (m, s, kg, rad, Hz, N/m).
Physics note:
  - Gravity-capillary dispersion relation:
        omega^2 = (g * k + (sigma / rho) * k^3) * tanh(k * h)
    Invertible for shallow water (tanh(k * h) < max_tanh_ratio). Beyond that
    threshold the wave is in the deep-water limit and depth is reported as None
    ("DEEP_OR_SATURATED") — never fabricated.
  - ANY detected water ripple still triggers an IMMEDIATE landing veto for
    non-amphibious airframes, even when shallow depth is resolved.
  - Near-water ground effect (Cheeseman-Bennett) reduces hover power slightly;
    it is strictly advisory and NEVER auto-increases speed over water.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import math
import numpy as np

from contracts import SurfaceReport, SurfaceType

_HAZARD_CLASSES = frozenset(
    {
        SurfaceType.WATER,
        SurfaceType.GLASS_GLARE,
        SurfaceType.MUD_SWAMP,
        SurfaceType.SINKHOLE,
        SurfaceType.LOOSE_CANOPY,
    }
)


@dataclass
class WaterPhysicsConfig:
    """Calibration knobs for real hardware / fluids (defaults marked TODO(measure))."""

    gravity_mps2: float = 9.80665
    water_density_kg_m3: float = 998.0       # TODO(measure): ~1025.0 for seawater
    surface_tension_n_m: float = 0.0728      # TODO(measure): varies with temp/surfactants
    max_tanh_ratio: float = 0.95             # Cutoff before atanh() blows up (deep-water limit)
    ripple_energy_thresh: float = 0.012      # TODO(measure): calibrate on real propwash frames

    # Ground-effect / spray safety knobs (SI)
    rotor_radius_m: float = 0.12             # ASSUMED / TODO(measure): actual prop radius
    min_water_clearance_m: float = 1.0       # TODO(measure): keep motors/ESC dry from spray
    water_compliance_factor: float = 0.70    # ASSUMED / TODO(measure): water yields under downwash
    max_advisory_speed_mps: float = 3.0      # ASSUMED / TODO(measure): safe cap near water

    # Camera sharpness & veto thresholds
    sharpness_min_var: float = 25.0          # TODO(measure): Laplacian var on flight camera
    hazard_veto_conf: float = 0.35           # Low threshold -> veto early on possible hazards
    safe_approve_conf: float = 0.90          # High threshold -> strict SAFE_LAND approval
    max_land_dropout: float = 0.12
    max_land_porosity: float = 0.12


@dataclass(frozen=True)
class RippleReport:
    ripple_detected: bool
    freq_hz: float
    wavelength_m: float
    depth_m: Optional[float]                 # None when no ripple, invalid, or deep/saturated
    depth_regime: str                        # "NONE" | "SHALLOW_RESOLVED" | "DEEP_OR_SATURATED" | "INVALID"
    ac_rms: float
    reason: str


@dataclass(frozen=True)
class IGEAdvisory:
    """Strictly advisory ground-effect & spray-risk calculation near water."""

    alt_agl_m: float
    thrust_ratio_ige: float                  # Effective T_IGE / T_OGE (>= 1.0)
    hover_power_factor: float                # Relative induced hover power (0.55..1.0)
    spray_risk: bool
    recommended_max_speed_mps: float         # 0.0 when spray_risk -> climb clear first
    advisory_only: bool
    reason: str


@dataclass(frozen=True)
class VetoDecision:
    """Output of the non-negotiable advisory & veto gate."""

    verdict: str                             # "ALLOW_LAND" | "ALLOW_PERCH_ONLY" | "VETO_REJECT"
    final_surface: SurfaceType
    vetoed: bool
    veto_source: str                         # "NONE" | "SHARPNESS" | "RIPPLE" | "DEPTH" | "ML_HAZARD" | "LOW_CONF" | "DISAGREE"
    sharpness_var: float
    water_depth_est_m: Optional[float]
    water_depth_regime: str
    reason: str


def solve_water_depth_m(
    freq_hz: float,
    wavelength_m: float,
    cfg: Optional[WaterPhysicsConfig] = None,
) -> Tuple[Optional[float], str]:
    """Invert gravity-capillary dispersion relation for water depth h (meters)."""
    c = cfg or WaterPhysicsConfig()
    if (
        not math.isfinite(freq_hz)
        or not math.isfinite(wavelength_m)
        or freq_hz <= 0.0
        or wavelength_m <= 0.0
    ):
        return None, "INVALID"

    omega = 2.0 * math.pi * freq_hz
    k = 2.0 * math.pi / wavelength_m
    denom = c.gravity_mps2 * k + (c.surface_tension_n_m / max(c.water_density_kg_m3, 1.0)) * (k ** 3)
    if denom <= 0.0 or not math.isfinite(denom):
        return None, "INVALID"

    ratio = (omega * omega) / denom
    if not math.isfinite(ratio) or ratio <= 0.0:
        return None, "INVALID"
    if ratio >= c.max_tanh_ratio:
        return None, "DEEP_OR_SATURATED"

    depth_m = math.atanh(ratio) / k
    if not math.isfinite(depth_m) or depth_m < 0.0:
        return None, "INVALID"
    return float(depth_m), "SHALLOW_RESOLVED"


def analyze_ripple_frames(
    gray_frames: List[np.ndarray],
    dt_s: float,
    meters_per_px: float,
    cfg: Optional[WaterPhysicsConfig] = None,
) -> RippleReport:
    """
    Pure-NumPy FFT ripple analyzer for a short temporal sequence of grayscale frames
    normalized to [0, 1] (or uint8 [0, 255]).

    Note: propwash airflow Doppler-shifts observed wave frequency; treat resolved
    depth as an uncompensated estimate until calibrated against known tank depths.
    """
    c = cfg or WaterPhysicsConfig()
    if len(gray_frames) < 4 or not math.isfinite(dt_s) or dt_s <= 0.0 or not math.isfinite(meters_per_px) or meters_per_px <= 0.0:
        return RippleReport(False, 0.0, 0.0, None, "INVALID", 0.0, "Need >=4 frames, valid dt_s & meters_per_px")

    shapes = {f.shape for f in gray_frames}
    if len(shapes) != 1 or gray_frames[0].ndim != 2:
        return RippleReport(False, 0.0, 0.0, None, "INVALID", 0.0, "Frames must share 2D shape")

    stack = np.stack([f.astype(np.float32) for f in gray_frames], axis=0)
    if not np.all(np.isfinite(stack)):
        return RippleReport(False, 0.0, 0.0, None, "INVALID", 0.0, "Non-finite pixel values in ripple window")
    if float(np.max(stack)) > 1.5:
        stack = stack / 255.0

    # Strip static scene (temporal mean) to isolate moving wave oscillations
    ac = stack - np.mean(stack, axis=0, keepdims=True)
    ac_rms = float(np.sqrt(np.mean(ac * ac)))
    if ac_rms < c.ripple_energy_thresh:
        return RippleReport(False, 0.0, 0.0, None, "NONE", ac_rms, f"No significant ripple (ac_rms={ac_rms:.4f})")

    n_t, h, w = ac.shape
    # 1. Dominant temporal frequency (Hz) averaged over pixel spectra (exclude DC)
    t_fft = np.abs(np.fft.rfft(ac, axis=0))
    t_power = np.mean(t_fft ** 2, axis=(1, 2))
    freqs = np.fft.rfftfreq(n_t, d=dt_s)
    if t_power.size <= 1:
        return RippleReport(True, 0.0, 0.0, None, "INVALID", ac_rms, "Insufficient temporal resolution")
    peak_t_idx = int(np.argmax(t_power[1:])) + 1
    freq_hz = float(freqs[peak_t_idx])

    # 2. Dominant spatial wavenumber (1/m) across AC frames (exclude DC)
    s_power = np.mean(np.abs(np.fft.fft2(ac, axes=(-2, -1))) ** 2, axis=0)
    fy = np.fft.fftfreq(h, d=meters_per_px)
    fx = np.fft.fftfreq(w, d=meters_per_px)
    kr = np.hypot(fy[:, None], fx[None, :])
    s_power_nodc = s_power.copy()
    s_power_nodc[kr < 1e-6] = 0.0
    max_flat = int(np.argmax(s_power_nodc))
    peak_k_cyc_m = float(kr.ravel()[max_flat])
    if peak_k_cyc_m <= 1e-6:
        return RippleReport(True, freq_hz, 0.0, None, "INVALID", ac_rms, "No spatial wave peak resolved")
    wavelength_m = 1.0 / peak_k_cyc_m

    depth_m, regime = solve_water_depth_m(freq_hz, wavelength_m, c)
    if regime == "SHALLOW_RESOLVED" and depth_m is not None:
        why = (
            f"Ripple detected (f={freq_hz:.2f}Hz, lam={wavelength_m:.2f}m) -> "
            f"est depth ~{depth_m:.3f}m (uncompensated for propwash Doppler; DO NOT LAND)"
        )
    elif regime == "DEEP_OR_SATURATED":
        why = (
            f"Ripple detected (f={freq_hz:.2f}Hz, lam={wavelength_m:.2f}m) -> "
            "DEEP/SATURATED (tanh(kh) near 1; DO NOT LAND)"
        )
    else:
        why = f"Ripple detected (f={freq_hz:.2f}Hz, lam={wavelength_m:.2f}m) -> depth unresolved (DO NOT LAND)"
    return RippleReport(True, freq_hz, wavelength_m, depth_m, regime, ac_rms, why)


def estimate_ige_water_advisory(
    alt_agl_m: float,
    cfg: Optional[WaterPhysicsConfig] = None,
) -> IGEAdvisory:
    """
    Cheeseman-Bennett in-ground-effect (IGE) estimate discounted for compliant water.
    Strictly advisory: NEVER bypasses speed caps or encourages low-altitude speeding.
    """
    c = cfg or WaterPhysicsConfig()
    if not math.isfinite(alt_agl_m) or alt_agl_m <= 0.0:
        return IGEAdvisory(0.0, 1.0, 1.0, True, 0.0, True, "Invalid altitude — hold/climb clear of water")

    # Clamp effective height to avoid singularity at z -> 0
    h_eff = max(alt_agl_m, 0.55 * c.rotor_radius_m)
    ratio_sq = (c.rotor_radius_m / (4.0 * h_eff)) ** 2
    t_ratio_rigid = 1.0 / max(1.0 - min(ratio_sq, 0.85), 0.15)
    t_ratio_water = 1.0 + (t_ratio_rigid - 1.0) * max(0.0, min(1.0, c.water_compliance_factor))
    power_factor = float(np.clip(t_ratio_water ** (-1.5), 0.55, 1.0))

    spray_risk = alt_agl_m < c.min_water_clearance_m
    if spray_risk:
        return IGEAdvisory(
            alt_agl_m=alt_agl_m,
            thrust_ratio_ige=float(t_ratio_water),
            hover_power_factor=power_factor,
            spray_risk=True,
            recommended_max_speed_mps=0.0,
            advisory_only=True,
            reason=(
                f"SPRAY/IMMERSION RISK (alt={alt_agl_m:.2f}m < {c.min_water_clearance_m:.2f}m): "
                "do NOT speed up over water — climb clear"
            ),
        )

    # Bounded advisory only (no auto-boost above configured safe speed cap)
    rec_speed = float(c.max_advisory_speed_mps)
    return IGEAdvisory(
        alt_agl_m=alt_agl_m,
        thrust_ratio_ige=float(t_ratio_water),
        hover_power_factor=power_factor,
        spray_risk=False,
        recommended_max_speed_mps=rec_speed,
        advisory_only=True,
        reason=(
            f"IGE advisory over water: T_ratio={t_ratio_water:.2f}, "
            f"hover_pwr={power_factor:.2f} (cap {rec_speed:.1f} m/s; advisory only)"
        ),
    )


def compute_image_sharpness(rgb_or_gray: np.ndarray) -> float:
    """Variance of discrete 4-neighbor Laplacian (higher = sharper; pure NumPy)."""
    arr = rgb_or_gray.astype(np.float32)
    if arr.ndim == 3:
        gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    elif arr.ndim == 2:
        gray = arr
    else:
        return 0.0
    if gray.shape[0] < 3 or gray.shape[1] < 3 or not np.all(np.isfinite(gray)):
        return 0.0
    if float(np.max(gray)) <= 1.5:
        gray = gray * 255.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(lap))


def apply_safety_veto(
    depth_report: SurfaceReport,
    sharpness_var: float,
    ripple: Optional[RippleReport] = None,
    advisor_label: Optional[SurfaceType] = None,
    advisor_conf: float = 0.0,
    cfg: Optional[WaterPhysicsConfig] = None,
) -> VetoDecision:
    """
    NON-NEGOTIABLE decision & veto gate fusing:
      1) water-ripple detector (immediate WATER veto regardless of depth or blur),
      2) depth/rangefinder physical hazards (WATER/GLASS/MUD/SINKHOLE/LOOSE_CANOPY always override blur/ML),
      3) camera sharpness (blocks landing/perch approval on motion-blurred/defocused frames),
      4) optional neural advisory label (low-threshold hazard veto, high-threshold SAFE approval).
    """
    c = cfg or WaterPhysicsConfig()
    w_depth = ripple.depth_m if ripple is not None else depth_report.water_depth_est_m
    w_regime = ripple.depth_regime if ripple is not None else depth_report.water_depth_regime
    sharp_clean = float(sharpness_var) if math.isfinite(sharpness_var) else 0.0

    # 1. Water-ripple gate (ANY ripple -> immediate WATER veto even if shallow or low-texture!)
    if ripple is not None and ripple.ripple_detected:
        return VetoDecision(
            "VETO_REJECT", SurfaceType.WATER, True, "RIPPLE",
            sharp_clean, w_depth, w_regime,
            f"VETO: {ripple.reason}",
        )

    # 2. Explicit depth/spectral physical hazards (never masked by sharpness gate!)
    if depth_report.surface_type in _HAZARD_CLASSES:
        src = "RIPPLE" if depth_report.water_depth_regime not in ("NONE", "INVALID", "") else "DEPTH"
        return VetoDecision(
            "VETO_REJECT", depth_report.surface_type, True, src,
            sharp_clean, w_depth, w_regime,
            f"VETO (Depth/Geometry): {depth_report.surface_type.value} ({depth_report.reason})",
        )

    # 3. Sharpness gate (blocks landing approval on blurry/defocused frames)
    if not math.isfinite(sharpness_var) or sharpness_var < c.sharpness_min_var:
        return VetoDecision(
            "VETO_REJECT", SurfaceType.UNKNOWN, True, "SHARPNESS",
            sharp_clean, w_depth, w_regime,
            f"VETO: Blurry/unreliable frame (sharpness={sharp_clean:.1f} < {c.sharpness_min_var:.1f})",
        )

    # 4. Non-solid / UNKNOWN geometric rejection
    if not depth_report.is_solid or depth_report.surface_type == SurfaceType.UNKNOWN:
        return VetoDecision(
            "VETO_REJECT", depth_report.surface_type, True, "DEPTH",
            sharp_clean, w_depth, w_regime,
            f"VETO (Depth/Geometry): {depth_report.surface_type.value} ({depth_report.reason})",
        )

    # 5. Optional ML advisor low-threshold hazard veto
    if advisor_label is not None:
        if not math.isfinite(advisor_conf):
            return VetoDecision(
                "VETO_REJECT", SurfaceType.UNKNOWN, True, "LOW_CONF",
                sharp_clean, w_depth, w_regime,
                "VETO: Non-finite ML confidence",
            )
        if advisor_label in _HAZARD_CLASSES and advisor_conf >= c.hazard_veto_conf:
            return VetoDecision(
                "VETO_REJECT", advisor_label, True, "ML_HAZARD",
                sharp_clean, w_depth, w_regime,
                f"VETO (ML Advisor): possible {advisor_label.value} (conf={advisor_conf:.2f})",
            )

    # 6. SAFE_LAND clearance (strict asymmetric approval)
    if depth_report.safe_for_normal_land:
        if depth_report.dropout_ratio > c.max_land_dropout or depth_report.porosity_ratio > c.max_land_porosity:
            return VetoDecision(
                "VETO_REJECT", SurfaceType.UNKNOWN, True, "DEPTH",
                sharp_clean, w_depth, w_regime,
                "VETO: Depth dropout/porosity exceeded safe-land limit",
            )
        if advisor_label is None:
            return VetoDecision(
                "ALLOW_LAND", SurfaceType.SAFE_LAND, False, "NONE",
                sharp_clean, w_depth, w_regime,
                f"ALLOW_LAND: Depth+sharpness verified (ML advisor absent; conf={depth_report.confidence:.2f})",
            )
        if advisor_label == SurfaceType.SAFE_LAND and advisor_conf >= c.safe_approve_conf:
            return VetoDecision(
                "ALLOW_LAND", SurfaceType.SAFE_LAND, False, "NONE",
                sharp_clean, w_depth, w_regime,
                f"ALLOW_LAND: Depth+sharpness+ML agree (ml_conf={advisor_conf:.2f})",
            )
        return VetoDecision(
            "VETO_REJECT", SurfaceType.UNKNOWN, True,
            "DISAGREE" if advisor_label != SurfaceType.SAFE_LAND else "LOW_CONF",
            sharp_clean, w_depth, w_regime,
            f"VETO: ML did not clear SAFE_LAND ({advisor_label.value}, conf={advisor_conf:.2f} < {c.safe_approve_conf:.2f})",
        )

    # 7. Emergency perch only (SOLID_BRANCH / UNSAFE_ROUGH)
    if depth_report.safe_for_perch:
        return VetoDecision(
            "ALLOW_PERCH_ONLY", depth_report.surface_type, False, "NONE",
            sharp_clean, w_depth, w_regime,
            f"ALLOW_PERCH_ONLY: {depth_report.surface_type.value} (emergency use only)",
        )

    return VetoDecision(
        "VETO_REJECT", SurfaceType.UNKNOWN, True, "DEPTH",
        sharp_clean, w_depth, w_regime,
        "VETO: Surface not cleared for landing or perch",
    )
