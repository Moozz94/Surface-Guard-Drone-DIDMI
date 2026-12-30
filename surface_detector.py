"""
Multi-Stage Surface Detector with Solid Wood Branch vs. Loose Canopy Verification.
Runs in < 2 ms on CPU using pure NumPy.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List, Optional, Tuple
import warnings
import numpy as np

from contracts import DescentStage, SurfaceReport, SurfaceType
from water_physics import (
    RippleReport,
    WaterPhysicsConfig,
    analyze_ripple_frames,
    compute_image_sharpness,
)


@dataclass
class DetectorConfig:
    stage1_min_alt_m: float = 1.8
    stage2_min_alt_m: float = 0.8
    max_depth_m: float = 15.0

    # Flatness gates tighten through Stage 1 -> 2 -> 3
    stage1_max_std_m: float = 0.14
    stage2_max_std_m: float = 0.06
    stage3_max_std_m: float = 0.035
    max_slope_deg: float = 10.0

    # Hazard thresholds
    water_dropout_thresh: float = 0.35
    water_ndwi_thresh: float = 0.12
    water_nir_max: float = 0.26
    glass_glare_thresh: float = 0.25
    glass_max_texture: float = 6.0
    sinkhole_concavity_m: float = 0.22
    mud_nir_max: float = 0.36
    mud_brightness_max: float = 0.40

    # Solid wood branch vs. porous leafy canopy gates
    canopy_porosity_gap_m: float = 0.40
    max_solid_porosity: float = 0.12
    branch_max_local_std_m: float = 0.07
    min_branch_width_m: float = 0.14

    # Stage 3 propwash flutter / ripple thresholds
    propwash_rgb_flicker: float = 0.075
    propwash_depth_jitter: float = 0.040


class SurfaceDetector:
    """Continuous terrain classifier + 3-stage solidity & branch verifier."""

    def __init__(
        self,
        cfg: Optional[DetectorConfig] = None,
        water_cfg: Optional[WaterPhysicsConfig] = None,
    ) -> None:
        self.cfg = cfg or DetectorConfig()
        self.water_cfg = water_cfg or WaterPhysicsConfig()
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_depth: Optional[np.ndarray] = None
        self.last_ripple: Optional[RippleReport] = None

    def reset_temporal(self) -> None:
        self._prev_gray = None
        self._prev_depth = None
        self.last_ripple = None

    def stage_for_altitude(self, altitude_m: float, descending: bool) -> DescentStage:
        if not descending:
            return DescentStage.CRUISE
        if altitude_m > self.cfg.stage1_min_alt_m:
            return DescentStage.STAGE_1_SCREEN
        if altitude_m > self.cfg.stage2_min_alt_m:
            return DescentStage.STAGE_2_VERIFY
        return DescentStage.STAGE_3_SOLIDITY

    def analyze_multiframe(
        self,
        rgb_frames: List[np.ndarray],
        depth_frames: List[np.ndarray],
        nir_frames: Optional[List[Optional[np.ndarray]]],
        altitude_m: float,
        stage: DescentStage,
        dt_s: Optional[float] = None,
        meters_per_px: Optional[float] = None,
    ) -> SurfaceReport:
        """Fuse multiple fresh RGB+Depth captures while preserving burst propwash flicker & FFT ripples."""
        self.last_ripple = None
        if len(rgb_frames) == 1:
            nir0 = nir_frames[0] if nir_frames else None
            return self.analyze(rgb_frames[0], depth_frames[0], nir0, altitude_m, stage)

        grays = [
            (0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]).astype(np.float32) / 255.0
            for f in rgb_frames
        ]

        # Measure raw burst temporal instability BEFORE median fusion can smooth it out
        burst_rgb_flicker = 0.0
        burst_depth_jitter = 0.0
        for i in range(1, len(grays)):
            if grays[i].shape == grays[i - 1].shape:
                burst_rgb_flicker = max(burst_rgb_flicker, float(np.mean(np.abs(grays[i] - grays[i - 1]))))
            d0 = depth_frames[i - 1].astype(np.float32)
            d1 = depth_frames[i].astype(np.float32)
            if d0.shape == d1.shape:
                both = np.isfinite(d0) & np.isfinite(d1) & (d0 > 0.05) & (d1 > 0.05)
                if int(np.sum(both)) >= 16:
                    burst_depth_jitter = max(burst_depth_jitter, float(np.mean(np.abs(d1[both] - d0[both]))))

        ripple: Optional[RippleReport] = None
        if dt_s is not None and meters_per_px is not None and len(rgb_frames) >= 4:
            ripple = analyze_ripple_frames(grays, dt_s, meters_per_px, self.water_cfg)
        self.last_ripple = ripple

        fused_rgb = np.median(np.stack(rgb_frames, axis=0), axis=0).astype(np.uint8)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fused_depth = np.nanmedian(np.stack(depth_frames, axis=0), axis=0).astype(np.float32)
        fused_nir = None
        if nir_frames and all(f is not None for f in nir_frames):
            fused_nir = np.median(np.stack(nir_frames, axis=0), axis=0).astype(np.float32)

        return self.analyze(
            fused_rgb, fused_depth, fused_nir, altitude_m, stage,
            ripple=ripple,
            burst_rgb_flicker=burst_rgb_flicker,
            burst_depth_jitter=burst_depth_jitter,
        )

    def analyze(
        self,
        rgb_patch: np.ndarray,
        depth_patch: np.ndarray,
        nir_patch: Optional[np.ndarray],
        altitude_m: float,
        stage: DescentStage = DescentStage.CRUISE,
        ripple: Optional[RippleReport] = None,
        burst_rgb_flicker: float = 0.0,
        burst_depth_jitter: float = 0.0,
    ) -> SurfaceReport:
        sharpness_var = compute_image_sharpness(rgb_patch)
        if ripple is not None:
            self.last_ripple = ripple
        rep = self._analyze_core(
            rgb_patch, depth_patch, nir_patch, altitude_m, stage, ripple,
            burst_rgb_flicker=burst_rgb_flicker,
            burst_depth_jitter=burst_depth_jitter,
        )
        return replace(rep, sharpness_var=sharpness_var)

    def _analyze_core(
        self,
        rgb_patch: np.ndarray,
        depth_patch: np.ndarray,
        nir_patch: Optional[np.ndarray],
        altitude_m: float,
        stage: DescentStage = DescentStage.CRUISE,
        ripple: Optional[RippleReport] = None,
        burst_rgb_flicker: float = 0.0,
        burst_depth_jitter: float = 0.0,
    ) -> SurfaceReport:
        rgb_f = rgb_patch.astype(np.float32) / 255.0
        r, g, b = rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2]
        gray = 0.299 * r + 0.587 * g + 0.114 * b

        nir = (
            np.clip(0.55 * g + 0.35 * r - 0.30 * b, 0.0, 1.0)
            if nir_patch is None
            else np.clip(nir_patch.astype(np.float32), 0.0, 1.0)
        )

        # 1. Optical cues
        nir_mean = float(np.mean(nir))
        r_m, g_m, b_m = float(np.mean(r)), float(np.mean(g)), float(np.mean(b))
        brightness = float(np.mean(gray))
        ndwi = float((g_m - nir_mean) / (g_m + nir_mean + 1e-6))
        green_excess = float(np.mean(g - 0.5 * (r + b)))

        sat = np.max(rgb_f, axis=-1) - np.min(rgb_f, axis=-1)
        glare_ratio = float(np.mean((gray > 0.85) & (sat < 0.15)))
        texture = float(
            100.0 * (np.mean(np.abs(np.diff(gray, axis=1))) + np.mean(np.abs(np.diff(gray, axis=0))))
        )

        # 2. Depth validity, porosity (fall-through holes), slope & sinkhole concavity
        depth = depth_patch.astype(np.float32)
        valid = np.isfinite(depth) & (depth > 0.05) & (depth < self.cfg.max_depth_m)
        dropout = float(1.0 - np.mean(valid))

        if int(np.sum(valid)) >= 16:
            vd = depth[valid]
            depth_std = float(np.std(vd))
            leading_d = float(np.percentile(vd, 15))
            porosity = float(np.mean(vd > leading_d + self.cfg.canopy_porosity_gap_m))
            slope_deg = self._slope_deg(depth, valid, altitude_m)
            concavity_m = self._concavity_m(depth, valid)
        else:
            depth_std, porosity, slope_deg, concavity_m = 9.9, 1.0, 90.0, 0.0

        # 3. Propwash temporal flutter / ripple detection
        rgb_flicker, depth_jitter = 0.0, 0.0
        if (
            self._prev_gray is not None
            and self._prev_gray.shape == gray.shape
            and self._prev_depth is not None
            and self._prev_depth.shape == depth.shape
        ):
            rgb_flicker = float(np.mean(np.abs(gray - self._prev_gray)))
            both = valid & np.isfinite(self._prev_depth) & (self._prev_depth > 0.05)
            if int(np.sum(both)) >= 16:
                depth_jitter = float(np.mean(np.abs(depth[both] - self._prev_depth[both])))
        self._prev_gray = gray.copy()
        self._prev_depth = depth.copy()

        # Combine single-step temporal diff with multi-frame burst flicker/jitter
        rgb_flicker = max(rgb_flicker, float(burst_rgb_flicker))
        depth_jitter = max(depth_jitter, float(burst_depth_jitter))

        propwash_unstable = (
            stage == DescentStage.STAGE_3_SOLIDITY
            and (rgb_flicker >= self.cfg.propwash_rgb_flicker or depth_jitter >= self.cfg.propwash_depth_jitter)
        )

        # 4. Hazard & Solidity Classification
        # (A) Glass / Mirror
        if glare_ratio >= self.cfg.glass_glare_thresh and texture <= self.cfg.glass_max_texture:
            return self._rep(
                SurfaceType.GLASS_GLARE, stage, 0.90, False, False, False, 0, 0.0,
                (0.0, 0.0), dropout, porosity, "Specular glass/mirror glare",
                depth_std_m=depth_std, slope_deg=slope_deg, nir_mean=nir_mean,
            )

        # (B) Water (spectral/dropout, Stage 3 propwash ripple, or FFT ripple report)
        if (
            (ripple is not None and ripple.ripple_detected)
            or dropout >= self.cfg.water_dropout_thresh
            or (ndwi >= self.cfg.water_ndwi_thresh and nir_mean <= self.cfg.water_nir_max)
            or (propwash_unstable and nir_mean < 0.38)
        ):
            why = (
                ripple.reason
                if (ripple is not None and ripple.ripple_detected)
                else (
                    "Stage 3 propwash exposed still water"
                    if propwash_unstable
                    else "NIR absorption / depth dropout (water)"
                )
            )
            w_depth = ripple.depth_m if ripple is not None else None
            w_regime = ripple.depth_regime if ripple is not None else "NONE"
            return self._rep(
                SurfaceType.WATER, stage, 0.92, False, False, False, 0, 0.0,
                (0.0, 0.0), dropout, porosity, why,
                water_depth_est_m=w_depth, water_depth_regime=w_regime,
                depth_std_m=depth_std, slope_deg=slope_deg, nir_mean=nir_mean,
            )

        # (C) Sinkhole concavity
        conc_gate = self.cfg.sinkhole_concavity_m * (
            0.85 if stage in (DescentStage.STAGE_2_VERIFY, DescentStage.STAGE_3_SOLIDITY) else 1.3
        )
        if concavity_m >= conc_gate:
            return self._rep(
                SurfaceType.SINKHOLE, stage, 0.88, False, False, False, 0, 0.0,
                (0.0, 0.0), dropout, porosity, f"Concave sinkhole ({concavity_m:.2f}m drop)",
                depth_std_m=depth_std, slope_deg=slope_deg, nir_mean=nir_mean,
            )

        # (D) Solid Wood Branch vs. Loose Porous Canopy (critical for perch safety)
        branch_found, branch_score, branch_offset = self._find_solid_wood_branch(
            r, g, b, gray, nir, depth, valid, altitude_m
        )
        if branch_found:
            if propwash_unstable:
                return self._rep(
                    SurfaceType.LOOSE_CANOPY, stage, 0.86, False, False, False, 0, 0.1,
                    (0.0, 0.0), dropout, porosity, "Branch/foliage flexed under propwash — fall-through risk",
                    depth_std_m=depth_std, slope_deg=slope_deg, nir_mean=nir_mean,
                )
            return self._rep(
                SurfaceType.SOLID_BRANCH, stage, 0.88, True, False, True, 2, branch_score,
                branch_offset, dropout, porosity, f"Verified rigid wood branch (solidity={branch_score:.2f})",
                depth_std_m=depth_std, slope_deg=slope_deg, nir_mean=nir_mean,
            )

        # Loose leafy canopy (high green/NIR or high through-hole porosity -> DO NOT LAND)
        is_leafy_canopy = (
            (green_excess >= 0.04 and nir_mean >= 0.45 and (porosity > self.cfg.max_solid_porosity or depth_std >= 0.14))
            or porosity > 0.25
        )
        if is_leafy_canopy or (propwash_unstable and green_excess > 0.02):
            return self._rep(
                SurfaceType.LOOSE_CANOPY, stage, 0.88, False, False, False, 0, 0.0,
                (0.0, 0.0), dropout, porosity, f"Porous foliage canopy (fall-through risk, porosity={porosity:.2f})",
                depth_std_m=depth_std, slope_deg=slope_deg, nir_mean=nir_mean,
            )

        # (E) Mud / Swamp
        if (
            nir_mean <= self.cfg.mud_nir_max
            and brightness <= self.cfg.mud_brightness_max
            and ndwi >= -0.05
            and b_m <= g_m + 0.05
        ):
            return self._rep(
                SurfaceType.MUD_SWAMP, stage, 0.84, False, False, False, 0, 0.0,
                (0.0, 0.0), dropout, porosity, "Dark wet mud/swamp",
                depth_std_m=depth_std, slope_deg=slope_deg, nir_mean=nir_mean,
            )

        # (F) Stage 3 non-rigid shift
        if propwash_unstable:
            return self._rep(
                SurfaceType.UNKNOWN, stage, 0.40, False, False, False, 0, 0.0,
                (0.0, 0.0), dropout, porosity, "Surface shifted under propwash",
                depth_std_m=depth_std, slope_deg=slope_deg, nir_mean=nir_mean,
            )

        # (G) Solid Flat Dry Land (Priority 1 — straightforward landing)
        max_std = (
            self.cfg.stage3_max_std_m if stage == DescentStage.STAGE_3_SOLIDITY
            else self.cfg.stage2_max_std_m if stage == DescentStage.STAGE_2_VERIFY
            else self.cfg.stage1_max_std_m
        )
        if (
            dropout <= 0.12
            and porosity <= self.cfg.max_solid_porosity
            and depth_std <= max_std
            and slope_deg <= self.cfg.max_slope_deg
        ):
            solidity = float(np.clip(1.0 - depth_std / (max_std + 1e-6) * 0.25, 0.75, 0.99))
            return self._rep(
                SurfaceType.SAFE_LAND, stage, solidity, True, True, True, 3, solidity,
                (0.0, 0.0), dropout, porosity, f"Verified solid flat land ({stage.value})",
                depth_std_m=depth_std, slope_deg=slope_deg, nir_mean=nir_mean,
            )

        # (H) Solid Dry Rough Ground (Priority 3 fallback)
        if dropout < 0.30 and porosity <= 0.15 and nir_mean > self.cfg.water_nir_max and slope_deg < 28.0:
            solidity = float(np.clip(1.0 - slope_deg / 45.0, 0.40, 0.75))
            return self._rep(
                SurfaceType.UNSAFE_ROUGH, stage, 0.76, True, False, True, 1, solidity,
                (0.0, 0.0), dropout, porosity, f"Solid rough terrain (slope={slope_deg:.1f}deg)",
                depth_std_m=depth_std, slope_deg=slope_deg, nir_mean=nir_mean,
            )

        return self._rep(
            SurfaceType.UNKNOWN, stage, 0.30, False, False, False, 0, 0.0,
            (0.0, 0.0), dropout, porosity, "Unreliable surface reading",
            depth_std_m=depth_std, slope_deg=slope_deg, nir_mean=nir_mean,
        )

    def _find_solid_wood_branch(
        self,
        r: np.ndarray,
        g: np.ndarray,
        b: np.ndarray,
        gray: np.ndarray,
        nir: np.ndarray,
        depth: np.ndarray,
        valid: np.ndarray,
        altitude_m: float,
    ) -> Tuple[bool, float, Tuple[float, float]]:
        """
        Detect a rigid, elevated wooden branch wide enough for drone skids.
        Rejects continuous brown soil/rock hillsides (UNSAFE_ROUGH) by requiring:
          1) wood pixels do not blanket the whole frame (global wood ratio <= 0.78), and
          2) branch pixels stand proud (closer to drone by >= 0.25m) above surrounding
             non-wood background (foliage/ground drop-off).
        """
        if not np.any(valid):
            return False, 0.0, (0.0, 0.0)

        h, w = depth.shape
        footprint_m = max(0.4, 1.15 * max(altitude_m, 0.4))
        px_size_m = footprint_m / max(w, 1)

        green_excess = g - 0.5 * (r + b)
        wood_mask = (
            valid
            & (green_excess < 0.03)
            & (r >= b * 1.05)
            & (gray > 0.14)
            & (gray < 0.65)
            & (nir >= 0.26)
            & (nir <= 0.58)
        )

        # Guard 1: Continuous brown soil/rock hillside (flat OR sloped) is NOT a tree branch
        global_wood_ratio = float(np.mean(wood_mask))
        if global_wood_ratio > 0.78 or global_wood_ratio < 0.08:
            return False, 0.0, (0.0, 0.0)

        # Guard 2: Branch must be elevated above surrounding non-wood background (foliage/air gap)
        bg_mask = valid & (~wood_mask)
        if int(np.sum(bg_mask)) < 16 or int(np.sum(wood_mask)) < 16:
            return False, 0.0, (0.0, 0.0)
        wood_med_d = float(np.median(depth[wood_mask]))
        bg_med_d = float(np.median(depth[bg_mask]))
        # Smaller depth = closer to drone (higher elevation)
        if (bg_med_d - wood_med_d) < 0.25:
            return False, 0.0, (0.0, 0.0)

        best_score = 0.0
        best_offset = (0.0, 0.0)

        for ri in range(3):
            for ci in range(3):
                r0, r1 = int(ri * h / 3), int((ri + 1) * h / 3)
                c0, c1 = int(ci * w / 3), int((ci + 1) * w / 3)

                sub_wood = wood_mask[r0:r1, c0:c1]
                sub_valid = valid[r0:r1, c0:c1]
                wood_ratio = float(np.mean(sub_wood))
                if wood_ratio < 0.35 or int(np.sum(sub_wood)) < 12:
                    continue

                col_wood_counts = np.sum(sub_wood, axis=0)
                row_wood_counts = np.sum(sub_wood, axis=1)
                eff_span_px = min(int(np.max(col_wood_counts)), int(np.max(row_wood_counts)))
                if eff_span_px * px_size_m < self.cfg.min_branch_width_m:
                    continue

                wood_depths = depth[r0:r1, c0:c1][sub_wood]
                wood_std = float(np.std(wood_depths))
                if wood_std > self.cfg.branch_max_local_std_m:
                    continue

                wood_lead = float(np.percentile(wood_depths, 15))
                wood_porosity = float(np.mean(wood_depths > wood_lead + 0.25))
                if wood_porosity > 0.08:
                    continue

                sub_all_d = depth[r0:r1, c0:c1][sub_valid]
                elevation_bonus = (
                    1.0 if float(np.median(wood_depths)) <= float(np.median(sub_all_d)) + 0.10 else 0.7
                )
                flatness = float(np.clip(1.0 - wood_std / self.cfg.branch_max_local_std_m, 0.0, 1.0))
                score = float(
                    np.clip(
                        (0.50 * flatness + 0.35 * min(1.0, wood_ratio * 1.4) + 0.15) * elevation_bonus,
                        0.0,
                        1.0,
                    )
                )

                if score > best_score:
                    best_score = score
                    best_offset = (float((ci - 1) * 0.65), float((1 - ri) * 0.65))

        return (best_score >= 0.55), best_score, best_offset

    @staticmethod
    def _slope_deg(depth: np.ndarray, valid: np.ndarray, alt_m: float) -> float:
        h, w = depth.shape
        fp = max(0.5, 1.15 * max(alt_m, 0.5))
        ys, xs = np.where(valid)
        if ys.size < 16:
            return 90.0
        x_m = (xs.astype(np.float32) / max(w - 1, 1) - 0.5) * fp
        y_m = (ys.astype(np.float32) / max(h - 1, 1) - 0.5) * (fp * h / max(w, 1))
        A = np.column_stack([x_m, y_m, np.ones_like(x_m)])
        try:
            c, _, _, _ = np.linalg.lstsq(A, depth[ys, xs], rcond=None)
            return float(np.degrees(np.arctan(np.hypot(c[0], c[1]))))
        except np.linalg.LinAlgError:
            return 45.0

    @staticmethod
    def _concavity_m(depth: np.ndarray, valid: np.ndarray) -> float:
        h, w = depth.shape
        cm = np.zeros_like(valid, dtype=bool)
        cm[int(h * 0.30):int(h * 0.70), int(w * 0.30):int(w * 0.70)] = True
        inner, rim = valid & cm, valid & (~cm)
        if int(np.sum(inner)) < 8 or int(np.sum(rim)) < 8:
            return 0.0
        return float(np.median(depth[inner]) - np.median(depth[rim]))

    @staticmethod
    def _rep(
        stype: SurfaceType, stage: DescentStage, conf: float, is_solid: bool,
        safe_norm: bool, safe_perch: bool, prio: int, solidity: float,
        offset: Tuple[float, float], dropout: float, porosity: float, reason: str,
        sharpness_var: float = 0.0, water_depth_est_m: Optional[float] = None,
        water_depth_regime: str = "NONE", depth_std_m: float = 0.0,
        slope_deg: float = 0.0, nir_mean: float = 0.5,
    ) -> SurfaceReport:
        return SurfaceReport(
            surface_type=stype, stage=stage, confidence=conf, is_solid=is_solid,
            safe_for_normal_land=safe_norm, safe_for_perch=safe_perch,
            perch_priority=prio, solidity_score=solidity, target_offset_xy=offset,
            dropout_ratio=dropout, porosity_ratio=porosity, reason=reason,
            sharpness_var=sharpness_var, water_depth_est_m=water_depth_est_m,
            water_depth_regime=water_depth_regime, depth_std_m=depth_std_m,
            slope_deg=slope_deg, nir_mean=nir_mean,
        )
