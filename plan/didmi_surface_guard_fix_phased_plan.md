# DIDMI Surface Guard — Code Audit, Bug Fixes & Phased Build Plan

> **Target Runner:** Antigravity (Helium XHigh)
> **Repo Root:** `didmi-surface-guard/`
> **Execution Rule:** Execute Phases 1 → 4 strictly in order. Run `pytest -v`, `python demo_runner.py`, and `python sim/closed_loop_sim.py` after Phase 4 before touching Phase 5. Keep all internal units in SI (`m`, `s`, `m/s`, `m/s^2`, `Hz`, `rad`). Preserve 100% backwards compatibility on existing dataclass constructors using default values.

---

## 0. Audit Summary — 9 Bugs Found in Current Codebase

| # | File | Exact Bug / Root Cause | Impact | Fix Phase |
|---|---|---|---|---|
| **1** | `flight_loop_hook.py` & `surface_detector.py` | `flight_loop_hook.py` captures at most `n_frames = 3`, while `analyze_multiframe()` requires `len(rgb_frames) >= 4` to run `analyze_ripple_frames()`. Also `np.median()` over 3 frames blurs out Stage-3 propwash flicker (`rgb_flicker`/`depth_jitter`), and `ripple` is never passed into `apply_safety_veto()`. | FFT water-ripple physics is **dead code** in the flight loop; `EventGate` never sees `veto_source == "RIPPLE"`; Stage-3 propwash sensitivity is dampened during rescans. | Phase 1 & 2 |
| **2** | `water_physics.py` | `apply_safety_veto()` checks `sharpness_var < 25.0` **before** checking `RIPPLE` or `DEPTH` hazards. Smooth calm water or glass naturally has near-zero Laplacian variance. | Calm water / glass gets downgraded to `veto_source="SHARPNESS"` and `SurfaceType.UNKNOWN` instead of `WATER`/`GLASS_GLARE`, breaking IGE water advisory & hazard logging. | Phase 1 |
| **3** | `surface_detector.py` | `_find_solid_wood_branch()` only guards against uniform soil when `depth_std <= 0.14 m`. Dry brown sloped hillsides (`depth_std > 0.14 m`) bypass the guard and match wood color/NIR inside 3×3 sub-cells. | Dry brown sloped dirt (`UNSAFE_ROUGH`) gets misclassified as elevated `SOLID_BRANCH`. | Phase 1 |
| **4** | `battery_rth_guard.py` | `self.spots = deque(maxlen=12)` stores `home_xyz` at index `0`. After discovering 12 spots, `home_xyz` is evicted, and `set_home_xyz()` overwrites an arbitrary spot at `spots[0]`. | Drone loses its home pad on long flights and `set_home_xyz()` corrupts spot memory. | Phase 2 |
| **5** | `battery_rth_guard.py` | `_path_back_distance_m()` sums `path_memory` breadcrumbs, but `_handle_divert_and_descent()` flies a straight line to `home_xyz`. Also `_wave_off()` does not reset `self._confirm_count`, Stage 1/2/3 descent drops `pickup_target_xyz` / `pickup_xyz`, and `blacklist_xy` lacks structured hazard warning export. | RTH can fly straight back into a pond/wall it previously flew around; Stage 2 skips re-confirmation after low-alt wave-off; pickup coordinates disappear during descent; no shareable water/mud warning records. | Phase 2 |
| **6** | `training/qlora_worldstate_qwen.py` | `is_solid = sf in {"SAFE_LAND", "SOLID_BRANCH"}`. When `sf == "SOLID_BRANCH"`, `batt > 3.0`, and `rth_ok == True`, control falls through to `else: dec = "LAND_OK"`. | **Critical Safety Bug:** Trains LLM to approve normal `LAND_OK` on a tree branch at 50% battery instead of `HOLD`. | Phase 3 |
| **7** | `training/littlebit_qwen3_1bit.py` | `generate_multi_specialist_corpus()` mixes two incompatible schemas in one dataset (`"decision"` + `world_state/decision_mlp` vs `"action"` + `surface_guard/daa_obstacle/rth_battery`). Also `seq_len=256` risks truncating the closing JSON `}`, and 500 synthetic rows with 0% general replay causes overfitting/forgetting. | Contradictory JSON targets corrupt 1-bit QAT convergence; truncated JSON outputs fail parsing. | Phase 3 |
| **8** | `world_state.py`, `contracts.py`, `training/benchmark_combined_pipeline.py` | `WorldState` omits `depth_std_m`, `slope_deg`, and `nir_mean`, so `benchmark_combined_pipeline.py` fabricates fake proxies (`0.03 if is_solid else 0.35`) from the output label. `ONNXSurfaceAdvisor` also discards the 7-class probability vector needed by `TinyDecisionMLP`. | Benchmark has circular feature leakage; `TinyDecisionMLP` cannot consume live `ONNXSurfaceAdvisor` probabilities in `flight_loop_hook.py`. | Phase 1, 2 & 3 |
| **9** | `training/prep_tartanair_rgb_depth.py` & `training/train_decision_model.py` | Hardcoded local Windows paths (`G:\office\Moozz\...`), no assertion that `ONNXSurfaceAdvisor.classes` matches `CLASSES_7`, and RGB-vs-Depth conflict traps only cover `LOOSE_CANOPY` (missing deceptive `WATER`, `MUD_SWAMP`, `GLASS_GLARE`). | Fails on Colab/Linux without flags; potential silent class-index swap; weak conflict training for mud/water/glare. | Phase 3 |

---

## Phase 1 — Core Contracts, Physics Veto Order & Surface Detector Fixes

### 1.1 `contracts.py`
**Changes:**
- Add `HazardZoneRecord` dataclass for persistent offline-map / HUD / swarm hazard warnings (water, mud, sinkhole, glass, loose canopy).
- Add optional diagnostic fields (`depth_std_m`, `slope_deg`, `nir_mean`) with defaults to `SurfaceReport` so `WorldState` and `TinyDecisionMLP` get real measurements without breaking any existing caller.
- Add optional `hazard_warning` field to `GuardDecision`.

Apply to `contracts.py`:
```python
# Add right below SpotRecord in contracts.py:

@dataclass(frozen=True)
class HazardZoneRecord:
    """Shareable hazard warning for Operator HUD, offline map overlay, and swarm."""
    xyz: Tuple[float, float, float]
    radius_m: float
    surface_type: SurfaceType
    confidence: float
    timestamp_s: float
    reason: str = ""
```

Update `SurfaceReport` in `contracts.py` (append 3 defaulted fields at the end):
```python
@dataclass(frozen=True)
class SurfaceReport:
    surface_type: SurfaceType
    stage: DescentStage
    confidence: float
    is_solid: bool
    safe_for_normal_land: bool
    safe_for_perch: bool
    perch_priority: int                    # 3=SAFE_LAND, 2=SOLID_BRANCH, 1=ROUGH, 0=UNSAFE
    solidity_score: float                  # 0.0..1.0 rigidity & structural continuity
    target_offset_xy: Tuple[float, float]  # Normalized [-1, 1] centering cue to solid branch/spot
    dropout_ratio: float
    porosity_ratio: float                  # Fraction of deep fall-through gaps
    reason: str = ""
    sharpness_var: float = 0.0
    water_depth_est_m: Optional[float] = None
    water_depth_regime: str = "NONE"
    depth_std_m: float = 0.0
    slope_deg: float = 0.0
    nir_mean: float = 0.5
```

Update `GuardDecision` in `contracts.py` (append optional `hazard_warning` field at the end):
```python
@dataclass(frozen=True)
class GuardDecision:
    action: LandingAction
    override_active: bool
    target_xyz: Optional[Tuple[float, float, float]]
    cmd: Optional[VelocityCmd]
    request_camera_rescan: bool
    hud: TelemetryHUDData
    pickup_xyz: Optional[Tuple[float, float, float]] = None
    hazard_warning: Optional[HazardZoneRecord] = None
```

---

### 1.2 `water_physics.py`
**Changes:**
- Reorder `apply_safety_veto()` so **hard physical hazards (`RIPPLE` and `DEPTH` hazards) ALWAYS take precedence over `SHARPNESS`**. That way smooth mirror-like water or glass is always flagged as `WATER` / `GLASS_GLARE` (never downgraded to blurry `UNKNOWN`), while blurry frames still strictly block `ALLOW_LAND` and `ALLOW_PERCH_ONLY`.

Replace `apply_safety_veto()` in `water_physics.py`:
```python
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
```

---

### 1.3 `surface_detector.py`
**Changes:**
1. Store `self.last_ripple: Optional[RippleReport] = None` so `flight_loop_hook.py` can pass the exact `RippleReport` into `apply_safety_veto()`.
2. In `analyze_multiframe()`, compute **burst-level raw frame-to-frame RGB flicker and depth jitter BEFORE median fusion** so Stage-3 propwash ripples are never smoothed away during multi-frame rescans.
3. Populate `depth_std_m`, `slope_deg`, and `nir_mean` on every returned `SurfaceReport`.
4. Fix `_find_solid_wood_branch()` so **continuous brown sloped hillsides (`UNSAFE_ROUGH`) are never misclassified as `SOLID_BRANCH`**:
   - Reject if `wood_mask` covers `> 78%` of the frame (continuous soil/rock hillside, not an isolated branch).
   - Require surrounding background contrast (non-wood background is at least `0.25 m` deeper than the branch, i.e., branch is elevated above foliage/ground).

Update `SurfaceDetector.__init__`, `reset_temporal`, `analyze_multiframe`, `analyze`, `_analyze_core`, and `_find_solid_wood_branch` in `surface_detector.py`:
```python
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
```

Inside `_analyze_core(...)`, incorporate `burst_rgb_flicker` / `burst_depth_jitter` and attach `depth_std_m`, `slope_deg`, `nir_mean` to every returned `SurfaceReport`:
```python
        # Combine single-step temporal diff with multi-frame burst flicker/jitter
        rgb_flicker = max(rgb_flicker, float(burst_rgb_flicker))
        depth_jitter = max(depth_jitter, float(burst_depth_jitter))
```
Ensure `_rep(...)` accepts and forwards `depth_std_m=depth_std`, `slope_deg=slope_deg`, and `nir_mean=nir_mean` (or wrap the return of `_analyze_core` via `replace(...)` so every branch populates all three metrics).

Replace `_find_solid_wood_branch(...)` in `surface_detector.py`:
```python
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
```

---

## Phase 2 — Battery RTH Backtracking, Home Safety, Hazard Warnings & Flight-Loop Integration

### 2.1 `battery_rth_guard.py`
**Changes:**
1. **Home spot never evicted:** Store `self._home_spot = SpotRecord(home_xyz, SurfaceType.SAFE_LAND, 3, 1.0, 0.0)` separately instead of relying on `self.spots[0]`. Include `self._home_spot` as a candidate in `_best_spot()`.
2. **True breadcrumb RTH backtracking:** When `alert == AlertLevel.RTH_ACTIVE` and transiting home, steer toward the latest unvisited waypoint in `self._rth_waypoints` (popping breadcrumbs as the drone passes within `max(0.8, spot_arrival_radius_m)`), ending cleanly at `self.home_xyz`.
3. **Reset confirmation counter on wave-off:** Reset `self._confirm_count = 0` inside `_wave_off()` and `_disarm()` so Stage 2 never skips re-confirmation after a low-altitude wave-off.
4. **Structured Hazard Warnings (`hazard_zones`):** Record every detected hazard (`WATER`, `MUD_SWAMP`, `SINKHOLE`, `GLASS_GLARE`, `LOOSE_CANOPY`) and every wave-off spot into `self.hazard_zones: List[HazardZoneRecord]` (deduplicated within `blacklist_radius_m`), emit the active `hazard_warning` on `GuardDecision`, and provide `export_hazard_zones_jsonl(path)` for offline map persistence & swarm sharing.
5. **Preserve `pickup_target_xyz` / `pickup_xyz` across all descent stages** when `pickup_required=True`.

Key methods to update/add in `battery_rth_guard.py`:
```python
# In __init__:
        self._home_spot = SpotRecord(
            home_xyz, SurfaceType.SAFE_LAND, priority=3, solidity_score=1.0, timestamp_s=0.0
        )
        self.spots: Deque[SpotRecord] = deque(maxlen=12)
        self.blacklist_xy: List[Tuple[float, float]] = []
        self.hazard_zones: List[HazardZoneRecord] = []
        self._last_hazard_warning: Optional[HazardZoneRecord] = None
        self._rth_waypoints: List[Tuple[float, float, float]] = []

# Replace set_home_xyz:
    def set_home_xyz(self, xyz: Tuple[float, float, float]) -> None:
        """Update home / pilot / host position dynamically (SI meters)."""
        self.home_xyz = xyz
        self._home_spot = SpotRecord(
            xyz, SurfaceType.SAFE_LAND, priority=3, solidity_score=1.0, timestamp_s=self.elapsed_s
        )
        if self.path_memory:
            self.path_memory[0] = xyz

# Replace trigger_rth:
    def trigger_rth(self) -> None:
        """Operator or failsafe Return-to-Home trigger (initializes breadcrumb backtrack)."""
        self.rth_requested = True
        self.active_target = self._home_spot
        self._rth_waypoints = list(reversed(self.path_memory))

# Add hazard recorder & JSONL exporter:
    def _record_hazard(self, xyz: Tuple[float, float, float], surface: SurfaceReport) -> Optional[HazardZoneRecord]:
        if surface.is_solid or surface.surface_type == SurfaceType.UNKNOWN:
            return None
        for hz in self.hazard_zones:
            if self._hdist(xyz, hz.xyz) <= self.cfg.blacklist_radius_m and hz.surface_type == surface.surface_type:
                return hz
        rec = HazardZoneRecord(
            xyz=(round(xyz[0], 3), round(xyz[1], 3), round(xyz[2], 3)),
            radius_m=self.cfg.blacklist_radius_m,
            surface_type=surface.surface_type,
            confidence=round(surface.confidence, 3),
            timestamp_s=round(self.elapsed_s, 3),
            reason=surface.reason,
        )
        self.hazard_zones.append(rec)
        return rec

    def export_hazard_zones_jsonl(self, path: str | Path) -> int:
        import json
        from pathlib import Path as _P
        out = _P(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for hz in self.hazard_zones:
                f.write(json.dumps({
                    "xyz_m": list(hz.xyz),
                    "radius_m": hz.radius_m,
                    "surface_type": hz.surface_type.value,
                    "confidence": hz.confidence,
                    "timestamp_s": hz.timestamp_s,
                    "reason": hz.reason,
                }) + "\n")
        return len(self.hazard_zones)

# Replace _best_spot to always include _home_spot without eviction:
    def _best_spot(
        self, xyz: Tuple[float, float, float], allow_perch: bool, max_time_s: Optional[float] = None
    ) -> Optional[SpotRecord]:
        candidates = [self._home_spot, *self.spots]
        valid = [s for s in candidates if not self._is_blacklisted(s.xyz) and (allow_perch or s.priority == 3)]
        if not valid:
            return None
        if max_time_s is not None:
            reachable = [s for s in valid if self._est_time_s(self._hdist(xyz, s.xyz), xyz[2]) <= max_time_s]
            if reachable:
                valid = reachable
        return min(valid, key=lambda s: self._hdist(xyz, s.xyz) - (3.5 * s.priority) - (1.5 * s.solidity_score))
```

Inside `update(...)`:
- Call `self._last_hazard_warning = self._record_hazard(drone_xyz, surface)` right after `self._record_spot(...)` and pass `hazard_warning=self._last_hazard_warning` on returned `GuardDecision` objects.

Inside `_wave_off(...)`:
- Reset `self._confirm_count = 0` when entering `WAVE_OFF_CLIMB`.

Inside `_handle_divert_and_descent(...)`:
- During transit when `alert == AlertLevel.RTH_ACTIVE` and `self._rth_waypoints` is non-empty, pop any breadcrumb within `max(0.8, self.cfg.spot_arrival_radius_m)` and steer toward `steer_xyz = self._rth_waypoints[0]` (falling back to `self.active_target.xyz`).
- In Stage 1, Stage 2, and Stage 3 returns, pass `rth_possible=rth_possible, pilot_pickup_required=pickup_required, pickup_target_xyz=pickup_target` into `self._hud(...)` and `pickup_xyz=pickup_target` into `GuardDecision(...)`.

---

### 2.2 `world_state.py`
**Changes:**
- Add real sensor measurements (`depth_std_m`, `slope_deg`, `nir_mean`) with defaults to `WorldState` so `TinyDecisionMLP` and LLM benchmarks never rely on fabricated proxy features.
- Populate them from `report` inside `EventGate.evaluate(...)`.

Add fields to `WorldState` in `world_state.py` (with defaults at the end for backwards compatibility):
```python
    depth_std_m: float = 0.0
    slope_deg: float = 0.0
    nir_mean: float = 0.5
```

Populate inside `EventGate.evaluate(...)`:
```python
            depth_std_m=round(report.depth_std_m, 4) if report is not None else 0.0,
            slope_deg=round(report.slope_deg, 2) if report is not None else 0.0,
            nir_mean=round(report.nir_mean, 3) if report is not None else 0.5,
```

---

### 2.3 `training/onnx_advisor.py`
**Changes:**
- Add `predict_probs(rgb_u8) -> Tuple[SurfaceType, float, np.ndarray]` aligned to the canonical 7-class order so `TinyDecisionMLP` can consume real probabilities directly in flight.

Add to `ONNXSurfaceAdvisor` in `training/onnx_advisor.py`:
```python
    CANONICAL_7 = (
        SurfaceType.GLASS_GLARE,
        SurfaceType.LOOSE_CANOPY,
        SurfaceType.MUD_SWAMP,
        SurfaceType.SAFE_LAND,
        SurfaceType.SINKHOLE,
        SurfaceType.SOLID_BRANCH,
        SurfaceType.WATER,
    )

    def predict_probs(self, rgb_u8: np.ndarray) -> Tuple[SurfaceType, float, np.ndarray]:
        uniform = np.full(7, 1.0 / 7.0, dtype=np.float32)
        try:
            if rgb_u8 is None or rgb_u8.ndim != 3 or rgb_u8.shape[2] < 3:
                return SurfaceType.UNKNOWN, 0.0, uniform
            img = self._resize_rgb(rgb_u8[..., :3]).astype(np.float32) / 255.0
            x = (img.transpose(2, 0, 1)[None, ...] - self.mean) / self.std
            logits = np.asarray(self.sess.run(None, {self.input_name: x})[0][0], dtype=np.float32)
            if logits.size != len(self.classes) or not np.all(np.isfinite(logits)):
                return SurfaceType.UNKNOWN, 0.0, uniform
            shifted = logits - np.max(logits)
            exps = np.exp(shifted)
            raw_probs = (exps / np.sum(exps)).astype(np.float32)
            # Re-index safely into CANONICAL_7 order (never assumes hardcoded index order!)
            canon_probs = np.zeros(7, dtype=np.float32)
            for src_i, cls in enumerate(self.classes):
                if cls in self.CANONICAL_7:
                    canon_probs[self.CANONICAL_7.index(cls)] = raw_probs[src_i]
            idx = int(np.argmax(raw_probs))
            label, conf = self.classes[idx], float(raw_probs[idx])
            if label == SurfaceType.SAFE_LAND and conf < self.safe_thresh:
                return SurfaceType.UNKNOWN, conf, canon_probs
            return label, conf, canon_probs
        except Exception:
            return SurfaceType.UNKNOWN, 0.0, uniform

    def predict(self, rgb_u8: np.ndarray) -> Tuple[SurfaceType, float]:
        label, conf, _ = self.predict_probs(rgb_u8)
        return label, conf
```

---

### 2.4 `flight_loop_hook.py` & `sim/closed_loop_sim.py`
**Changes:**
1. When `frame_dt_s is not None and meters_per_px is not None and (self._pending_rescan or stage == DescentStage.STAGE_3_SOLIDITY)`, capture `n_frames = 4` (otherwise `3` on standard rescan, `1` on normal step) so `analyze_ripple_frames()` actually runs in flight.
2. Pass `ripple=self.detector.last_ripple` into `apply_safety_veto(...)` so `veto_source == "RIPPLE"` propagates cleanly into `WorldState` and `EventGate`.
3. Add optional `decision_mlp: Optional[TinyDecisionMLP] = None` support to `SurfaceGuardModule.__init__`, storing `self.last_report` and `self.last_mlp_decision` (strictly advisory, gated by `apply_safety_veto`).

Update `flight_loop_hook.py`:
```python
# In SurfaceGuardModule.__init__:
    def __init__(
        self,
        home_xyz: Tuple[float, float, float],
        cfg: Optional[GuardConfig] = None,
        advisor_fn: Optional[AdvisorFn] = None,
        decision_mlp: Optional[TinyDecisionMLP] = None,
    ) -> None:
        self.detector = SurfaceDetector()
        self.guard = BatteryRTHGuard(home_xyz=home_xyz, cfg=cfg)
        self.advisor_fn = advisor_fn
        self.decision_mlp = decision_mlp
        self.last_report: Optional[SurfaceReport] = None
        self.last_veto: Optional[VetoDecision] = None
        self.last_ige: Optional[IGEAdvisory] = None
        self.last_mlp_decision: Optional[DecisionOutput] = None
        self._pending_rescan = False

# Inside SurfaceGuardModule.step():
        wants_ripple_fft = (
            frame_dt_s is not None
            and meters_per_px is not None
            and (self._pending_rescan or stage == DescentStage.STAGE_3_SOLIDITY)
        )
        n_frames = 4 if wants_ripple_fft else (3 if self._pending_rescan else 1)
        ...
        self.last_veto = apply_safety_veto(
            report,
            sharpness_var=report.sharpness_var,
            ripple=self.detector.last_ripple,
            advisor_label=adv_label,
            advisor_conf=adv_conf,
            cfg=self.detector.water_cfg,
        )
        self.last_report = report
```

Also pass `report=mod.last_report` in `sim/closed_loop_sim.py` when calling `gate.evaluate(...)` so real `depth_std_m`, `slope_deg`, `nir_mean`, `dropout_ratio`, and `porosity_ratio` are written into `sim_world_state_packets.jsonl`.

---

## Phase 3 — Training, Distillation & LittleBit-2 QAT Pipeline Fixes

### 3.1 Fix Critical `SOLID_BRANCH` Bug & Unify Schema (`training/qlora_worldstate_qwen.py`)
**Fixes:**
1. **Never output `LAND_OK` on `SOLID_BRANCH` when `batt > 3.0%`!** Split `is_solid` vs `normal_land_ok = (sf == "SAFE_LAND")`.
2. Handle `batt <= 3.0%` on `SAFE_LAND` or `SOLID_BRANCH` as `EMERGENCY_PERCH` rather than `DIVERT_PICKUP`.
3. Use ONE unified JSON output schema across `qlora_worldstate_qwen.py`, `littlebit_qwen3_1bit.py`, and `benchmark_combined_pipeline.py`:
```json
{
  "action": "CONTINUE|AVOID_LEFT|AVOID_RIGHT|CLIMB_CLEAR|HOLD|ABORT_WATER|DIVERT_PICKUP|EMERGENCY_PERCH|LAND_OK",
  "rth_possible": true,
  "pilot_pickup_required": false,
  "hazard_warning": "NONE|WATER|MUD_SWAMP|SINKHOLE|GLASS_GLARE|LOOSE_CANOPY|UNKNOWN",
  "reason": "concise 1-line explanation"
}
```

Replace the decision logic block in `training/qlora_worldstate_qwen.py`:
```python
UNIFIED_SYSTEM_PROMPT = (
    "You are DIDMI's advisory drone coordinator. Given compact sensor/specialist reports, "
    "return ONLY one strict JSON object: "
    '{"action":"CONTINUE|AVOID_LEFT|AVOID_RIGHT|CLIMB_CLEAR|HOLD|ABORT_WATER|DIVERT_PICKUP|EMERGENCY_PERCH|LAND_OK",'
    '"rth_possible":bool,"pilot_pickup_required":bool,'
    '"hazard_warning":"NONE|WATER|MUD_SWAMP|SINKHOLE|GLASS_GLARE|LOOSE_CANOPY|UNKNOWN",'
    '"reason":"concise 1-line explanation"}. '
    "NEVER output LAND_OK on WATER, MUD_SWAMP, SINKHOLE, GLASS_GLARE, LOOSE_CANOPY, SOLID_BRANCH, or UNKNOWN."
)

# Inside generate_balanced_dataset():
        is_solid = sf in {"SAFE_LAND", "SOLID_BRANCH"}
        normal_land_ok = sf == "SAFE_LAND"
        hazard_warn = "NONE" if is_solid else sf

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

        target = {
            "action": act,
            "rth_possible": rth_ok,
            "pilot_pickup_required": pickup or (act == "EMERGENCY_PERCH"),
            "hazard_warning": hazard_warn,
            "reason": why,
        }
```

---

### 3.2 Upgrade `training/littlebit_qwen3_1bit.py` for Scalable Qwen3-8B / 1.7B LittleBit-2 QAT
**Fixes:**
1. Use `UNIFIED_SYSTEM_PROMPT` and consistent `"action"` + `"hazard_warning"` JSON schema for BOTH Surface Guard and DAA rows (zero schema contradiction).
2. Add offline map prior fields (`nearest_water_dist_m`, `nearest_clearing_bearing_deg`, `offline_map_zone`) to specialist payloads so the coordinator learns to fuse offline open-map priors with live sensor warnings.
3. Bump `seq_len` default from `256` to `512` and assert 0 truncated assistant JSON outputs during `pack_for_littlebit()`.
4. Add `--model-preset` (`edge_1p7b -> Qwen/Qwen3-1.7B`, `teacher_8b -> Qwen/Qwen3-8B`, `teacher_14b -> Qwen/Qwen3-14B`) with realistic batch/gradient-accumulation presets and explicit CC BY-NC 4.0 vs Apache 2.0 (NanoQuant / Q4_K_M) production notice.
5. Scale default corpus generation to `--sg-count 3000 --daa-count 2000` (keep `--dry-run` fast with small counts when desired) + verify `littlebit_dir/main.py` exists before `subprocess.run()`.

Key update to `pack_for_littlebit(...)` in `training/littlebit_qwen3_1bit.py`:
```python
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
```

---

### 3.3 Clean Paths, Class-Order Assert & Multi-Hazard Conflict Traps
1. **`training/prep_tartanair_rgb_depth.py`:**
   - Replace hardcoded `G:\office\Moozz\...` defaults with `os.environ.get("DIDMI_DATA_ROOT", str(_ROOT / "data"))`.
   - Use `adv.predict_probs(rgb)` so probabilities are guaranteed to be in `CANONICAL_7` order.
2. **`training/train_decision_model.py`:**
   - Replace hardcoded `G:\office\Moozz\...` default with `DIDMI_DATA_ROOT` env fallback.
   - Inject RGB-vs-Depth conflict traps for ALL deceptive hazards—not just `LOOSE_CANOPY`:
     - `LOOSE_CANOPY` fooling RGB as `SAFE_LAND` (`0.97`) while `porosity=0.38` -> target `1` (`REJECT_HAZARD`)
     - `WATER` fooling RGB as `SAFE_LAND` (`0.95`) while `ripple=True` or `dropout=0.65` -> target `1` (`REJECT_HAZARD`)
     - `MUD_SWAMP` fooling RGB as `SAFE_LAND` (`0.90`) while `nir=0.18, dropout=0.38` -> target `1` (`REJECT_HAZARD`)
     - `GLASS_GLARE` fooling RGB as `SAFE_LAND` (`0.92`) while `sharpness=8.0, dropout=0.55` -> target `1` (`REJECT_HAZARD`)
3. **`training/benchmark_combined_pipeline.py`:**
   - Update `_packet_to_features(pkt)` to read real `pkt["depth_std_m"]`, `pkt["slope_deg"]`, and `pkt["nir_mean"]` when present (falling back only for legacy v0 JSONL files).
   - Accept either `"action"` (new unified schema) or `"decision"` (legacy) when scoring so old and new checkpoints both evaluate cleanly.

---

## Phase 4 — Regression Tests & Verification Gate

Append these 6 new regression tests to `tests/test_module.py`:
```python
def test_brown_sloped_dirt_not_misclassified_as_solid_branch():
    """Dry brown sloped hillside (depth_std > 0.14m) must classify as UNSAFE_ROUGH, never SOLID_BRANCH."""
    det = SurfaceDetector()
    h, w = 36, 36
    rng = np.random.default_rng(19)
    rgb = np.clip(
        np.full((h, w, 3), (125, 92, 68), dtype=np.int16) + rng.integers(-6, 7, size=(h, w, 3)),
        0, 255,
    ).astype(np.uint8)
    # 22-degree continuous sloped hillside (depth_std > 0.16m)
    xs = np.linspace(-0.7, 0.7, w, dtype=np.float32)
    depth = np.tile(2.0 + 0.40 * xs, (h, 1)).astype(np.float32)
    nir = np.full((h, w), 0.42, dtype=np.float32)

    rep = det.analyze(rgb, depth, nir, altitude_m=2.0, stage=DescentStage.STAGE_1_SCREEN)
    assert rep.surface_type == SurfaceType.UNSAFE_ROUGH, f"Expected UNSAFE_ROUGH, got {rep.surface_type}"
    assert rep.surface_type != SurfaceType.SOLID_BRANCH


def test_smooth_water_not_masked_by_sharpness_veto():
    """Featureless calm water (sharpness=0) must remain WATER/DEPTH veto, never UNKNOWN/SHARPNESS."""
    from water_physics import WaterPhysicsConfig, apply_safety_veto

    det = SurfaceDetector()
    rep_w = det.analyze(*_patch((35, 80, 130), np.nan, 0.10), altitude_m=2.0, stage=DescentStage.CRUISE)
    v = apply_safety_veto(rep_w, sharpness_var=0.0, cfg=WaterPhysicsConfig())
    assert v.vetoed is True
    assert v.final_surface == SurfaceType.WATER
    assert v.veto_source in ("DEPTH", "RIPPLE")


def test_flight_loop_hook_runs_4frame_ripple_fft_and_sets_ripple_veto():
    """SurfaceGuardModule must capture 4 frames when ripple FFT params are supplied and propagate RIPPLE veto."""
    import math
    cfg = GuardConfig(total_flight_time_s=100.0)
    mod = SurfaceGuardModule(home_xyz=(0.0, 0.0, 1.5), cfg=cfg)
    mod.guard.stage = DescentStage.STAGE_3_SOLIDITY  # Low-alt solidity test

    frame_idx = {"i": 0}
    dt_s, m_per_px = 0.05, 0.025
    xs = np.arange(36, dtype=np.float32) * m_per_px

    def wave_cam():
        t = frame_idx["i"] * dt_s
        frame_idx["i"] += 1
        wave = 25.0 * np.sin(2.0 * math.pi * (xs / 0.50 - 0.68 * t))
        rgb = np.clip(np.full((36, 36, 3), (120, 118, 115), dtype=np.float32) + wave[None, :, None], 0, 255).astype(np.uint8)
        depth = np.full((36, 36), 0.65, dtype=np.float32)
        nir = np.full((36, 36), 0.45, dtype=np.float32)
        return rgb, depth, nir

    dec, _ = mod.step(
        dt=0.1, drone_xyz=(2.0, 0.0, 0.65), capture_fn=wave_cam,
        frame_dt_s=dt_s, meters_per_px=m_per_px,
    )
    assert frame_idx["i"] == 4
    assert mod.last_veto is not None and mod.last_veto.veto_source == "RIPPLE"
    assert dec.hud.surface_type == SurfaceType.WATER


def test_home_spot_never_evicted_after_20_spots_and_hazard_zones_logged():
    """Home spot must survive >12 discovered spots; hazards must emit structured HazardZoneRecords."""
    det = SurfaceDetector()
    guard = BatteryRTHGuard(home_xyz=(0.0, 0.0, 2.0), cfg=GuardConfig(total_flight_time_s=600.0))
    ok_rep = det.analyze(*_patch((145, 138, 120), 2.0, 0.62), altitude_m=2.0, stage=DescentStage.CRUISE)
    mud_rep = det.analyze(*_patch((70, 68, 50), 2.0, 0.25), altitude_m=2.0, stage=DescentStage.CRUISE)

    for i in range(1, 21):
        guard.update(0.1, (float(i * 3), 0.0, 2.0), ok_rep)

    # Home (0,0) must still be retrievable when near origin
    best = guard._best_spot((0.2, 0.0, 2.0), allow_perch=False)
    assert best is not None and best.xyz == (0.0, 0.0, 2.0)

    # Mud hazard must log a structured HazardZoneRecord + emit hazard_warning
    dec = guard.update(0.1, (65.0, 0.0, 2.0), mud_rep)
    assert dec.hazard_warning is not None
    assert dec.hazard_warning.surface_type == SurfaceType.MUD_SWAMP
    assert len(guard.hazard_zones) >= 1


def test_rth_backtracks_path_memory_breadcrumbs():
    """RTH transit should follow recorded path_memory breadcrumbs back rather than cutting straight."""
    det = SurfaceDetector()
    guard = BatteryRTHGuard(home_xyz=(0.0, 0.0, 2.0), cfg=GuardConfig(total_flight_time_s=600.0))
    ok_rep = det.analyze(*_patch((145, 138, 120), 2.0, 0.62), altitude_m=2.0, stage=DescentStage.CRUISE)

    # Record an L-shaped breadcrumb path: (0,0) -> (10,0) -> (10,10)
    guard.path_memory = [(0.0, 0.0, 2.0), (10.0, 0.0, 2.0), (10.0, 10.0, 2.0)]
    guard.trigger_rth()
    dec = guard.update(0.1, (10.0, 12.0, 2.0), ok_rep)
    assert dec.action == LandingAction.TRANSIT_TO_SPOT
    assert dec.cmd is not None
    # Must steer south toward (10, 10) first (vy < 0, |vx| near 0), NOT diagonally toward (0, 0)!
    assert dec.cmd.vy < -0.5 and abs(dec.cmd.vx) < 0.2


def test_qlora_dataset_never_approves_land_ok_on_solid_branch():
    """Regression test for Bug #6: SOLID_BRANCH at normal battery must NEVER be labeled LAND_OK."""
    import json, tempfile
    from pathlib import Path
    from training.qlora_worldstate_qwen import generate_balanced_dataset

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sft.jsonl"
        generate_balanced_dataset(p, count=250, seed=7)
        for line in p.read_text(encoding="utf-8").splitlines():
            msgs = json.loads(line)["messages"]
            inp = json.loads(msgs[1]["content"])
            out = json.loads(msgs[2]["content"])
            sf = inp["world_state"]["surface_type"]
            assert "action" in out and "hazard_warning" in out
            if sf != "SAFE_LAND":
                assert out["action"] != "LAND_OK", f"Unsafe LAND_OK generated for {sf}: {out}"
```

### Phase 4 Exit Verification Commands
Run all 4 commands and confirm 100% pass before proceeding to Phase 5:
```bash
pytest -v
python demo_runner.py
python sim/closed_loop_sim.py
python training/littlebit_qwen3_1bit.py --dry-run --sg-count 50 --daa-count 50 --out-dir runs/lb_verify
```

---

## Phase 5 — Post-Fix Roadmap: Split Decision Models, Offline Maps & Qwen3/LittleBit-2 Distillation

> **Gate:** Do NOT start Phase 5 until Phases 1–4 pass all automated checks above.

### Phase 5A — Split Into 4 Specialized Drone-Only Micro-Models + Deterministic Safety Arbiter
Replace the single monolithic decision head with one shared fast sensor/vision feature extractor feeding 4 independent INT8 / sub-1-bit micro decision heads (each `< 5 KB`, `< 0.1 ms` CPU), arbitrated by one deterministic `SafetyArbiter`:

| Module / File | Specialized Role | Compact Input Features | Output Contract |
|---|---|---|---|
| `heads/landing_head.py` (Surface Guard) | Safe zone landing vs. water/mud/sinkhole/glare/loose canopy + perch priority | 7-class RGB probs + depth dropout/porosity/std/slope + sharpness + ripple + NIR + battery/RTH | `LandingHeadOutput` (`SAFE_LAND`, `REJECT_HAZARD`, `PERCH_BRANCH`, `ESCALATE_LLM`) + `HazardZoneRecord` |
| `heads/direction_head.py` | Waypoint heading & corridor alignment using offline map priors | Goal bearing + VIO drift + offline map corridor vector + nearest pre-mapped water/obstacle bearing | `DirectionHeadOutput` (`target_yaw_rad`, `corridor_conf`) |
| `heads/maneuverability_head.py` | Local agile obstacle avoidance & high-speed TTC dodging (30–60+ Hz) | L/C/R depth sectors + optical flow loom + oncoming TTC + IMU angular rates | `ManeuverHeadOutput` (`avoid_vx`, `avoid_vy`, `avoid_vz`, `urgency`) |
| `heads/movability_head.py` | Dynamic flight-envelope limiter (speed/tilt/thrust caps) | Battery % + wind/drag estimate + IGE spray risk + RF/GNSS interference score | `MovabilityEnvelope` (`max_hspeed_mps`, `max_vspeed_mps`, `max_tilt_deg`) |
| `arbiter/safety_arbiter.py` | Single non-negotiable deterministic mixer | All 4 head outputs + `apply_safety_veto()` + `BatteryRTHGuard` | Final clamped `VelocityCmd` (models can never fight each other) |

### Phase 5B — Offline Open Map Data Engine (Main DIDMI + Surface Guard Prior)
- **Storage Rule:** Never apply 1-bit weight quantization to raw map coordinates or heightmaps (destroys metric precision). Use classical spatial compression (cropped corridor OpenStreetMap water/road/building vectors + Copernicus/SRTM DEM `int16` tiles).
- **Two-Way Surface Guard Integration:**
  1. **Pre-Flight Prior (Map → Surface Guard):** `offline_map_prior.py` queries the offline corridor tile at `(x, y)` and injects `map_water_prior`, `nearest_clearing_xyz`, and `terrain_slope_prior` into `WorldState` (pre-blacklisting lakes/rivers before takeoff).
  2. **In-Flight Dynamic Overlay (Surface Guard → Map):** Every new `HazardZoneRecord` (puddles, fresh mud, glass rooftops, sinkholes) appends to `mission_hazards_overlay.jsonl` so the drone and swarm remember newly discovered hazards across passes.

### Phase 5C — 10B-Class Teacher → Drone-Only Distillation & LittleBit-2 QAT Pipeline
Execute on Linux CUDA GPU (Colab A100/L4 or Kaggle GPU):
1. **Step 1 — Fine-Tune Teacher (`Qwen3-8B` or `Qwen3-14B`, Apache 2.0) with QLoRA:**
   - Mix 75–80% diverse drone multi-specialist scenarios (Surface Guard + DAA + Offline Map + RTH dilemmas, ~10,000+ trajectories) + 20–25% general spatial/physics/JSON replay to prevent catastrophic forgetting.
   - Use Qwen3 Thinking Mode offline to verify edge-case reasoning traces.
2. **Step 2 — Distill Drone-Only Intelligence Down to Fast Runtime Tiers:**
   - **Layer 1 (Onboard Real-Time, 100% Drone-Only, 30–100+ Hz):** Run the Teacher offline across TartanAir V2 + PyBullet + real flight frames to soft-label the 4 tiny micro-heads (`< 5 KB` each, zero vocabulary/embedding overhead).
   - **Layer 2 (Async Event-Triggered Reasoner, 0.2–2 Hz):** Distill concise non-thinking JSON outputs into `Qwen3-1.7B` or `Qwen3-4B` (or `Qwen3-8B` for a high-altitude Head Unit), waking ONLY when `EventGate.needs_reasoning == True` or a micro-head outputs `ESCALATE_LLM`.
3. **Step 3 — LittleBit-2 Quantization-Aware Training (QAT) & Licensing Split:**
   - **R&D / Learning Track:** Run `SamsungLabs/LittleBit` (LittleBit-2, `--use_itq True --residual True --eff_bit 1.0`, ranks divisible by 128; avoid 0.1 BPW for safety reasoning). Quantize embeddings/head separately (e.g., `Q6_K`/`Q8_0` in GGUF) so FP16 embeddings do not bloat disk size. *(Strictly non-commercial: CC BY-NC 4.0.)*
   - **Commercial / Production Track:** Use Apache 2.0 `SamsungLabs/NanoQuant` (sub-1-bit PTQ) or `llama.cpp` `Q4_K_M` / INT4 for Layer 2, and export the 4 Layer-1 micro-heads + deterministic Safety Arbiter into a zero-Python C++ / Rust embedded runtime (`didmi_heads.lbit`).

### Phase 5D — Repo Hygiene Cleanup
- Confirm `.gitignore` continues ignoring `models/`, `runs/`, `__pycache__/`, `*.pyc`, `*.pt`, `*.onnx`, and replace any overly broad `*token*` pattern with `token.json`, `*.token`, `.hf_token`.
- Delete the broken dynamic INT8 ONNX (`models/v0.1-mobilenetv3-small/surface_guard_mobilenetv3_small_int8.onnx`) if present.
- Remove tracked bytecode/model blobs if any exist in Git history (`git rm -r --cached __pycache__ models`), and host trained `.pt`/`.onnx`/`.lbit` weights on Hugging Face Hub or GitHub Releases.
- Update `README.md` with the new architecture diagram, `water_physics.py`, `world_state.py`, `decision_model.py`, `sim/closed_loop_sim.py`, and Phase 5 multi-head roadmap.