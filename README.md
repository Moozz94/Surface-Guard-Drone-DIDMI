# DIDMI Surface Guard (Standalone Module)

Standalone, lightweight Python module for **multi-stage surface verification**, **solid wood branch vs. loose canopy detection**, **per-1% battery & Return-to-Home (RTH) tracking**, **active RGB+Depth recalculation**, and a **live operator telemetry HUD**.

Designed to live in its own Git repository and drop cleanly into `didmi-v1-sim` later without rewriting V1 flight, physics, or AI modules.

## Key Capabilities
1. **3-Stage Progressive Surface Verification (`surface_detector.py`):**
   - **Stage 1 (Macro Screen):** Fast RGB + NIR (`NDWI_lite`) + depth dropout & flatness screen.
   - **Stage 2 (Intensive Hover Check):** Detects hidden sinkhole concavity, glass/mirror glare, dark mud/swamp, and porous canopies.
   - **Stage 3 (Pre-Touchdown Solidity & Propwash Test):** Catches still water ripples and flexing foliage under rotor downwash (with burst flicker/jitter preserved before median fusion), triggering automatic wave-off and coordinate blacklisting.
2. **Water Physics & Non-Negotiable Safety Veto (`water_physics.py`):**
   - Gravity-capillary dispersion FFT ripple detector, Cheeseman-Bennett near-water IGE spray advisory, Laplacian sharpness gate, and asymmetric veto gate (`RIPPLE` / physical hazards always override blur and ML).
3. **Solid Wood Branch vs. Loose Canopy (`SOLID_BRANCH` vs. `LOOSE_CANOPY`):**
   - Rejects porous leafy canopies and continuous brown sloped hillsides (`UNSAFE_ROUGH`).
   - Prioritizes flat land (`SAFE_LAND`), then elevated rigid wood branches (`SOLID_BRANCH`), then solid rough ground (`UNSAFE_ROUGH`).
4. **Per-1% Battery Tracker, RTH Backtracking & Hazard Zones (`battery_rth_guard.py`):**
   - Keeps `home_xyz` pinned (never evicted by the 12-spot buffer), backtracks `path_memory` breadcrumbs on RTH, records deduplicated `HazardZoneRecord` entries (`export_hazard_zones_jsonl()`), triggers multi-frame RGB+Depth recalculation on 1% drops, and handles `<= 3%` / `<= 1%` emergency perch with IMU contact disarm.
5. **Compact WorldState, Tiny Decision MLP & Closed-Loop Sim:**
   - `world_state.py`: ~300-byte telemetry/LLM event gate with real `depth_std_m`, `slope_deg`, and `nir_mean`.
   - `decision_model.py`: <5 KB pure-NumPy INT8 RGB+Depth advisory MLP (always subordinate to `apply_safety_veto()`).
   - `sim/closed_loop_sim.py`: 3 deterministic closed-loop CPU safety scenarios.
6. **Phase 5A Split Micro-Heads & Deterministic Safety Arbiter (`heads/`, `arbiter/safety_arbiter.py`):**
   - **Coordinate frame:** **ENU (East-North-Up) / FLU (Forward-Left-Up)** (`+z` UP, `vz > 0` climbs, `yaw_rate > 0` CCW), SI units internally.
   - `LandingHead` (`heads/landing_head.py`), `DirectionHead` (`heads/direction_head.py`), `ManeuverabilityHead` (`heads/maneuverability_head.py`), and `MovabilityHead` (`heads/movability_head.py`), mixed deterministically by `SafetyArbiter` (`Guard override > high-urgency collision avoidance > nominal guidance`, clamped to `MovabilityEnvelope`).
7. **Phase 5B Offline Open Map Prior (`offline_map_prior.py`):**
   - Classical spatial compression (`int16` DEM elevation tiles in cm + corridor water/clearing zones) with a built-in `OfflineMapPrior.synthetic_corridor()` fixture and two-way `mission_hazards_overlay.jsonl` persistence.
8. **Operator HUD (`ui_hud.py`):**
   - Displays remaining battery/time, surface solidity, landing time & battery needed, and live RTH distance/time/battery margin (both OpenCV overlay and CLI readout).

## Quickstart
```bash
# Using local .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe demo_runner.py
.venv\Scripts\python.exe sim/closed_loop_sim.py
```

## Phase 5C Training / Distillation Note
Training scripts under `training/` target Linux CUDA GPUs (Colab/Kaggle L4/A100) and use the unified JSON schema (`action`, `rth_possible`, `pilot_pickup_required`, `hazard_warning`, `reason`). `SamsungLabs/LittleBit` is **CC BY-NC 4.0** (R&D/learning only); use Apache 2.0 `NanoQuant` PTQ or `llama.cpp` `Q4_K_M` for commercial/production deployment.

## Integrating into `didmi-v1-sim` Later
```python
from flight_loop_hook import SurfaceGuardModule

guard_mod = SurfaceGuardModule(home_xyz=mission.start_xyz)

# Inside your flight loop:
decision, hud_frame = guard_mod.step(
    dt=dt,
    drone_xyz=drone_pos,
    capture_fn=lambda: (rgb_patch, depth_patch, nir_patch),
    imu_accel_norm=imu_accel_norm,
    render_frame_bgr=chase_frame,
)
if decision.override_active and decision.cmd is not None:
    vel_cmd = decision.cmd
```
