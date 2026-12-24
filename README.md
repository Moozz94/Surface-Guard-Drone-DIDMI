# DIDMI Surface Guard (Standalone Module)

Standalone, lightweight Python module for **multi-stage surface verification**, **solid wood branch vs. loose canopy detection**, **per-1% battery & Return-to-Home (RTH) tracking**, **active RGB+Depth recalculation**, and a **live operator telemetry HUD**.

Designed to live in its own Git repository and drop cleanly into `didmi-v1-sim` later without rewriting V1 flight, physics, or AI modules.

## Key Capabilities
1. **3-Stage Progressive Surface Verification (`surface_detector.py`):**
   - **Stage 1 (Macro Screen):** Fast RGB + NIR (`NDWI_lite`) + depth dropout & flatness screen.
   - **Stage 2 (Intensive Hover Check):** Detects hidden sinkhole concavity, glass/mirror glare, dark mud/swamp, and porous canopies.
   - **Stage 3 (Pre-Touchdown Solidity & Propwash Test):** Catches still water ripples and flexing foliage under rotor downwash, triggering automatic wave-off and coordinate blacklisting.
2. **Solid Wood Branch vs. Loose Canopy (`SOLID_BRANCH` vs. `LOOSE_CANOPY`):**
   - Rejects porous leafy canopies (fall-through risk) using depth porosity gap checks and propwash flutter checks.
   - Prioritizes straightforward flat land (`SAFE_LAND`) first, then verified rigid wood branches (`SOLID_BRANCH`), then solid rough ground (`UNSAFE_ROUGH`).
3. **Per-1% Battery Tracker, Recalculation & RTH (`battery_rth_guard.py`):**
   - Records breadcrumb flight path on every 1% battery drop to estimate RTH distance, time, and required battery percentage.
   - Automatically triggers 3-frame RGB+Depth photo retakes & median depth recalculation at key battery checkpoints or whenever surface prediction becomes uncertain.
   - Includes `<= 3%` critical solid-perch search and `<= 1%` / `0.5%` terminal branch perch with IMU contact disarm.
4. **Operator HUD (`ui_hud.py`):**
   - Displays remaining battery/time, surface solidity, landing time & battery needed, and live RTH distance/time/battery margin (both OpenCV overlay and CLI readout).

## Quickstart
```bash
pip install -r requirements.txt
pytest -v
python demo_runner.py
```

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
