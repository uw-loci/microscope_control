# Hardware Device Properties Guide

## Overview

Micro-Manager exposes hardware capabilities through **device properties** -- named key-value pairs on each loaded device. Understanding what properties exist and their allowed values is essential for:

- Setting stage speed, camera exposure, gain, ROI
- Querying hardware state (position, busy, temperature)
- Debugging when a property name doesn't match expectations
- Developing new features that interact with hardware

## Dumping Device Properties

Use the included tool to export all device properties from a running Micro-Manager instance:

```bash
# From the microscope_control venv, with Micro-Manager running:
python tools/dump_device_properties.py

# Or specify an output path:
python tools/dump_device_properties.py --output mm_device_properties_PPM.txt
```

The output includes:
- Device summary (name, type, library)
- Every property on every device with current value, read/write status, and allowed values

### When to run this

- **After initial hardware setup** -- commit the output to `microscope_configurations/` as a reference
- **After MM or adapter updates** -- compare before/after to detect property changes
- **When debugging property access** -- find the exact property name for stage speed, camera mode, etc.
- **For remote developers** -- share the full hardware picture without physical microscope access

### Where to save the output

Commit dump files to `microscope_configurations/` with descriptive names:
```
microscope_configurations/
  mm_device_properties_PPM.txt      # PPM upright scope
  mm_device_properties_OWS3.txt     # OWS3 inverted scope
```

## Common Property Patterns

### Stage Speed (Prior ProScan)

The Prior ProScan controller exposes speed as a percentage (1-100) of maximum velocity:

| Device | Property | Range | Notes |
|--------|----------|-------|-------|
| ZStage | MaxSpeed | 1-100 | Z axis speed. "1" = slowest (~11.5 um/s) |
| XYStage | MaxSpeed | 1-100 | XY speed. "100" = full speed (~20 mm/s) |

**Important:** The property name and device name vary by MM adapter version. Always check the dump file for your specific configuration rather than hardcoding names.

### XY Motion Profile (Speed/Acceleration Capping and Origin-Change Detection)

A Prior ProScan controller has no absolute reference and nothing to home to, so a controller that restarts resumes with position 0,0 wherever it is standing. Every coordinate afterwards is silently offset: the holder calibration and the per-slide alignments are expressed in the old frame, and so are the stage coordinates recorded alongside data already acquired.

This was built after a 4-slide PPM run (2026-10-02) in which the first slide, acquired seconds after its alignment was measured, was correct, and the three acquired 9, 12 and 30 hours later were progressively offset in Y -- the last badly enough to image the slide label. The alignments themselves had been verified to within 20 um at setup and were reloaded unchanged, no software re-zeroes the stage, no move left the configured limits, and no serial fault was logged. A controller restart is the **suspected** mechanism and the full-rate slot traverse the **suspected** trigger; neither has been measured, which is part of why these checks report rather than correct.

The XY motion profile feature provides two protections:

1. **Speed/Acceleration Capping**: Limits the stage driver properties (e.g., `MaxSpeed`, `Acceleration`) to safer values for the entire session.
2. **Origin-Change Detection**: Monitors for controller restarts by checking if motion profile properties revert to their defaults, and detects coordinate drift via cross-time comparison (last commanded position vs. current reported position).

#### Configuration

Add a `stage.xy_motion` block to your microscope YAML configuration:

```yaml
stage:
  xy_motion:
    properties:
      MaxSpeed: "50"           # Reduce from default 100 to 50%
      Acceleration: "50"       # Reduce from default 100 to 50%
    verify_after_move_um: 5000  # Read profile back only on long moves (>5mm)
    drift_tolerance_um: 100     # Allow up to 100 um before flagging as suspect
```

**Configuration keys:**

- **`properties`** (dict, required): A mapping of MM device property names to the values you want to hold for the entire session. Property names differ by adapter; use the `dump_device_properties.py` tool to discover them. Common examples on Prior adapter: `MaxSpeed`, `Acceleration`. The feature applies these values once at first move, then verifies they hold steady.
  
- **`verify_after_move_um`** (float, optional, default=5000): Only read profile properties back after moves longer than this distance. Short tile-step moves (tens of thousands per slide) do not need verification; a controller restart becomes visible on the first long move after it occurs. Set to 0 to verify every move (costs a serial round trip per tile).

- **`drift_tolerance_um`** (float, optional, default=100): Maximum distance (in micrometers) the reported position may sit from the last commanded position before it counts as evidence of a stage origin change. A Prior step is 1 um and the controller reports whole steps, so single-micron variations are measurement granularity; 100 um is over a third of a 20x field and cannot be measurement noise. Set to 0 to flag any disagreement.

#### When Origin-Change Detection Triggers

The origin-change detection has two independent sensors:

1. **Profile Readback** (always armed): After moves longer than `verify_after_move_um`, the stage reads back the motion profile properties and checks if they still hold their set values. If any property reverts to the adapter's default (e.g., `MaxSpeed` back to 100), the controller has restarted and the stage sets `xy_frame_suspect` with an error message.

2. **Drift Check** (armed during acquisition only): When `set_frame_check_armed(True)` is called (which the acquisition workflow does for the duration of a run), the stage also compares the position it reads before each move against the position it last commanded. If the disagreement exceeds `drift_tolerance_um` and nothing moved in between, either the stage drifted on its own or its 0,0 moved underneath it. The stage sets `xy_frame_suspect` with an error message.

Between acquisitions (during setup), the drift check is disarmed so a joystick nudge does not report as an origin change. The acquisition also disarms it while a dialog waits on the operator (manual focus, hardware-error recovery, the saturation decision), because the manual focus dialog invites them to find tissue with the joystick. The profile readback is always active.

Arming takes the stage's current position as the last commanded one, so a move made by hand while the check was disarmed is not compared against a position from before it. Arming also reads the motion profile back once, whatever the distance of the next move, so a controller that restarted while the check was disarmed is still caught.

#### Acquiring with Origin-Change Detection

When `xy_frame_suspect` is non-None, the coordinate frame is no longer trustworthy and the acquisition should stop immediately. Every coordinate in use describes a place the sample no longer is. The frame does not heal on its own; it must be re-established at the calibration fiducial and the server restarted.

`microscope_command_server` already does this in `acquisition/frame_guard.py`; the shape is:

```python
stage = hardware.stage  # PycromanagerStage instance
stage.set_frame_check_armed(True)  # Arm the drift check
stage.ensure_xy_motion_profile()   # Apply the profile at start

try:
    # Check once per TILE, not once per region: on the run above, slot 3 was
    # still finding tissue thirty seconds before slot 4 came up blank, so a
    # per-region check would have passed both.
    for tile in tiles:
        if stage.xy_frame_suspect:
            raise RuntimeError(f"Stage origin is no longer trustworthy. {stage.xy_frame_suspect}")
        # ... acquire tile ...
finally:
    stage.set_frame_check_armed(False)  # Disarm when done
```

#### Disabling XY Motion Profile

To disable the feature entirely, omit the `stage.xy_motion` block from your YAML configuration. The stage will then:
- Run at the adapter's default speed/acceleration (typically very high)
- Not perform any origin-change detection
- Not set `xy_frame_suspect`

#### Troubleshooting

**"Could not read the XY position before a move"** (debug log):
- The stage position could not be read before a move. Drift detection is skipped for that move, but profile readback may still catch a restart later.

**"Could not resolve the XY stage device"** (debug log):
- The MM core could not resolve the XY stage device name. Motion continues, but the profile is not applied and origin-change detection is disabled.

**"Could not set XYStage.MaxSpeed=50"** (warning log):
- A property the configuration requested could not be written. The stage runs at the adapter's default for that property. This is not fatal; check the dump file to confirm the property exists and the value is allowed.

### Camera Properties

| Device | Property | Example Values | Notes |
|--------|----------|---------------|-------|
| JAICamera | Exposure | 0.1-1000 ms | Per-channel on 3-CCD; see Contamination Window below |
| JAICamera | WhiteBalance | Off, Once, Continuous | Must be Off during calibrated acquisition |
| JAICamera | FrameRateHz | 1-38 | Affects streaming capture rate |
| JAICamera | PixelFormat | BGR8, BGR12, etc. | Selects color depth; used for PPM high-bit mode |
| QCamera | Exposure | 0.01-10000 ms | Teledyne MicroPublisher 6 |

### JAI Contamination Window (Continuous-Mode Exposure Bug)

The JAI AP-3200T-USB camera exhibits a hardware bug in continuous/streaming mode: when per-channel (individual) exposures are active and the **blue channel falls between 4.0 and 5.6 ms**, captured frames contain a stale-content band (the "contamination bar") at the bottom. This affects **live preview and continuous sampling** (e.g., streaming autofocus) but **NOT snap-mode acquisition**.

**Workaround:**

For any code path using individual per-channel exposures in continuous mode (live preview, streaming AF, rapid continuous sampling), snap the blue exposure out of the (4.0, 5.6) ms window before applying settings:

```python
from microscope_control.hardware.camera.jai_camera import JAICamera

# Before applying per-channel exposures in continuous mode:
r_safe, g_safe, b_safe, was_snapped = JAICamera.snap_exposures_out_of_trigger_window(
    red=12.0, green=15.0, blue=4.5  # If blue in (4.0, 5.6), it snaps to 4.0 or 5.6
)
# blue 4.5 snaps to the nearer edge 4.0 (scale 4.0/4.5 = 0.889); R and G scale by
# the same factor to preserve the WB ratio:
# Returns: (10.667, 13.333, 4.0, True)

if was_snapped:
    logger.warning("Blue exposure snapped out of contamination window")
    # Apply r_safe, g_safe, b_safe instead of the originals
```

**Key points:**
- **Snap-mode acquisition is unaffected** -- do not snap in snap-mode paths (they need exact exposures)
- **Live/continuous paths must snap** -- snapping is required only for continuous-mode individual exposures
- **WB ratio preserved** -- R and G are rescaled by the same factor, so R/B and G/B ratios remain constant; only absolute intensity shifts slightly
- **Reference:** `claude-reports/2026-05-06_jai-contamination-bar-*.md`, `claude-reports/archive/2026-07/2026-07-24_jai-live-exposure-snap-gap.md`

### Bayer Debayering Configuration

Some cameras (e.g., Teledyne MicroPublisher 6) deliver raw Bayer-mosaic sensor data and require debayering to produce RGB images. Debayering is controlled **entirely by detector configuration** — the camera device name is no longer used to decide whether debayering occurs.

To enable debayering, add one or both of these keys to the detector configuration:

```yaml
detectors:
  MicroPublisher6_Detector:
    device: QCamera                  # MM device name (used to read/write properties)
    requires_debayering: true        # Explicit flag (takes precedence)
    bayer_pattern: GRBG              # Mosaic order (required if debayering is enabled)
    bit_depth: 14                    # Sensor bit depth (required if debayering is enabled)
    raw_mode:                        # Optional: toggle raw-mode property before snap
      property: Color                # MM property name to set
      raw_value: 'OFF'               # Value for raw Bayer mode (before snap)
      normal_value: 'ON'             # Value for normal mode (after debayering)
```

**Configuration keys:**

- **`requires_debayering`** (optional boolean): Explicitly declare that this detector needs debayering. Overrides any other setting; `false` disables debayering even if `bayer_pattern` is present.
- **`bayer_pattern`** (string, required if debayering enabled): The Bayer mosaic order. Common values: `GRBG`, `RGGB`, `BGGR`, `GBRG`. **Cannot be guessed.**
- **`bit_depth`** (integer, required if debayering enabled): The sensor's native bit depth (e.g., 8, 10, 12, 14). Used to scale pixel values correctly during debayering. **Cannot be guessed.**
- **`raw_mode`** (optional dict): If the camera debayers in firmware by default, configure it to return raw data before snap:
  - `property`: Micro-Manager property name
  - `raw_value`: Property value for raw-Bayer mode (set before snap)
  - `normal_value`: Property value for normal mode (set after debayering)

**Default behavior (when keys absent):**
- No debayering occurs — correct for JAI 3-CCD prism, Hamamatsu, and laser-scanning detectors
- `raw_mode` is a no-op if not configured

**Errors (configuration incomplete):**
- If `requires_debayering: true` or `bayer_pattern` is set but `bayer_pattern` or `bit_depth` is missing, debayering will raise an error on the first snap with the missing key name
- Logged at initialization for early detection

**How to discover your camera's Bayer pattern and bit depth:**

1. Consult your camera's datasheet or Micro-Manager configuration
2. Run the device properties dump to confirm the current sensor mode:
   ```bash
   python tools/dump_device_properties.py --output mm_device_properties.txt
   ```
3. For raw-mode configuration, look for properties that switch between "raw" and "processed" or "color" modes

### JAI High-Bit-Depth PixelFormat Configuration (PPM)

The JAI 3-CCD camera delivers 8-bit RGB by default. For PPM (polarized light microscopy), the birefringence is computed from a normalized difference of angle images. Computing from higher-bit inputs (e.g., 12-bit) sharply reduces quantization noise in dark regions (crossed-polarizer angles).

To enable high-bit-depth capture, add a `high_bit_depth` block to the JAI detector entry in your microscope YAML configuration:

```yaml
detectors:
  LOCI_DETECTOR_JAI_001:
    # ... existing camera configuration ...
    high_bit_depth:
      property: PixelFormat           # MM device property name (discover via dump tool)
      high_value: BGR12               # Value to select high-bit format
      low_value: BGR8                 # Optional; if omitted, captured from HW when mode entered
      device: JAICamera               # Optional; defaults to the camera device name
      bit_depth: 12                   # Optional; real sensor bits, for logging/reference
```

**How to discover your camera's PixelFormat property values:**

1. Run the device properties dump tool:
   ```bash
   python tools/dump_device_properties.py --output mm_device_properties.txt
   ```

2. Search the output for `JAICamera` and look for any property containing "Pixel" or "Format"
   - Common examples: `PixelFormat`, `BitDepth`, `Color Depth`
   - Note the exact property name and all allowed values

3. Identify the 8-bit and higher-bit values (e.g., `BGR8` for 8-bit, `BGR12` for 12-bit)

4. Add them to the YAML block as shown above

**Behavior:**
- When high-bit mode is enabled, the camera's PixelFormat property is switched to the high-value
- Subsequent image captures return uint16 frames instead of uint8
- When high-bit mode is disabled, the previous format is restored (or falls back to `low_value` if the original format could not be captured)
- If the configuration is absent or incomplete, high-bit mode is a no-op and the camera stays at its current format
- The feature is safe to configure but inactive until explicitly triggered by acquisition workflows

### Two Cameras in One Microscope Config (`per_detector`)

A microscope with two cameras keeps one config file. Values that depend on the camera go in a `per_detector` mapping beside the shared value, keyed by detector ID:

```yaml
reconstruction:
  black_level: 51
  per_detector:
    LCPS_DETECTOR_FLIR_ORYX_001: {black_level: 99}
    LCPS_DETECTOR_HAMAMATSU_FLASH_001: {black_level: 51}
```

- **Merge rules:** when the active camera is `LCPS_DETECTOR_FLIR_ORYX_001`, its entry is merged into the parent mapping wherever a `per_detector` key appears. Scalars are replaced, nested mappings are merged key by key, and `device_properties` lists are merged by `(device, property)`: a matching entry is replaced in place and a new one is appended. Each channel in a list uses its own `per_detector` entry.
- **Which camera is active:** the server sets the active camera from Micro-Manager on `CONFIG`, and when the server itself switches camera for a profile (`set_active_camera`). A camera changed in Micro-Manager directly is picked up at the next `CONFIG`. Config loads after that point use its values. Settings already in memory keep the previous camera's values until the next load.
- **Acquisition profiles:** the profile for a modality and objective is chosen for the active camera. Each profile's `detector` field names its camera, and a profile with no `detector` field fits every camera. If a profile picked by name belongs to the other camera, the same modality and objective on the active camera is used instead.
- **Camera not loaded:** if a profile's camera cannot be selected in Micro-Manager (for example, the other port of a two-camera stand runs its own Micro-Manager config), the mode setup logs a warning and continues with the active camera.

### Motorized Objective Change (`hardware/objective_change.py`)

`PycromanagerHardware.swap_objective(target_objective)` retracts the objective away from the sample, turns the turret, and returns Z to focus. It replaces the old `objective_swap_sequences` config, which is no longer read. The change reads these keys from the scope YAML; the retract keys (`stage.z_stage`, `retract_sign`, `objective_change_z_um`) are needed for Z to move, and a missing one makes the change ask a person to confirm instead (see below):

```yaml
obj_slider: [Nosepiece, Label]          # turret device and property
stage:
  z_stage: ZDrive
  focus:
    retract_sign: negative              # Z direction that moves the objective away from the sample
    objective_change_z_um: <measured>   # Z to retract to before the turret turns
    objective_change_z_tolerance_um: <measured>  # optional: how far short the drive may read back
  limits:
    z_um: {low: 0, high: 2800}          # every Z the change commands lies inside
hardware:
  objectives:
    - id: 0.75NA_AIR_20x
      turret_label: "<label>"           # turret position holding this objective
      immersion: air                    # air, water or oil
      focus_offset_um: <measured>       # optional parfocal offset
```

- **Missing or invalid keys refuse the change before anything moves**: `obj_slider`, the target objective, its `turret_label` and its `immersion`. The message names each one.
- **No usable safe retract** (`stage.focus.objective_change_z_um` missing or outside `stage.limits.z_um`, or no `stage.z_stage` or `retract_sign`): nothing moves until a person confirms. With `pause_for_medium=True` the result has status `confirm_needed`, the reasons in `retract_problems` and the Z read without moving; calling again with `clearance_confirmed=True` (the person has moved the focus by hand, away from the sample, so every objective clears the slide; the message says which way that is in Z from `stage.focus.retract_sign`, for example "On this microscope, a lower Z moves the objective away from the sample.", or that the direction is not configured, and the result carries `retract_sign`) turns the turret and never commands Z, so no focus offsets are applied and the user refocuses. Without `pause_for_medium` (a script) the change is refused, naming the missing key. When an immersion change is due too, the same `confirm_needed` result says so, and both `clearance_confirmed` and `medium_confirmed` are needed. Measure `objective_change_z_um` and the focus offsets on the rig and record them in the scope YAML; the change does not guess them.
- **Micro-Manager presets:** `change_objective_by_preset(group, preset, objective)` runs the same sequence with the preset in place of the turret move (the command server uses it when an objective's preset turns the turret).
- **Preview:** `preview_objective_change(target_objective, group=None, preset=None)` moves nothing. It returns status `confirm_needed` with a message saying whether Z would retract (and to what Z), whether the turret would turn to the target, and any immersion change to make first, so a person can confirm before the real change runs. For a change by turret label, when the turret already shows the target, the status is `already_in_place`, as for a real change.
- **Sequence:** the turret position is read and the target label is checked against the allowed values. Z is retracted (unless it is already at or beyond the retract Z) and read back: the turret turns only when Z reads at or beyond the retract Z on the retract side, exactly, or within the optional `stage.focus.objective_change_z_tolerance_um` (no default; measured from the drive's own readback at the rig, small against the clearance left at the retract Z; an invalid or negative value is reported in the message and Z is compared exactly); a Z that stops short, by more than that, or cannot be read raises `ObjectiveChangeFailed` with the Z read and the turret not turned, also for a preset and for the confirmed call after a medium pause. Then the turret turns, and the new label is read back. Z then returns to (Z before the change) + (target offset - previous offset), but only when both objectives have a `focus_offset_um` and that Z lies inside `stage.limits.z_um`. Otherwise Z stays retracted and the result says to refocus.
- **Already in place:** when the turret already shows the target, nothing moves and the result status is `already_in_place`.
- **Immersion changes:** a change between immersions (or from a turret position that holds no configured objective) is refused unless a person has added or cleaned the medium. Pass `pause_for_medium=True` to stop after the retract with status `medium_needed`, then call again with `medium_confirmed=True` to turn the turret; the Z from before the first call is kept for the return move.
- **Failures:** if the turret or Z move fails after something has moved, the error (`ObjectiveChangeFailed`) states whether Z is retracted and where the turret reads. A failed return move goes back to the retract Z.
- After a completed change (not while waiting for a confirmation) the scope's `objective_in_use` (top level and under `microscope`) is set to the new objective.
- **Profile after a completed change** (status `changed` only, never `already_in_place`, `medium_needed`, `confirm_needed` or a failure): the profile for the modality of the active profile (`_active_profile`, the last one applied), the new objective and the active camera (`resolve_profile_key`) is applied with `apply_mode_setup(key, move_stage=False, turret=obj_slider)`. That sets the lamp, the light path presets and the camera, keeps the PMT and shutter protection step, never moves Z or F (`mode_positions` are skipped), and does not send a preset whose Micro-Manager settings would change the turret (or cannot be read); those are listed in the result. With no active profile, or none configured for that combination, nothing is applied and the lamp stays as it was. The result carries `profile_applied` (the key, or null) and `profile_message`; a profile that fails leaves the change done and says why.
- `apply_mode_setup` returns `{profile, skipped_presets, stage_moved}`; called with its defaults (every acquisition start) it behaves as before.

### Hardware Health (`hardware/health.py`)

`hardware/health.py` records which part of the microscope is not answering, for the command server's `HWSTAT` reply. It probes nothing: it learns only from calls that happen anyway. `PycromanagerCamera` records each snap as a success or failure of `camera`, and a failure that looks like a Micro-Manager bridge timeout (`is_bridge_timeout`: timeout or ZMQ errors) also counts against `micromanager`; the stage position cache does the same for bridge timeouts on its reads. A part is failing from its first failure after a success until its next success, with the time of that first failure (`since`), the count and the last message. `health.snapshot(stage_cache)` returns all three parts as plain dicts; the stage part comes from the stage cache's own `down_status()` (failing after 3 failed reads in a row) and carries `known: false` when there is no stage cache. The module-level `health` object is the one tracker the server and the hardware classes share.

### Exposure Read-Back (`PycromanagerCamera.set_exposure`)

`PycromanagerCamera.set_exposure` sets the exposure, waits for the device, reads the exposure back
with `core.get_exposure()` and raises `CameraExposureError` (`hardware/camera/base.py`) when the
two differ by more than 5% of the request or 0.05 ms, whichever is larger. The tolerance covers a
sensor's own steps (141.5 ms reads back as 141.508 on a Hamamatsu Flash4); it does not cover a
camera that ignores or clamps the request. The failure is also recorded against `camera` in
`hardware/health.py`. An exposure that cannot be read back, or is not a number, is logged and
accepted. `JAICamera` and the laser-scanning camera set exposure their own way and are not
checked. A Micro-Manager device error (`Error in device "..."`) inside a focus sweep is logged at
ERROR, so the command server's error feed carries it to QPSC; other sweep-step failures stay
warnings.

### How Properties Are Used in QPSC

| Feature | Device | Property | Code Location |
|---------|--------|----------|---------------|
| Streaming AF Z speed | ZStage | MaxSpeed | `streaming_focus.py` |
| Rapid scan XY speed | XYStage | MaxSpeed | `rapid_scan.py` |
| Live viewer exposure | Camera | Exposure | `handlers/camera.py` |
| Camera ROI (AF crop) | Camera | various | `streaming_focus.py` |

## Troubleshooting

### "No speed property found"

The property search iterates candidates: MaxSpeed, Velocity, Speed, MaxVelocity. If none match:
1. Run the dump tool to see the actual property names
2. Check if the property is on a different device (e.g., controller hub vs. stage)
3. The Pycromanager ZMQ bridge returns Java StrVector objects -- `list()` may not convert them to Python strings for comparison

### Property exists but set_property fails

- Check if the property is read-only (marked `[RO]` in the dump)
- Check if the value is within allowed values (listed in the dump)
- Some properties require the device to be in a specific state (e.g., not during acquisition)
