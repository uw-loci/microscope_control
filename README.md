# Microscope Control

Hardware control library for microscopes via Pycromanager (Micro-Manager).

> **Part of the [QPSC (QuPath Scope Control)](https://github.com/uw-loci/qupath-extension-qpsc) system.**
> For complete installation and setup instructions, see the [QPSC Installation Guide](https://github.com/uw-loci/qupath-extension-qpsc/blob/main/documentation/INSTALLATION.md).

## Features

- **Hardware Abstraction**: Platform-independent microscope control interface
- **Pycromanager Integration**: Full Micro-Manager hardware support
- **Autofocus**: Multiple autofocus algorithms and metrics
- **Stage Control**: XYZ stage positioning and movement, with XY motion profile capping and origin-change detection
- **Configuration Management**: YAML-based microscope configuration
- **JAI Camera Support**: Per-channel exposure, gain, and black level control for JAI 3-CCD prism cameras; optional high-bit-depth PixelFormat mode for PPM
- **White Balance Calibration**: Iterative per-channel calibration with automatic gain/exposure adaptation for low-light conditions
- **Hardware Health**: `hardware/health.py` tracks which part (camera, Micro-Manager bridge, stage) is failing, from snaps and stage reads that happen anyway, for the command server's `HWSTAT`; see [docs/HARDWARE_PROPERTIES_GUIDE.md](docs/HARDWARE_PROPERTIES_GUIDE.md#hardware-health-hardwarehealthpy)

## Installation

**Part of [QPSC (QuPath Scope Control)](https://github.com/uw-loci/QPSC)**

**Requirements:**
- Python 3.9 or later
- pip (Python package installer)
- Git (for `pip install git+https://...` commands)
- Micro-Manager 2.0+

⚠️ **Important**: This package depends on `microscope-imageprocessing` and requires Micro-Manager 2.0+.
See the [QPSC Installation Guide](https://github.com/uw-loci/QPSC#automated-installation-windows) for complete setup instructions.

### Quick Install (from GitHub)

**Install dependencies first:**
```bash
# 1. Install microscope-imageprocessing
pip install git+https://github.com/uw-loci/microscope_imageprocessing.git

# 2. Then install microscope-control
pip install git+https://github.com/uw-loci/microscope_control.git
```

### Development Install (editable mode)

```bash
git clone https://github.com/uw-loci/microscope_control.git
cd microscope_control
pip install -e .
```

**For automated setup**, use the [QPSC setup script](https://github.com/uw-loci/QPSC/blob/main/PPM-QuPath.ps1).

### Troubleshooting Installation

#### Problem: `ModuleNotFoundError: No module named 'microscope_control'`

**Cause:** Editable install issue with package structure.

**Solution:**

The repository has been updated to fix this issue. If you encounter this error:

1. **Update to latest version:**
   ```bash
   cd microscope_control
   git pull
   ```

2. **Verify `pyproject.toml` has the correct configuration:**
   ```toml
   [tool.hatch.build.targets.wheel]
   packages = ["."]
   ```

3. **Reinstall in editable mode:**
   ```bash
   pip install -e . --force-reinstall --no-deps
   ```

4. **Verify installation:**
   ```bash
   pip show microscope-control
   ```

#### Problem: `ModuleNotFoundError: No module named 'cv2'`

**Cause:** Missing OpenCV dependency (required by autofocus tissue detection).

**Solution:**

Install OpenCV:
```bash
pip install opencv-python
```

This dependency will be added to `pyproject.toml` requirements in a future update.

For more troubleshooting, see the [QPSC Installation Guide](https://github.com/uw-loci/QPSC#troubleshooting-python-package-installation).

## Quick Start

```python
from microscope_control import init_pycromanager, PycromanagerHardware, ConfigManager

# Initialize hardware
core, studio = init_pycromanager()
config_mgr = ConfigManager()
settings = config_mgr.get_config('config_PPM')

hardware = PycromanagerHardware(core, studio, settings)

# Move stage
from microscope_control import Position
hardware.move_to_position(Position(x=1000, y=2000, z=-3000))

# Run autofocus
from microscope_control import AutofocusUtils
af = AutofocusUtils(hardware, settings)
best_z = af.run_autofocus(current_position)
```

## Testing

This package includes two types of testing tools:

### Hardware Diagnostic Tools

Hardware characterization and calibration tools are located in the source modules:
- **`microscope_control/autofocus/test.py`** - Autofocus diagnostic testing

These tools are called from the QuPath QPSC extension GUI during microscope setup and calibration. They:
- Require live hardware connections
- Generate diagnostic plots and CSV data
- Test autofocus algorithms at current microscope position
- Validate autofocus parameter tuning

**Not intended for automated CI/CD** - these are interactive diagnostic tools.

### Record and replay at the Micro-Manager boundary

`microscope_control.trace` records every `Core` call a session makes (arguments, return
values, frames as digests) and plays the recording back as a fake core, so a session captured
once at the microscope can be rerun against changed code anywhere. How-to and format:
[docs/RECORD_AND_REPLAY.md](docs/RECORD_AND_REPLAY.md); the command server switches it on
with `--trace-dir`.

### Automated Unit Tests

Automated pytest-compatible unit tests are located in the `tests/` directory:
- **`tests/test_autofocus_score_metric.py`** - Tests for the autofocus score-metric table (`AutofocusUtils.score_metric`) and the canonical Brenner gradient
- **`tests/test_tissue_detection.py`** - Tests for empty region detection algorithms
- **`tests/test_coordinate_validation.py`** - Tests for stage safety checks
- **`tests/test_config_manager.py`** - Tests for configuration management
- **`tests/test_exposure_readback.py`** - Tests that `PycromanagerCamera.set_exposure` raises when the camera reports another exposure, accepts sensor quantization and an unreadable exposure, and that binnings are read from a Java vector that is not iterable
- **`tests/test_per_detector.py`** - Tests for `apply_detector_overlay`, which merges the active camera's `per_detector` values into a config (one config per microscope; `ConfigManager.active_detector` applies it on every load)
- **`tests/test_hardware_health.py`** - Tests for the hardware health tracker behind `HWSTAT` (failing from the first failure to the next success, bridge-timeout detection, the stage part from the stage cache)
- **`tests/test_profile_resolution.py`** - Tests for `resolve_profile_key` (the acquisition profile for a modality, objective and camera; QPSC's `resolveProfileKey` applies the same rule) and for `apply_mode_setup` continuing when a profile's camera is not loaded in Micro-Manager
- **`tests/test_objective_change.py`** - Tests for the motorized objective change (`hardware/objective_change.py`) against a fake Micro-Manager core: refusals that move nothing, retract before the turret turns, return Z by the focus offsets, immersion pauses, and failure states. Reads `config_OWS3.yml` from a sibling `microscope_configurations` checkout, or from the folder named by `QPSC_CONFIGS_DIR`, and is skipped when neither exists

These tests:
- Run without hardware (use synthetic test data)
- Can be integrated into CI/CD pipelines
- Test pure-function components (math, validation, parsing)

**Running Unit Tests:**

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run all tests
pytest

# Run specific test file
pytest tests/test_autofocus_score_metric.py

# Run with coverage report
pytest --cov=microscope_control --cov-report=html

# View coverage report
open htmlcov/index.html  # or xdg-open on Linux
```

**Test Coverage:**

Current automated tests achieve ~75-85% coverage for testable components:
- ✅ Autofocus score metrics (one table shared by the acquisition, test and benchmark paths)
- ✅ Empty region detection (5 detection methods)
- ✅ Coordinate validation (safety-critical)
- ✅ Configuration management
- ⏸️ Hardware-dependent code (requires diagnostic tools, not unit tests)

## License

MIT License - see [LICENSE](LICENSE) for details.

## AI-Assisted Development

This project was developed with assistance from [Claude](https://claude.ai) (Anthropic). Claude was used as a development tool for code generation, architecture design, debugging, and documentation throughout the project.
