"""Autofocus and the drift check stay inside a caller's Z band (``z_bounds``).

The band is the acquisition's sanity range around the slide's predicted focus. Every
Z the search images must lie inside it (and inside the stage limits); a score still
rising into a band edge is reported as ``at_bound`` instead of chased past it.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from microscope_control.hardware.base import Position
from microscope_control.hardware.pycromanager import PycromanagerHardware
from tests.test_autofocus_drift_runaway import _make_hardware

PPM_STAGE = {"low": -350.0, "high": 400.0}


def _gauss(focus, sigma=8.0):
    """Focus curve: a Gaussian peak at ``focus`` on a flat floor."""
    return lambda z: 1000.0 * np.exp(-0.5 * ((z - focus) / sigma) ** 2) + 10.0


def _strict_hardware(score_fn, start_z, z_limits=PPM_STAGE):
    """Dense-autofocus fake whose moves raise outside the stage limits, like the real stage.

    Returns (hardware, snapped Z list, moved Z list).
    """
    hw = PycromanagerHardware.__new__(PycromanagerHardware)
    hw.settings = {"stage": {"limits": {"z_um": dict(z_limits)}}}
    z_holder = {"z": float(start_z)}
    snapped, moved = [], []
    hw._active_detector_id = "fake"
    hw._camera_registry = {
        "fake": SimpleNamespace(stop_if_streaming=lambda: None, extract_green_channel=lambda i: i)
    }
    hw.get_current_position = lambda: Position(0.0, 0.0, z_holder["z"])

    def _move(pos):
        if pos.z is None:
            return
        if not (z_limits["low"] <= pos.z <= z_limits["high"]):
            raise ValueError(f"Position out of range: {pos}")
        moved.append(float(pos.z))
        z_holder["z"] = float(pos.z)

    def _snap():
        snapped.append(z_holder["z"])
        return np.full((8, 8), float(score_fn(z_holder["z"]))), {}

    hw.move_to_position = _move
    hw.snap_image = _snap
    return hw, snapped, moved


def _af(hw, **kwargs):
    args = {
        "n_steps": 41,
        "search_range": 40.0,
        "score_metric": lambda img: float(np.mean(img)),
        "move_stage_to_estimate": True,
        "edge_retries": 3,
    }
    args.update(kwargs)
    return hw.autofocus(**args)


# ---------------------------------------------------------------------------
# First window
# ---------------------------------------------------------------------------


def test_first_window_outside_the_band_moves_inside_it():
    # 2026-12-16 04:20: a start Z of -330.9 asked the stage for -350.9 and the run died.
    hw, snapped, _ = _strict_hardware(_gauss(150.0), start_z=-330.9)
    result = _af(hw, z_bounds=(100.0, 200.0), edge_retries=0)
    assert snapped, "nothing was imaged"
    assert min(snapped) >= 100.0 - 1e-9 and max(snapped) <= 200.0 + 1e-9
    assert result is not None


def test_first_window_near_a_bound_shifts_inside():
    hw, snapped, _ = _strict_hardware(_gauss(150.0), start_z=145.0)
    _af(hw, z_bounds=(140.0, 300.0), edge_retries=0)
    assert min(snapped) == pytest.approx(140.0)
    assert max(snapped) == pytest.approx(180.0)


def test_first_window_shrinks_to_a_narrow_band():
    hw, snapped, _ = _strict_hardware(_gauss(150.0), start_z=150.0)
    _af(hw, z_bounds=(140.0, 160.0), edge_retries=0)
    assert min(snapped) >= 140.0 - 1e-9 and max(snapped) <= 160.0 + 1e-9


def test_without_bounds_the_first_window_is_centered_on_the_start_as_before():
    hw, snapped, _ = _strict_hardware(_gauss(150.0), start_z=150.0)
    _af(hw, edge_retries=0)
    assert snapped[0] == pytest.approx(130.0)
    assert snapped[-1] == pytest.approx(170.0)


def test_without_bounds_a_window_past_the_stage_still_raises_as_before():
    hw, _, _ = _strict_hardware(_gauss(150.0), start_z=-330.9)
    with pytest.raises(ValueError):
        _af(hw, edge_retries=0)


# ---------------------------------------------------------------------------
# Bounds too narrow
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bounds", [(150.0, 151.0), (500.0, 600.0), (200.0, 100.0)])
def test_bounds_too_narrow_fail_without_moving(bounds):
    hw, snapped, moved = _strict_hardware(_gauss(150.0), start_z=150.0)
    result = _af(hw, z_bounds=bounds)
    assert isinstance(result, dict)
    assert result["success"] is False
    assert result["at_bound"] is None
    assert result["original_z"] == 150.0
    assert snapped == [] and moved == []


# ---------------------------------------------------------------------------
# Edge retries and at_bound
# ---------------------------------------------------------------------------


def test_edge_retry_is_clamped_into_the_band_and_reports_the_low_bound():
    # Focus at 40, far below the band: the score rises into the low edge every time.
    hw, snapped, _ = _strict_hardware(_gauss(40.0, sigma=30.0), start_z=150.0)
    result = _af(hw, z_bounds=(110.0, 300.0))
    assert min(snapped) >= 110.0 - 1e-9
    assert len(snapped) > 41, "the retry toward the low bound never ran"
    assert isinstance(result, dict)
    assert result["at_bound"] == "low"


def test_score_rising_into_the_high_bound_reports_high():
    hw, snapped, _ = _strict_hardware(_gauss(260.0, sigma=30.0), start_z=150.0)
    result = _af(hw, z_bounds=(100.0, 190.0))
    assert max(snapped) <= 190.0 + 1e-9
    assert isinstance(result, dict)
    assert result["at_bound"] == "high"


def test_focus_inside_the_band_after_a_retry_succeeds():
    hw, snapped, _ = _strict_hardware(_gauss(115.0), start_z=150.0)
    result = _af(hw, z_bounds=(90.0, 300.0))
    assert isinstance(result, float)
    assert abs(result - 115.0) < 2.0
    assert min(snapped) >= 90.0 - 1e-9


def test_failure_away_from_a_bound_reports_no_bound():
    flat = lambda z: 100.0 + 0.01 * np.sin(z * 37.0)  # noqa: E731
    for bounds in (None, (0.0, 300.0)):
        hw, _, _ = _strict_hardware(flat, start_z=150.0)
        result = _af(hw, z_bounds=bounds, edge_retries=0)
        assert isinstance(result, dict)
        assert "at_bound" in result
        assert result["at_bound"] is None


def test_failure_at_the_stage_edge_without_bounds_reports_no_bound():
    hw, _, _ = _strict_hardware(_gauss(40.0, sigma=30.0), start_z=150.0)
    result = _af(hw, edge_retries=0)
    assert isinstance(result, dict)
    assert result["at_bound"] is None


# ---------------------------------------------------------------------------
# No unsampled gap between the covered band and a retry window
# ---------------------------------------------------------------------------


def _junction(snapped, n_first):
    """Distance from the first window's low edge to the nearest retry sample below it,
    and the retry's own sample spacing."""
    first, retry = snapped[:n_first], sorted(snapped[n_first:])
    below = [z for z in retry if z < min(first)]
    gap = min(first) - max(below)
    spacing = max(np.diff(below)) if len(below) > 1 else gap
    return gap, spacing


@pytest.mark.parametrize("bounds", [None, (100.0, 300.0)])
def test_edge_retry_leaves_no_gap_below_the_covered_band(bounds):
    # The 2026-12-16 11:03 shape: covered 125-171, then a retry imaging 59-120 left
    # 120-125 unsampled, wider than the retry's own sample spacing.
    hw, snapped, _ = _strict_hardware(_gauss(90.0, sigma=25.0), start_z=148.0)
    _af(hw, n_steps=19, search_range=46.0, edge_retries=1, edge_widen_factor=1.6, z_bounds=bounds)
    assert len(snapped) > 19, "no retry ran"
    gap, spacing = _junction(snapped, 19)
    assert gap <= spacing + 1e-6, f"unsampled gap {gap:.2f} um > retry spacing {spacing:.2f} um"
    if bounds is not None:
        assert min(snapped) >= bounds[0] - 1e-9


def test_retry_window_shifted_by_the_band_still_touches_the_covered_band():
    hw = PycromanagerHardware.__new__(PycromanagerHardware)
    hw.settings = {}
    center, rng = hw._compute_edge_retry_window(
        validation={"has_ascending": False, "has_descending": True},
        cur_center=148.0,
        cur_range=46.0,
        widen_factor=1.6,
        z_min=100.0,
        z_max=300.0,
        margin=0.0,
        covered_low=125.0,
        covered_high=171.0,
    )
    assert center is not None
    low, high = center - rng / 2.0, center + rng / 2.0
    assert low >= 100.0 - 1e-9
    assert low < 125.0 <= high


# ---------------------------------------------------------------------------
# Drift check
# ---------------------------------------------------------------------------


def _snaps(core):
    """Record the Z of every snap the drift check takes."""
    snaps = []
    inner = core.snap_image

    def _snap():
        inner()
        snaps.append(core.z)

    core.snap_image = _snap
    return snaps


def test_drift_check_window_is_shifted_inside_the_band():
    hw, core = _make_hardware(140.0, _gauss(150.0, sigma=4.0))
    snaps = _snaps(core)
    hw.autofocus_sweep_drift_check(range_um=12.0, n_steps=12, z_bounds=(145.0, 300.0))
    assert snaps and min(snaps) >= 145.0 - 1e-9


def test_drift_check_retry_is_clamped_to_the_band():
    hw, core = _make_hardware(150.0, _gauss(175.0, sigma=6.0))
    snaps = _snaps(core)
    z = hw.autofocus_sweep_drift_check(
        range_um=12.0, n_steps=12, max_total_drift_um=40.0, z_bounds=(140.0, 160.0)
    )
    assert max(snaps) <= 160.0 + 1e-9
    assert 140.0 <= z <= 160.0


def test_drift_check_band_too_narrow_holds_without_sweeping():
    hw, core = _make_hardware(150.0, _gauss(150.0))
    snaps = _snaps(core)
    outcome = {}
    z = hw.autofocus_sweep_drift_check(
        range_um=12.0, n_steps=12, z_bounds=(150.0, 151.0), outcome_out=outcome
    )
    assert z == 150.0 and snaps == []
    assert "held" in outcome


def test_drift_check_without_bounds_is_unchanged():
    hw, core = _make_hardware(150.0, _gauss(152.0, sigma=4.0))
    snaps = _snaps(core)
    hw.autofocus_sweep_drift_check(range_um=12.0, n_steps=12)
    assert snaps[0] == pytest.approx(144.0) and snaps[11] == pytest.approx(155.0)
