"""Unified-gain selection puts the camera's exposures back, and only ones it really read.

_select_optimal_unified_gain sets a test exposure to judge the light level. It used to
"restore" 50 ms on all three channels when the exposures could not be read first, which
silently changed the camera's exposure, and a failure outside its three hand-placed
restores (the gain write) skipped the restore altogether.
"""

import logging
import types

import pytest

from microscope_control.jai.calibration import JAIWhiteBalanceCalibrator

USER = {"red": 12.5, "green": 8.0, "blue": 21.0}


class FakeProps:
    def __init__(self, readable=True, gain_fails=False):
        self.readable = readable
        self.gain_fails = gain_fails
        self.exposure_writes = []

    def get_channel_exposures(self):
        if not self.readable:
            raise RuntimeError("exposure not readable")
        return dict(USER)

    def set_unified_gain(self, gain):
        if self.gain_fails:
            raise RuntimeError("gain write failed")

    def set_channel_exposures(self, red=None, green=None, blue=None, auto_enable=False):
        self.exposure_writes.append({"red": red, "green": green, "blue": blue})


def _select(props, means, mode="auto"):
    calibrator = JAIWhiteBalanceCalibrator.__new__(JAIWhiteBalanceCalibrator)
    calibrator.jai_props = props
    calibrator._capture_and_analyze = lambda: (means, {})
    config = types.SimpleNamespace(unified_gain_mode=mode, base_gain=2.0)
    return calibrator._select_optimal_unified_gain(config, target=180.0)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("microscope_control.jai.calibration.time.sleep", lambda s: None)


def test_unreadable_exposures_are_not_replaced_by_a_made_up_value(caplog):
    props = FakeProps(readable=False)
    with caplog.at_level(logging.WARNING):
        _select(props, {"red": 90.0, "green": 100.0, "blue": 80.0})
    test_write, *later = props.exposure_writes
    assert later == [], f"nothing known to restore, but the camera was written: {later}"
    assert any("could not be read" in r.getMessage() for r in caplog.records)
    assert any("not restored" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    "means", [{"red": 90.0, "green": 100.0, "blue": 80.0}, {"red": 0.0, "green": 0.0, "blue": 0.0}]
)
def test_readable_exposures_are_restored_once(means):
    props = FakeProps()
    _select(props, means)
    assert props.exposure_writes[-1] == USER
    assert props.exposure_writes.count(USER) == 1


def test_exposures_are_restored_when_the_test_capture_raises():
    props = FakeProps()
    calibrator_means = None
    calibrator = JAIWhiteBalanceCalibrator.__new__(JAIWhiteBalanceCalibrator)
    calibrator.jai_props = props

    def boom():
        raise RuntimeError("snap failed")

    calibrator._capture_and_analyze = boom
    config = types.SimpleNamespace(unified_gain_mode="auto", base_gain=2.0)
    assert calibrator._select_optimal_unified_gain(config, target=180.0) == 2.0
    assert props.exposure_writes[-1] == USER
    del calibrator_means


def test_exposures_are_restored_when_the_result_cannot_be_used():
    # A capture that returns no channel means raises outside the old hand-placed restores.
    props = FakeProps()
    with pytest.raises(ValueError):
        _select(props, {})
    assert props.exposure_writes[-1] == USER


def test_calibration_refuses_to_start_from_made_up_exposures():
    # The white balance search starts from the camera's exposures. It used to start from
    # 50 ms, written to the camera, when they could not be read.
    props = FakeProps(readable=False)
    calibrator = JAIWhiteBalanceCalibrator.__new__(JAIWhiteBalanceCalibrator)
    calibrator.jai_props = props
    with pytest.raises(RuntimeError, match="could not be read"):
        calibrator._starting_exposures()
    assert props.exposure_writes == []


def test_calibration_starts_from_the_exposures_it_read():
    calibrator = JAIWhiteBalanceCalibrator.__new__(JAIWhiteBalanceCalibrator)
    calibrator.jai_props = FakeProps()
    assert calibrator._starting_exposures() == USER


def test_calibrate_uses_the_checked_starting_exposures():
    import inspect

    source = inspect.getsource(JAIWhiteBalanceCalibrator.calibrate)
    assert "self._starting_exposures()" in source
    assert '"red": 50.0' not in source
