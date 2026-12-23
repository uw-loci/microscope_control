"""White balance scales its target and saturation limit by the camera's real full scale.

CalibrationConfig carried bit_depth = 8 and no caller ever set it, so a calibration on
frames wider than 8 bits compared 16-bit channel means with a 0-255 target. The depth now
comes from the camera when the calibration starts; when it cannot be determined the
calibration stops and says so. It never assumes 8.
"""

import dataclasses
import inspect
import types

import numpy as np
import pytest
from microscope_imageprocessing import saturation

from microscope_control.jai.calibration import CalibrationConfig, JAIWhiteBalanceCalibrator


@pytest.fixture(autouse=True)
def clean_reference():
    saturation.clear_saturation_reference()
    yield
    saturation.clear_saturation_reference()


def calibrator(frame, core_bits=None, rescales=False):
    def bit_depth():
        if core_bits is None:
            raise RuntimeError("not reported")
        return core_bits

    made = JAIWhiteBalanceCalibrator.__new__(JAIWhiteBalanceCalibrator)
    made.hardware = types.SimpleNamespace(
        snap_image=lambda: (frame, {}),
        core=types.SimpleNamespace(get_image_bit_depth=bit_depth),
        camera=types.SimpleNamespace(delivers_full_16_bit=lambda: rescales),
    )
    return made


def rgb(dtype):
    return np.zeros((4, 4, 3), dtype)


def test_the_config_no_longer_carries_a_bit_depth():
    assert "bit_depth" not in {f.name for f in dataclasses.fields(CalibrationConfig)}
    assert "bit_depth" not in inspect.getsource(JAIWhiteBalanceCalibrator.calibrate)


def test_8_bit_frames_are_255_whatever_the_camera_reports():
    assert calibrator(rgb(np.uint8), core_bits=None)._frame_full_scale() == 255.0


def test_12_bit_frames_in_16_bit_pixels_are_4095():
    assert calibrator(rgb(np.uint16), core_bits=12)._frame_full_scale() == 4095.0


def test_the_smaller_of_the_core_depth_and_the_recorded_pixel_format_is_used():
    # Micro-Manager can report 16 for a 12-bit packed format; the server records 12.
    saturation.set_saturation_reference(significant_bits=12)
    assert calibrator(rgb(np.uint16), core_bits=16)._frame_full_scale() == 4095.0


def test_frames_rescaled_to_16_bit_are_65535():
    assert calibrator(rgb(np.uint16), core_bits=14, rescales=True)._frame_full_scale() == 65535.0


def test_an_unknown_depth_stops_the_calibration_and_says_so():
    with pytest.raises(RuntimeError, match="bit depth"):
        calibrator(rgb(np.uint16), core_bits=None)._frame_full_scale()


def test_the_target_and_the_saturation_limit_are_scaled_from_the_8_bit_scale():
    from microscope_control.jai.calibration import scale_from_8_bit

    assert scale_from_8_bit(180.0, 255.0) == 180.0
    assert scale_from_8_bit(180.0, 4095.0) == pytest.approx(180.0 * 4095 / 255)
    assert scale_from_8_bit(250.0, 65535.0) == pytest.approx(250.0 * 257)
