"""The generic camera confirms an exposure it sets, and lists binnings from a Java vector.

LC-PolScope 2026-12-04: after a device error the camera stayed at 9.99771 ms for twelve hours
while 141.5 ms was set for every image; nothing compared the two.
"""

from unittest.mock import MagicMock

import pytest

from microscope_control.hardware.camera.base import CameraExposureError
from microscope_control.hardware.camera.pycromanager_camera import PycromanagerCamera


def _camera(core):
    return PycromanagerCamera(core, None, {"device": "Cam"})


def _core(reports):
    core = MagicMock()
    core.get_exposure.return_value = reports
    return core


def test_a_camera_that_ignores_the_exposure_raises():
    with pytest.raises(CameraExposureError, match=r"9\.998 ms after being set to 141\.5 ms"):
        _camera(_core(9.99771)).set_exposure(141.5)


@pytest.mark.parametrize("asked, reports", [(141.5, 141.508), (50.0, 50.0081), (0.07, 0.1)])
def test_sensor_quantization_is_accepted(asked, reports):
    _camera(_core(reports)).set_exposure(asked)


def test_an_unreadable_or_non_numeric_exposure_does_not_raise():
    core = MagicMock()
    core.get_exposure.side_effect = RuntimeError("bridge timeout")
    _camera(core).set_exposure(141.5)
    _camera(MagicMock()).set_exposure(141.5)  # a mock core returns a mock, not a number


def test_binnings_are_read_from_a_vector_that_is_not_iterable():
    class Vector:
        def size(self):
            return 3

        def get(self, i):
            return ["1x1", "2x2", "4x4"][i]

    core = MagicMock()
    core.get_allowed_property_values.return_value = Vector()
    assert _camera(core).get_available_binnings() == [1, 2, 4]
