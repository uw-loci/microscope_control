"""Autofocus scoring skips a clipped channel on a camera with fewer bits than its pixels.

The channel choice ruled a channel out when its mean reached 64000 "for uint16". On a
12-bit camera in 16-bit pixels a clipped channel has a mean of 4095, so it was chosen and
the focus score was computed on a flat, clipped image.
"""

import logging

import numpy as np
import pytest
from microscope_imageprocessing import saturation

from microscope_control.hardware.pycromanager import PycromanagerHardware

H = W = 64


def frame_12_bit():
    rng = np.random.default_rng(3)
    frame = np.zeros((H, W, 4), np.uint16)
    frame[..., 0] = 4095  # first channel clipped
    frame[..., 1] = rng.integers(900, 1100, (H, W))
    frame[..., 2] = rng.integers(400, 600, (H, W))
    return frame


def score(frame):
    hardware = PycromanagerHardware.__new__(PycromanagerHardware)
    return hardware._score_single_metric(frame.reshape(-1), W, H, 4, H // 2, W // 2)


@pytest.fixture(autouse=True)
def clean_reference():
    saturation.clear_saturation_reference()
    yield
    saturation.clear_saturation_reference()


def test_a_clipped_channel_of_a_12_bit_camera_is_not_scored():
    saturation.set_saturation_reference(significant_bits=12, autofocus_channel_fraction=0.96)
    _, channel_mean = score(frame_12_bit())
    assert 900 <= channel_mean <= 1100, channel_mean


def test_8_bit_frames_use_the_configured_fraction_of_255():
    saturation.set_saturation_reference(autofocus_channel_fraction=0.96)
    frame = np.zeros((H, W, 4), np.uint8)
    frame[..., 0] = 250
    frame[..., 1] = 120
    _, channel_mean = score(frame)
    assert channel_mean == 120


def test_with_no_reference_no_channel_is_ruled_out_and_it_is_said_once(caplog):
    with caplog.at_level(logging.WARNING):
        _, first = score(frame_12_bit())
        score(frame_12_bit())
    assert first == 4095
    assert len([r for r in caplog.records if "skipped" in r.getMessage()]) == 1


def _noise_stats(frames):
    from microscope_control.jai.noise_characterization import JAINoiseCharacterization

    return JAINoiseCharacterization.__new__(JAINoiseCharacterization)._analyze_frames(frames)


def test_noise_characterization_counts_clipped_12_bit_pixels():
    saturation.set_saturation_reference(significant_bits=12, near_full_scale_fraction=0.98)
    frames = [np.full((8, 8, 3), 4095, np.uint16) for _ in range(3)]
    assert _noise_stats(frames)["saturation_pct"] == 100.0


def test_noise_characterization_reports_unknown_saturation_as_not_a_number():
    frames = [np.full((8, 8, 3), 4095, np.uint16) for _ in range(3)]
    assert np.isnan(_noise_stats(frames)["saturation_pct"])


def test_a_debayering_camera_says_its_frames_fill_16_bits():
    from microscope_control.hardware.camera.base import Camera
    from microscope_control.hardware.camera.pycromanager_camera import PycromanagerCamera

    assert Camera.delivers_full_16_bit(object()) is False
    camera = PycromanagerCamera.__new__(PycromanagerCamera)
    camera._detector_config = {"requires_debayering": True}
    camera._bayer_pattern = "GRBG"
    assert camera.delivers_full_16_bit() is True
    camera._detector_config = {}
    camera._bayer_pattern = None
    assert camera.delivers_full_16_bit() is False
