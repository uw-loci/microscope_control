"""
JAI Camera Property Management for AP-3200T-USB.

This module provides type-safe access to JAI camera properties exposed through
Micro-Manager, specifically for the 3-CCD prism detector with individual
RGB channel control.

Properties Supported (from Micro-Manager PR #781):
- Per-channel exposure control (ExposureIsIndividual mode)
- Per-channel analog and digital gain
- Per-channel black level adjustment

Usage:
    from microscope_control.jai import JAICameraProperties

    props = JAICameraProperties(core)
    props.enable_individual_exposure()
    props.set_channel_exposures(red=100.0, green=120.0, blue=140.0)

Note:
    This module requires the JAI camera device adapter from Micro-Manager
    with support for individual channel control (PR #781 or later).
"""

import contextlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

logger = logging.getLogger(__name__)


@dataclass
class PropertyLimits:
    """Limits for a numeric property."""

    min_value: float
    max_value: float
    current_value: float


class JAICameraProperties:
    """
    Manages JAI AP-3200T-USB camera properties via Micro-Manager.

    This class provides type-safe access to the per-channel exposure, gain,
    and black level properties added in Micro-Manager PR #781 for JAI prism cameras.
    """

    # Device name for the JAI camera
    DEVICE_NAME = "JAICamera"

    # Property name constants - Exposure
    EXPOSURE_INDIVIDUAL = "ExposureIsIndividual"
    EXPOSURE_RED = "Exposure_Red"
    EXPOSURE_GREEN = "Exposure_Green"
    EXPOSURE_BLUE = "Exposure_Blue"

    # Property name constants - Gain
    GAIN_INDIVIDUAL = "GainIsIndividual"
    GAIN_ANALOG_RED = "Gain_AnalogRed"
    GAIN_ANALOG_GREEN = "Gain_AnalogGreen"
    GAIN_ANALOG_BLUE = "Gain_AnalogBlue"
    GAIN_DIGITAL_RED = "Gain_DigitalRed"
    GAIN_DIGITAL_BLUE = "Gain_DigitalBlue"
    # Note: No Gain_DigitalGreen per PR #781

    # Property name constants - Black Level
    BLACK_LEVEL_ALL = "BlackLevel_DigitalAll"
    BLACK_LEVEL_RED = "BlackLevel_DigitalRed"
    BLACK_LEVEL_BLUE = "BlackLevel_DigitalBlue"
    # Note: No BlackLevel_DigitalGreen per PR #781

    # Frame rate property (for exposure time adjustment)
    FRAME_RATE = "FrameRateHz"

    # Mode values
    MODE_ON = "On"
    MODE_OFF = "Off"

    # Hardware limits (discovered 2026-01-13 from JAI AP-3200T-USB)
    # Per-channel exposure limit depends on frame rate:
    #   At 38 Hz -> max ~25.85ms
    #   At 5 Hz -> max ~200ms
    #   At 0.125 Hz -> max ~7900ms
    # The _adjust_frame_rate_for_exposure() method handles this automatically.
    EXPOSURE_MIN_MS = 0.001
    FRAME_RATE_MIN = 0.125
    FRAME_RATE_MAX = 38.0  # Actual camera limit (39.21 from spec sheet is rejected)

    # Hardware max exposure (at min frame rate 0.125 Hz, with margin)
    HARDWARE_MAX_EXPOSURE_MS = 7900.0

    # Unified gain property (when GainIsIndividual = Off)
    # Supports 1.0-8.0x range, applied equally to all channels
    GAIN_UNIFIED = "Gain"
    GAIN_UNIFIED_RANGE = (1.0, 8.0)

    # Analog gain ranges per channel (vary by channel!)
    GAIN_ANALOG_RED_RANGE = (0.47, 4.0)
    GAIN_ANALOG_GREEN_RANGE = (1.0, 64.0)  # Green has wider range
    GAIN_ANALOG_BLUE_RANGE = (0.47, 4.0)

    # Digital gain range (narrow)
    GAIN_DIGITAL_RANGE = (0.9, 1.1)

    # Black level ranges
    BLACK_LEVEL_ALL_RANGE = (-133, 255)
    BLACK_LEVEL_CHANNEL_RANGE = (-64, 64)

    # Built-in white balance property and options
    WHITE_BALANCE = "WhiteBalance"
    WHITE_BALANCE_OPTIONS = [
        "Off",
        "Continuous",
        "Once",
        "Preset3200K",
        "Preset5000K",
        "Preset6500K",
        "Preset7500K",
    ]

    def __init__(
        self,
        core: Any,
        device_name: Optional[str] = None,
        gain_analog_rb_max: Optional[float] = None,
    ):
        """
        Initialize JAI camera property manager.

        Args:
            core: Pycromanager Core instance
            device_name: Override default device name (for testing)
            gain_analog_rb_max: Override the R/B analog gain ceiling. The
                hardware spec lists 4.0 as the safe maximum (see
                GAIN_ANALOG_RED_RANGE / GAIN_ANALOG_BLUE_RANGE), but the
                JAI firmware accepts higher values when needed for color
                balance under unusual illumination. Pass None to use the
                spec value.
        """
        self.core = core
        self.device_name = device_name or self.DEVICE_NAME
        self._property_cache: Dict[str, PropertyLimits] = {}
        self._gain_analog_rb_max = (
            float(gain_analog_rb_max)
            if gain_analog_rb_max is not None
            else self.GAIN_ANALOG_RED_RANGE[1]
        )

    def get_rb_analog_range(self) -> Tuple[float, float]:
        """Effective (min, max) clamp range for R/B analog gain.

        The min is always the hardware-spec minimum. The max defaults to the
        hardware-spec value but may be raised via the constructor or
        set_rb_analog_max() when the spec ceiling is too restrictive for a
        particular calibration scene (e.g. PPM positive-angle imagery where
        blue needs > 4.0x to balance).
        """
        return (self.GAIN_ANALOG_RED_RANGE[0], self._gain_analog_rb_max)

    def set_rb_analog_max(self, value: float) -> None:
        """Override the R/B analog gain ceiling at runtime.

        Useful when a calibration's CalibrationConfig requests a higher cap
        than the hardware-spec default. Min is unchanged.
        """
        self._gain_analog_rb_max = float(value)

    def validate_camera(self) -> bool:
        """
        Verify that JAI camera is available and active.

        Returns:
            True if JAI camera is available, False otherwise
        """
        try:
            active_camera = self.core.get_property("Core", "Camera")
            if active_camera != self.device_name:
                logger.warning(
                    f"JAI camera not active. Current camera: {active_camera}, "
                    f"expected: {self.device_name}"
                )
                return False
            return True
        except Exception as e:
            logger.error(f"Failed to validate JAI camera: {e}")
            return False

    def supports_individual_exposure(self) -> bool:
        """Check if this camera supports individual exposure mode (PR #781).

        Returns:
            True if ExposureIsIndividual property exists on the device
        """
        return self._property_exists(self.EXPOSURE_INDIVIDUAL)

    def _property_exists(self, property_name: str) -> bool:
        """Check if a property exists on the device."""
        try:
            self.core.get_property(self.device_name, property_name)
            return True
        except Exception:
            return False

    def _get_property(self, property_name: str) -> str:
        """
        Get a property value from the camera.

        Args:
            property_name: Name of the property

        Returns:
            Property value as string

        Raises:
            RuntimeError: If property cannot be read
        """
        try:
            return self.core.get_property(self.device_name, property_name)
        except Exception as e:
            raise RuntimeError(
                f"Failed to get property '{property_name}' from {self.device_name}: {e}"
            )

    def _set_property(self, property_name: str, value: Any, wait: bool = True) -> None:
        """
        Set a property value on the camera.

        Args:
            property_name: Name of the property
            value: Value to set
            wait: If True (default), call wait_for_device after setting.
                Set to False for WhiteBalance Off transitions -- the JAI
                camera's wait_for_device triggers a device state refresh
                that clears internal AWB corrections accumulated during
                Continuous mode. MicroManager's GUI does not call
                wait_for_device after property sets, which is why AWB
                corrections persist when set to Off via MM but not via
                Pycromanager.

        Raises:
            RuntimeError: If property cannot be set
        """
        try:
            self.core.set_property(self.device_name, property_name, str(value))
            if wait:
                self.core.wait_for_device(self.device_name)
        except Exception as e:
            raise RuntimeError(
                f"Failed to set property '{property_name}' to '{value}' on "
                f"{self.device_name}: {e}"
            )

    def get_property_limits(self, property_name: str) -> Optional[PropertyLimits]:
        """
        Get the limits for a numeric property.

        Args:
            property_name: Name of the property

        Returns:
            PropertyLimits with min, max, and current values, or None if not available
        """
        if property_name in self._property_cache:
            return self._property_cache[property_name]

        try:
            has_limits = self.core.has_property_limits(self.device_name, property_name)
            if not has_limits:
                return None

            limits = PropertyLimits(
                min_value=self.core.get_property_lower_limit(self.device_name, property_name),
                max_value=self.core.get_property_upper_limit(self.device_name, property_name),
                current_value=float(self._get_property(property_name)),
            )
            self._property_cache[property_name] = limits
            return limits
        except Exception as e:
            logger.warning(f"Failed to get limits for {property_name}: {e}")
            return None

    @classmethod
    def get_hardware_max_exposure_ms(cls) -> float:
        """
        Compute the maximum exposure time from the minimum frame rate.

        Returns:
            Maximum exposure time in milliseconds based on FRAME_RATE_MIN.
        """
        # max exposure = 1/min_frame_rate (in seconds), converted to ms, with margin
        margin = 0.99  # Small margin below theoretical max
        return (1.0 / cls.FRAME_RATE_MIN) * 1000.0 * margin

    # ========== Exposure Mode Control ==========

    def is_individual_exposure_enabled(self) -> bool:
        """Check if individual exposure mode is enabled."""
        try:
            value = self._get_property(self.EXPOSURE_INDIVIDUAL)
            return value == self.MODE_ON
        except Exception:
            return False

    def enable_individual_exposure(self) -> None:
        """Enable per-channel exposure control mode."""
        if not self._property_exists(self.EXPOSURE_INDIVIDUAL):
            raise RuntimeError(
                f"Property '{self.EXPOSURE_INDIVIDUAL}' not available. "
                "Ensure JAI camera driver supports individual exposure mode (PR #781)."
            )
        self._set_property(self.EXPOSURE_INDIVIDUAL, self.MODE_ON)
        logger.debug("Enabled individual exposure mode")

    def disable_individual_exposure(self) -> None:
        """Return to unified exposure control mode with readback verification.

        If the mode fails to disable, logs an error -- this is critical because
        set_exposure() calls are silently ignored while individual mode is active.
        """
        if self._property_exists(self.EXPOSURE_INDIVIDUAL):
            self._set_property(self.EXPOSURE_INDIVIDUAL, self.MODE_OFF)
            # Verify the mode was actually disabled
            if self.is_individual_exposure_enabled():
                logger.error(
                    "CRITICAL: Individual exposure mode still active after disable! "
                    "Subsequent set_exposure() calls (e.g. autofocus) will be "
                    "silently ignored. Attempting second disable..."
                )
                self._set_property(self.EXPOSURE_INDIVIDUAL, self.MODE_OFF)
                if self.is_individual_exposure_enabled():
                    logger.error(
                        "Individual exposure mode could not be disabled after "
                        "2 attempts. Manual camera reset may be required."
                    )
                else:
                    logger.info("Individual exposure mode disabled on second attempt")
            else:
                logger.debug("Disabled individual exposure mode (verified)")

    def set_channel_exposures(
        self,
        red: float,
        green: float,
        blue: float,
        auto_enable: bool = True,
    ) -> None:
        """
        Set per-channel exposure times in milliseconds.

        Args:
            red: Red channel exposure in ms
            green: Green channel exposure in ms
            blue: Blue channel exposure in ms
            auto_enable: Automatically enable individual exposure mode if not already

        Raises:
            RuntimeError: If individual exposure mode not available or setting fails
        """
        if auto_enable and not self.is_individual_exposure_enabled():
            self.enable_individual_exposure()

        # Clamp minimum and validate against hardware maximum
        hw_max = self.HARDWARE_MAX_EXPOSURE_MS
        red = max(self.EXPOSURE_MIN_MS, red)
        green = max(self.EXPOSURE_MIN_MS, green)
        blue = max(self.EXPOSURE_MIN_MS, blue)

        # Clamp to hardware max and warn if exceeded
        for ch_name, ch_val in [("Red", red), ("Green", green), ("Blue", blue)]:
            if ch_val > hw_max:
                logger.warning(
                    f"{ch_name} exposure {ch_val:.2f}ms exceeds hardware max "
                    f"{hw_max:.0f}ms, clamping"
                )
        red = min(red, hw_max)
        green = min(green, hw_max)
        blue = min(blue, hw_max)

        # Adjust frame rate for longest exposure
        max_exposure = max(red, green, blue)
        self._adjust_frame_rate_for_exposure(max_exposure)

        # Set all 3 channel exposures without intermediate wait_for_device
        # calls. Each set_property queues the command; a single wait at the
        # end ensures all three have taken effect before we return.
        self.core.set_property(self.device_name, self.EXPOSURE_RED, str(red))
        self.core.set_property(self.device_name, self.EXPOSURE_GREEN, str(green))
        self.core.set_property(self.device_name, self.EXPOSURE_BLUE, str(blue))
        self.core.wait_for_device(self.device_name)

        logger.debug(f"Set channel exposures: R={red:.2f}ms, G={green:.2f}ms, B={blue:.2f}ms")

    def get_channel_exposures(self) -> Dict[str, float]:
        """
        Get current per-channel exposure times.

        Returns:
            Dictionary with 'red', 'green', 'blue' keys and exposure values in ms
        """
        return {
            "red": float(self._get_property(self.EXPOSURE_RED)),
            "green": float(self._get_property(self.EXPOSURE_GREEN)),
            "blue": float(self._get_property(self.EXPOSURE_BLUE)),
        }

    def _adjust_frame_rate_for_exposure(self, exposure_ms: float) -> None:
        """
        Adjust frame rate to accommodate exposure time.

        JAI camera requires frame rate adjustment when exposure changes.

        Args:
            exposure_ms: Exposure time in milliseconds
        """
        frame_rate_min = 0.125
        frame_rate_max = self.FRAME_RATE_MAX
        margin = 1.01

        exposure_s = exposure_ms / 1000.0
        required_frame_rate = round(1.0 / (exposure_s * margin), 3)
        frame_rate = min(max(required_frame_rate, frame_rate_min), frame_rate_max)

        self._set_property(self.FRAME_RATE, frame_rate)
        logger.debug(f"Adjusted frame rate to {frame_rate} Hz for {exposure_ms}ms exposure")

    # ========== Gain Mode Control ==========

    def is_individual_gain_enabled(self) -> bool:
        """Check if individual gain mode is enabled."""
        try:
            value = self._get_property(self.GAIN_INDIVIDUAL)
            return value == self.MODE_ON
        except Exception:
            return False

    def enable_individual_gain(self) -> None:
        """Enable per-channel gain control mode."""
        if not self._property_exists(self.GAIN_INDIVIDUAL):
            raise RuntimeError(
                f"Property '{self.GAIN_INDIVIDUAL}' not available. "
                "Ensure JAI camera driver supports individual gain mode (PR #781)."
            )
        self._set_property(self.GAIN_INDIVIDUAL, self.MODE_ON)
        logger.debug("Enabled individual gain mode")

    def disable_individual_gain(self) -> None:
        """Return to unified gain control mode."""
        if self._property_exists(self.GAIN_INDIVIDUAL):
            self._set_property(self.GAIN_INDIVIDUAL, self.MODE_OFF)
            logger.debug("Disabled individual gain mode")

    def set_unified_gain(self, gain: float, max_retries: int = 3) -> None:
        """
        Set unified (non-individual) gain applied to all channels equally.

        This disables individual gain mode (if not already off) and sets
        the single "Gain" property with read-back verification.
        The unified gain supports 1.0-8.0x range, providing 2x more headroom
        for R/B channels compared to per-channel analog gain (max 4.0x).

        Args:
            gain: Unified gain value (clamped to 1.0-8.0)
            max_retries: Number of times to retry if read-back verification
                         fails (default 3)
        """
        gain_min, gain_max = self.GAIN_UNIFIED_RANGE
        clamped = max(gain_min, min(gain_max, gain))

        if clamped != gain:
            logger.warning(
                f"Unified gain {gain:.2f} outside valid range "
                f"({gain_min}-{gain_max}), clamped to {clamped:.2f}"
            )

        # Only toggle GainIsIndividual if it's currently on -- avoid
        # redundant writes that can confuse some camera firmware and
        # cause the Gain value to be reset.
        if self.is_individual_gain_enabled():
            self.disable_individual_gain()

        # Set unified gain property with read-back verification
        for attempt in range(1, max_retries + 1):
            self._set_property(self.GAIN_UNIFIED, clamped)

            # Read back and verify. An unreadable property is a verification
            # FAILURE, not a pass -- while get_unified_gain() fabricated 1.0
            # on error, writing a gain of 1.0 to a camera whose Gain property
            # could not be read reported "verified" without reading anything.
            actual = self.get_unified_gain()
            if actual is None:
                logger.warning(
                    f"Unified gain verification failed (attempt {attempt}/{max_retries}): "
                    f"wrote {clamped:.2f}, but the gain property could not be read back"
                )
                continue
            if abs(actual - clamped) < 0.01:
                logger.debug(f"Set unified gain: {clamped:.2f}x (verified)")
                return

            logger.warning(
                f"Unified gain verification failed (attempt {attempt}/{max_retries}): "
                f"wrote {clamped:.2f}, read back {actual:.2f}"
            )

        # Final attempt failed -- log error but continue
        final = self.get_unified_gain()
        logger.error(
            f"Unified gain could not be verified after {max_retries} attempts: "
            f"target {clamped:.2f}, actual " + ("unreadable" if final is None else f"{final:.2f}")
        )

    def get_unified_gain(self) -> Optional[float]:
        """
        Get current unified gain value.

        Returns:
            Current unified gain value (1.0-8.0), or None if the property
            could not be read. Do not substitute 1.0 -- that is the specific
            claim "no amplification", and white-balance and noise-calibration
            math treats it as a measured fact.
        """
        try:
            return float(self._get_property(self.GAIN_UNIFIED))
        except Exception as e:
            logger.warning("Could not read JAI unified gain (%s): %s", self.GAIN_UNIFIED, e)
            return None

    def set_rb_analog_gains(self, red: float, blue: float) -> None:
        """
        Set R/B analog gains WITHOUT enabling individual gain mode.

        Hardware discovery: Gain_AnalogRed and Gain_AnalogBlue are writable
        even when GainIsIndividual=Off. This allows fine R/B color balance
        correction on top of the unified gain, without the side effects of
        individual gain mode.

        Green is the reference channel and is not adjusted by this method.

        Args:
            red: Red channel analog gain (clamped to the configured R/B range,
                default 0.47-4.0 from hardware spec).
            blue: Blue channel analog gain (clamped to the configured R/B range).
        """
        red_min, red_max = self.get_rb_analog_range()
        blue_min, blue_max = self.get_rb_analog_range()

        red_clamped = max(red_min, min(red_max, red))
        blue_clamped = max(blue_min, min(blue_max, blue))

        if red_clamped != red:
            logger.warning(
                f"Red analog gain {red:.2f} outside valid range "
                f"({red_min}-{red_max}), clamped to {red_clamped:.2f}"
            )
        if blue_clamped != blue:
            logger.warning(
                f"Blue analog gain {blue:.2f} outside valid range "
                f"({blue_min}-{blue_max}), clamped to {blue_clamped:.2f}"
            )

        # Set R/B analog gains directly - these work without individual gain mode.
        # Batch both writes with a single wait at the end.
        self.core.set_property(self.device_name, self.GAIN_ANALOG_RED, str(red_clamped))
        self.core.set_property(self.device_name, self.GAIN_ANALOG_BLUE, str(blue_clamped))
        self.core.wait_for_device(self.device_name)

        logger.debug(
            f"Set R/B analog gains (unified mode): " f"R={red_clamped:.2f}, B={blue_clamped:.2f}"
        )

    def get_rb_analog_gains(self) -> Dict[str, float]:
        """
        Get current R/B analog gain values.

        Returns:
            Dictionary with 'red' and 'blue' keys and gain values.
            Green is the reference channel (not returned).
        """
        return {
            "red": float(self._get_property(self.GAIN_ANALOG_RED)),
            "blue": float(self._get_property(self.GAIN_ANALOG_BLUE)),
        }

    def set_analog_gains(
        self,
        red: float,
        green: float,
        blue: float,
        auto_enable: bool = True,
    ) -> None:
        """
        Set per-channel analog gain values.

        Values are clamped to valid hardware ranges:
        - Red: 0.47 - 4.0
        - Green: 1.0 - 64.0
        - Blue: 0.47 - 4.0

        Args:
            red: Red channel analog gain
            green: Green channel analog gain
            blue: Blue channel analog gain
            auto_enable: Automatically enable individual gain mode if not already
        """
        if auto_enable and not self.is_individual_gain_enabled():
            self.enable_individual_gain()

        # Validate and clamp gain values to hardware limits.
        # R/B share an effective ceiling that may be overridden via the
        # constructor; green keeps its (wide) hardware-spec range.
        red_min, red_max = self.get_rb_analog_range()
        green_min, green_max = self.GAIN_ANALOG_GREEN_RANGE
        blue_min, blue_max = self.get_rb_analog_range()

        red_clamped = max(red_min, min(red_max, red))
        green_clamped = max(green_min, min(green_max, green))
        blue_clamped = max(blue_min, min(blue_max, blue))

        # Log warnings if values were clamped
        if red_clamped != red:
            logger.warning(
                f"Red gain {red:.2f} outside valid range ({red_min}-{red_max}), "
                f"clamped to {red_clamped:.2f}"
            )
        if green_clamped != green:
            logger.warning(
                f"Green gain {green:.2f} outside valid range ({green_min}-{green_max}), "
                f"clamped to {green_clamped:.2f}"
            )
        if blue_clamped != blue:
            logger.warning(
                f"Blue gain {blue:.2f} outside valid range ({blue_min}-{blue_max}), "
                f"clamped to {blue_clamped:.2f}"
            )

        self._set_property(self.GAIN_ANALOG_RED, red_clamped)
        self._set_property(self.GAIN_ANALOG_GREEN, green_clamped)
        self._set_property(self.GAIN_ANALOG_BLUE, blue_clamped)

        logger.debug(
            f"Set analog gains: R={red_clamped:.2f}, G={green_clamped:.2f}, B={blue_clamped:.2f}"
        )

    def get_analog_gains(self) -> Dict[str, float]:
        """
        Get current per-channel analog gain values.

        Returns:
            Dictionary with 'red', 'green', 'blue' keys and gain values
        """
        return {
            "red": float(self._get_property(self.GAIN_ANALOG_RED)),
            "green": float(self._get_property(self.GAIN_ANALOG_GREEN)),
            "blue": float(self._get_property(self.GAIN_ANALOG_BLUE)),
        }

    def set_digital_gains(self, red: float, blue: float) -> None:
        """
        Set per-channel digital gain values.

        Values are clamped to valid hardware range: 0.9 - 1.1

        Note: Green digital gain is not available per PR #781.

        Args:
            red: Red channel digital gain
            blue: Blue channel digital gain
        """
        dig_min, dig_max = self.GAIN_DIGITAL_RANGE

        red_clamped = max(dig_min, min(dig_max, red))
        blue_clamped = max(dig_min, min(dig_max, blue))

        if red_clamped != red:
            logger.warning(
                f"Red digital gain {red:.2f} outside valid range ({dig_min}-{dig_max}), "
                f"clamped to {red_clamped:.2f}"
            )
        if blue_clamped != blue:
            logger.warning(
                f"Blue digital gain {blue:.2f} outside valid range ({dig_min}-{dig_max}), "
                f"clamped to {blue_clamped:.2f}"
            )

        self._set_property(self.GAIN_DIGITAL_RED, red_clamped)
        self._set_property(self.GAIN_DIGITAL_BLUE, blue_clamped)

        logger.debug(f"Set digital gains: R={red_clamped:.2f}, B={blue_clamped:.2f}")

    def get_digital_gains(self) -> Dict[str, float]:
        """
        Get current per-channel digital gain values.

        Returns:
            Dictionary with 'red', 'blue' keys (no green digital gain available)
        """
        return {
            "red": float(self._get_property(self.GAIN_DIGITAL_RED)),
            "blue": float(self._get_property(self.GAIN_DIGITAL_BLUE)),
        }

    # ========== Black Level Control ==========

    def set_black_level_all(self, value: float) -> None:
        """
        Set global digital black level for all channels.

        Args:
            value: Black level value
        """
        self._set_property(self.BLACK_LEVEL_ALL, value)
        logger.debug(f"Set global black level to {value}")

    def set_black_levels(
        self, red: float, blue: float, all_channels: Optional[float] = None
    ) -> None:
        """
        Set per-channel digital black levels.

        Note: Green black level is not separately configurable per PR #781.

        Args:
            red: Red channel black level
            blue: Blue channel black level
            all_channels: Optional global black level (affects all channels)
        """
        if all_channels is not None:
            self._set_property(self.BLACK_LEVEL_ALL, all_channels)

        self._set_property(self.BLACK_LEVEL_RED, red)
        self._set_property(self.BLACK_LEVEL_BLUE, blue)

        logger.debug(f"Set black levels: R={red}, B={blue}, All={all_channels}")

    def get_black_levels(self) -> Dict[str, float]:
        """
        Get current black level values.

        Returns:
            Dictionary with 'all', 'red', 'blue' keys
        """
        return {
            "all": float(self._get_property(self.BLACK_LEVEL_ALL)),
            "red": float(self._get_property(self.BLACK_LEVEL_RED)),
            "blue": float(self._get_property(self.BLACK_LEVEL_BLUE)),
        }

    # ========== White Balance Settings Persistence ==========

    def apply_white_balance_settings(self, settings_path: str) -> bool:
        """
        Load and apply white balance settings from YAML file.

        Args:
            settings_path: Path to white_balance_settings.yml

        Returns:
            True if settings were applied successfully, False otherwise
        """
        settings_path = Path(settings_path)
        if not settings_path.exists():
            logger.warning(f"White balance settings file not found: {settings_path}")
            return False

        try:
            with open(settings_path, "r") as f:
                settings = yaml.safe_load(f)

            combined = settings.get("combined_settings", {})
            if not combined:
                logger.warning("No combined_settings found in white balance file")
                return False

            # Apply each property
            for prop_name, value in combined.items():
                try:
                    self._set_property(prop_name, value)
                except Exception as e:
                    logger.warning(f"Failed to set {prop_name}={value}: {e}")

            logger.info(f"Applied white balance settings from {settings_path}")
            return True

        except Exception as e:
            logger.error(f"Failed to load white balance settings: {e}")
            return False

    def save_current_settings(self, output_path: str) -> None:
        """
        Save current camera settings to YAML file.

        Args:
            output_path: Path to save the settings file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        settings = {
            "metadata": {
                "camera": self.device_name,
                "description": "JAI Camera White Balance Settings",
            },
            "exposure_mode": {
                "individual": self.is_individual_exposure_enabled(),
            },
            "gain_mode": {
                "individual": self.is_individual_gain_enabled(),
            },
        }

        # Only include per-channel settings if individual mode is enabled
        if self.is_individual_exposure_enabled():
            settings["per_channel_exposures_ms"] = self.get_channel_exposures()

        if self.is_individual_gain_enabled():
            settings["per_channel_analog_gains"] = self.get_analog_gains()
            # Digital gains may not be available
            with contextlib.suppress(Exception):
                settings["per_channel_digital_gains"] = self.get_digital_gains()

        # Black levels may not be available
        with contextlib.suppress(Exception):
            settings["black_levels"] = self.get_black_levels()

        # Build combined settings for easy application
        combined = {}
        if self.is_individual_exposure_enabled():
            combined[self.EXPOSURE_INDIVIDUAL] = self.MODE_ON
            exposures = self.get_channel_exposures()
            combined[self.EXPOSURE_RED] = exposures["red"]
            combined[self.EXPOSURE_GREEN] = exposures["green"]
            combined[self.EXPOSURE_BLUE] = exposures["blue"]

        if self.is_individual_gain_enabled():
            combined[self.GAIN_INDIVIDUAL] = self.MODE_ON
            gains = self.get_analog_gains()
            combined[self.GAIN_ANALOG_RED] = gains["red"]
            combined[self.GAIN_ANALOG_GREEN] = gains["green"]
            combined[self.GAIN_ANALOG_BLUE] = gains["blue"]

        settings["combined_settings"] = combined

        with open(output_path, "w") as f:
            yaml.dump(settings, f, default_flow_style=False, sort_keys=False)

        logger.info(f"Saved current camera settings to {output_path}")

    # ========== Built-in White Balance Control ==========
    #
    # IMPORTANT: The JAI 'Temperature' property (JAICamera-Temperature) is the
    # physical sensor temperature in degrees C -- a thermal reading. It is NOT
    # a color temperature or white balance parameter. AWB corrections are stored
    # in an opaque internal pipeline and cannot be read via any exposed property.

    def get_white_balance_mode(self) -> Optional[str]:
        """
        Get current white balance mode.

        Returns:
            Current mode ('Off', 'Continuous', 'Once', or a preset name), or
            None if the property could not be read. 'Off' is not a safe
            fallback: it is the claim that the camera is applying no white
            balance, and background-correction and calibration paths branch
            on exactly that.
        """
        try:
            return self._get_property(self.WHITE_BALANCE)
        except Exception as e:
            logger.warning("Could not read JAI white balance mode (%s): %s", self.WHITE_BALANCE, e)
            return None

    # NOTE: set_white_balance_mode() and run_auto_white_balance() were removed
    # because the JAI camera's hardware AWB cannot be reliably controlled
    # through Pycromanager. Camera AWB must be set manually in MicroManager's
    # Device Property Browser. To clear AWB: restart MicroManager and wait
    # ~30 seconds.

    def clear_awb_corrections(self) -> None:
        """Clear AWB state and reset analog gains to neutral.

        Sets WhiteBalance to Off (with wait_for_device, which clears any
        internal AWB corrections from Continuous mode) and resets
        Gain_AnalogRed/Gain_AnalogBlue to 1.0 (clearing any manually-set
        analog gain corrections from calibration).

        Used by simple/per_angle WB modes to ensure a clean starting state
        before applying their own per-channel exposure and gain values.

        IMPORTANT: Streaming must be stopped before calling this method.
        Gain properties (Gain_AnalogRed, GainIsIndividual) cannot be written
        during active streaming (error 11018).

        Note: AWB corrections set through MicroManager's GUI may persist
        even after this call. To fully clear AWB: restart MicroManager
        and wait ~30 seconds.
        """
        self._set_property(self.WHITE_BALANCE, "Off")  # wait=True clears corrections
        self.set_rb_analog_gains(red=1.0, blue=1.0)
        logger.debug("Cleared AWB corrections (WB Off + analog gains reset to 1.0)")

    # ========== Utility Methods ==========

    def get_all_jai_properties(self) -> Dict[str, Any]:
        """
        Get all JAI-specific properties and their current values.

        Useful for diagnostics and debugging.

        Returns:
            Dictionary of property names and values
        """
        properties = {}
        prop_names = [
            self.EXPOSURE_INDIVIDUAL,
            self.EXPOSURE_RED,
            self.EXPOSURE_GREEN,
            self.EXPOSURE_BLUE,
            self.GAIN_INDIVIDUAL,
            self.GAIN_ANALOG_RED,
            self.GAIN_ANALOG_GREEN,
            self.GAIN_ANALOG_BLUE,
            self.GAIN_DIGITAL_RED,
            self.GAIN_DIGITAL_BLUE,
            self.BLACK_LEVEL_ALL,
            self.BLACK_LEVEL_RED,
            self.BLACK_LEVEL_BLUE,
            self.FRAME_RATE,
        ]

        for prop_name in prop_names:
            try:
                properties[prop_name] = self._get_property(prop_name)
            except Exception:
                properties[prop_name] = None

        return properties

    def reset_to_defaults(self) -> None:
        """
        Reset to unified exposure/gain mode (disable individual channel control).
        """
        try:
            self.disable_individual_exposure()
        except Exception as e:
            logger.warning(f"Failed to disable individual exposure: {e}")

        try:
            self.disable_individual_gain()
        except Exception as e:
            logger.warning(f"Failed to disable individual gain: {e}")

        logger.info("Reset JAI camera to default (unified) mode")
