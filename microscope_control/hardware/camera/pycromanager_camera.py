"""Generic Micro-Manager camera implementation.

Handles any standard camera connected through Micro-Manager, including
Bayer-filter cameras (e.g. MicroPublisher6) and monochrome cameras.
Camera-specific subclasses (e.g. JAICamera) override methods as needed.
"""

from microscope_control.hardware.health import CAMERA, MICROMANAGER, health, is_bridge_timeout
import time
import logging
import math
from numbers import Real
from collections import OrderedDict
from typing import Optional, Tuple, Dict, Any

import numpy as np
from pycromanager import Core, Studio

from microscope_control.hardware.camera.base import Camera, CameraExposureError

logger = logging.getLogger(__name__)

#: A read-back exposure may differ from the request by this fraction (sensor line-time steps).
EXPOSURE_REL_TOLERANCE = 0.05

#: ... or by this many ms, whichever is larger (sub-millisecond exposures step coarsely).
EXPOSURE_ABS_TOLERANCE_MS = 0.05


class PycromanagerCamera(Camera):
    """Generic Micro-Manager camera.

    Supports any camera accessible through the MM Core API. Handles
    Bayer-filter debayering (configurable), channel reordering from
    BGRA to RGB, and alpha channel removal.

    For cameras that need specialized behavior (JAI 3-CCD, laser
    scanning, etc.), subclass this and override the relevant methods.
    """

    def __init__(
        self, core: Core, studio: Optional[Studio], detector_config: Optional[Dict[str, Any]] = None
    ):
        """Initialize with MM Core connection and optional detector config.

        Args:
            core: Pycromanager Core object
            studio: Pycromanager Studio object (may be None)
            detector_config: Optional dict from YAML config with detector
                settings (width_px, height_px, bayer_pattern, bit_depth, etc.)
        """
        self._core = core
        self._studio = studio
        self._detector_config = detector_config or {}
        # Use device name from config if available; fall back to current MM active camera
        self._name = self._detector_config.get("device") or core.get_property("Core", "Camera")

        # Sensor properties. Both are physical facts about this detector and
        # come only from its config block -- no default is meaningful for an
        # arbitrary camera. bayer_pattern absent means "this detector has no
        # Bayer filter", which is the correct answer for the JAI 3-CCD
        # prism, the Hamamatsu, and every laser-scanning detector.
        self._bayer_pattern = self._detector_config.get("bayer_pattern", None)
        self._bit_depth = self._detector_config.get("bit_depth", None)

        # Per-detector optical flip (read from config)
        self._flip_x = bool(self._detector_config.get("flip_x", False))
        self._flip_y = bool(self._detector_config.get("flip_y", False))

        # State the debayer decision out loud at startup. It used to be made
        # from a hardcoded device name, so whether it fired depended on what
        # Micro-Manager happened to call the camera. Log it so the answer is
        # visible in the session log instead of inferred from the images.
        logger.info(
            "Initialized PycromanagerCamera: %s (flip_x=%s, flip_y=%s, "
            "bayer_pattern=%s, bit_depth=%s -> debayering %s)",
            self._name,
            self._flip_x,
            self._flip_y,
            self._bayer_pattern,
            self._bit_depth,
            "ON" if self._should_debayer() else "off",
        )
        if self._should_debayer() and (self._bayer_pattern is None or self._bit_depth is None):
            # Self-contradictory config: the detector says it needs
            # debayering but does not say with what. Surfaced now rather
            # than at the first snap, though the snap raises too -- we will
            # not guess a mosaic order or a full-scale value.
            logger.error(
                "Detector %s declares requires_debayering but is missing %s in its "
                "config block. Debayering will fail at the first snap until these "
                "are added; they are physical properties of the sensor and cannot "
                "be defaulted.",
                self._name,
                " and ".join(
                    n
                    for n, v in (
                        ("bayer_pattern", self._bayer_pattern),
                        ("bit_depth", self._bit_depth),
                    )
                    if v is None
                ),
            )

    # --- Core access (for subclasses and internal use) ---

    @property
    def core(self) -> Core:
        """Access to the underlying MM Core (for subclasses)."""
        return self._core

    @property
    def studio(self) -> Optional[Studio]:
        """Access to the underlying MM Studio (for subclasses)."""
        return self._studio

    # --- Optical flip (per-detector, from config) ---

    @property
    def flip_x(self) -> bool:
        """Whether this detector's image is flipped on X (from detector config)."""
        return self._flip_x

    @property
    def flip_y(self) -> bool:
        """Whether this detector's image is flipped on Y (from detector config)."""
        return self._flip_y

    # --- Abstract method implementations ---

    def get_name(self) -> str:
        return self._name

    def snap_image(self, **kwargs) -> Tuple[np.ndarray, dict]:
        """Capture a single image via MM Core.

        Stops any running sequence acquisition before snapping.
        Applies debayering for Bayer-filter cameras if configured.

        Kwargs:
            remove_alpha: Remove alpha channel from BGRA images (default True)
            debayering: Debayering mode - "auto" (default), True, or False.
                "auto" uses camera type detection; False suppresses debayering
                even for Bayer cameras (needed for raw data workflows).

        Returns:
            Tuple of (image_array, metadata_tags)
        """
        remove_alpha = kwargs.get("remove_alpha", True)
        debayering = kwargs.get("debayering", "auto")
        t_snap_start = time.perf_counter()

        # Stop any running sequence before snapping
        self._stop_streaming_before_snap()
        t_live_check = time.perf_counter()
        logger.debug(
            "    [TIMING] Check/stop live mode: %.1fms", (t_live_check - t_snap_start) * 1000
        )

        # Pre-snap camera setup (subclasses override for camera-specific prep)
        self._pre_snap_setup()

        # Handle debayering: "auto" uses camera type detection, True forces it,
        # False suppresses it (needed for raw Bayer data in PPM workflows)
        if debayering == "auto" or debayering:
            needs_debayer = self._should_debayer()
        else:
            needs_debayer = False
        if needs_debayer:
            self._set_debayer_mode_for_snap(color_off=True)

        # Capture
        t_cam_start = time.perf_counter()
        try:
            self._core.snap_image()
            t_cam_snap = time.perf_counter()
            logger.debug("    [TIMING] Camera snap: %.1fms", (t_cam_snap - t_cam_start) * 1000)
            tagged_image = self._core.get_tagged_image()
        except Exception as exc:
            # Recorded for the server's hardware status (HWSTAT); the caller still sees the error.
            health.failed(CAMERA, exc)
            if is_bridge_timeout(exc):
                health.failed(MICROMANAGER, exc)
            raise
        health.succeeded(CAMERA)
        health.succeeded(MICROMANAGER)
        t_cam_transfer = time.perf_counter()
        logger.debug("    [TIMING] Buffer transfer: %.1fms", (t_cam_transfer - t_cam_snap) * 1000)

        # Parse metadata
        tags = OrderedDict(sorted(tagged_image.tags.items()))

        # Reshape pixels
        pixels = tagged_image.pix
        total_pixels = pixels.shape[0]
        height, width = tags["Height"], tags["Width"]
        assert (total_pixels % (height * width)) == 0
        nchannels = total_pixels // (height * width)

        if nchannels > 1:
            pixels = pixels.reshape(height, width, nchannels)
        else:
            pixels = pixels.reshape(height, width)

        # Apply debayering if needed
        if needs_debayer:
            pixels = self._debayer_image(pixels)
            self._set_debayer_mode_for_snap(color_off=False)
            return pixels, tags

        # Channel reordering for multi-channel cameras
        pixels = self._reorder_channels(pixels, nchannels, remove_alpha)

        return pixels, tags

    def set_exposure(self, exposure_ms: float) -> None:
        """Set the exposure and confirm the camera took it.

        Raises:
            CameraExposureError: the camera reports another exposure afterwards.
        """
        self._core.set_exposure(exposure_ms)
        self._core.wait_for_device(self._name)
        self._verify_exposure(exposure_ms)

    def _verify_exposure(self, requested_ms: float) -> None:
        """Raise ``CameraExposureError`` when the camera's exposure is not ``requested_ms``.

        An exposure that cannot be read back is logged and accepted.
        """
        try:
            actual = self._core.get_exposure()
        except Exception as exc:  # noqa: BLE001 -- an unreadable exposure must not stop a run
            logger.warning(
                "Could not read back the exposure of %s after setting %.4g ms: %s",
                self._name,
                requested_ms,
                exc,
            )
            return
        if isinstance(actual, bool) or not isinstance(actual, Real) or not math.isfinite(actual):
            logger.debug("Exposure read back from %s is not a number: %r", self._name, actual)
            return
        tolerance = max(EXPOSURE_REL_TOLERANCE * abs(requested_ms), EXPOSURE_ABS_TOLERANCE_MS)
        if abs(actual - requested_ms) <= tolerance:
            return
        error = CameraExposureError(
            f'Camera "{self._name}" is at {actual:.4g} ms after being set to {requested_ms:.4g} ms.'
            " If that exposure is within the camera's range, the camera or its Micro-Manager"
            " device has stopped applying settings: restart Micro-Manager or the camera, then"
            " reconnect."
        )
        health.failed(CAMERA, error)
        raise error

    def get_exposure(self) -> float:
        return self._core.get_exposure()

    def get_fov_pixels(self) -> Tuple[int, int]:
        """Get FOV in pixels from detector config or device properties."""
        # Prefer detector config if available
        if "width_px" in self._detector_config and "height_px" in self._detector_config:
            return (self._detector_config["width_px"], self._detector_config["height_px"])

        # Fall back to device properties
        try:
            width = int(self._core.get_property(self._name, "X-dimension"))
            height = int(self._core.get_property(self._name, "Y-dimension"))
            return width, height
        except Exception:
            # Last resort: use core image dimensions
            return self._core.get_image_width(), self._core.get_image_height()

    def get_pixel_size_um(self) -> float:
        return self._core.get_pixel_size_um()

    # --- Binning ---
    # Reads / writes / queries MM's "Binning" device property. Cameras that
    # don't expose that property (or for which the allowed-values query
    # fails) fall back gracefully to [1] / no-op via the base class
    # behaviour -- the helpers here catch and log so a missing property
    # doesn't break GETCAP responses.

    def get_available_binnings(self) -> "list[int]":
        try:
            values = self._core.get_allowed_property_values(self._name, "Binning")
        except Exception as e:
            logger.debug("Camera %s exposes no Binning allowed-values: %s", self._name, e)
            return [1]
        out: set = set()
        try:
            listed = list(values)
        except TypeError:
            # A Java vector from the bridge: not iterable, read by index.
            listed = [values.get(i) for i in range(values.size())]
        for v in listed:
            try:
                # MM sometimes reports "1x1" / "2x2" formats; sometimes just
                # the integer factor. Accept both, normalize to int.
                s = str(v).strip()
                if "x" in s.lower():
                    s = s.lower().split("x", 1)[0]
                out.add(int(s))
            except (ValueError, TypeError):
                continue
        return sorted(out) if out else [1]

    def get_binning(self) -> "int | None":
        """Return the current binning factor, or None if it cannot be read.

        Returning 1 on failure would be a claim that the camera is not
        binning, which silently corrupts every pixel-size and FOV
        calculation downstream, and makes a save/restore round-trip
        (see rapid_scan) reset the hardware to 1x. None means "ask again
        or refuse", never "1".
        """
        try:
            raw = str(self._core.get_property(self._name, "Binning")).strip()
            if "x" in raw.lower():
                raw = raw.lower().split("x", 1)[0]
            return int(raw)
        except Exception as e:
            logger.warning("Camera %s could not read Binning: %s", self._name, e)
            return None

    def set_binning(self, value: int) -> None:
        if value < 1:
            raise ValueError(f"Binning value must be >= 1, got {value}")
        # Probe allowed values once so we honour whatever the camera
        # accepts (some MM drivers want "2x2", some want "2"). Default
        # encoding is the bare integer.
        try:
            allowed = self._core.get_allowed_property_values(self._name, "Binning")
        except Exception:
            allowed = []
        target = str(value)
        for candidate in allowed:
            cs = str(candidate).strip()
            try:
                if cs == target:
                    target = cs
                    break
                if "x" in cs.lower() and cs.lower().split("x", 1)[0] == target:
                    target = cs
                    break
            except Exception:
                continue
        self._core.set_property(self._name, "Binning", target)
        logger.info("Camera %s binning set to %s", self._name, target)

    # --- Exposure / gain ranges (Camera Control v2 phase 2) ---

    def get_min_exposure_ms(self) -> float:
        try:
            return float(self._core.get_property_lower_limit(self._name, "Exposure"))
        except Exception:
            return super().get_min_exposure_ms()

    def get_max_exposure_ms(self) -> float:
        try:
            return float(self._core.get_property_upper_limit(self._name, "Exposure"))
        except Exception:
            return super().get_max_exposure_ms()

    def get_gain_range(self) -> "tuple[float, float] | None":
        # Most pycromanager-driven cameras expose a "Gain" property.
        # JAI subclasses override to provide unified-vs-analog semantics.
        try:
            lo = float(self._core.get_property_lower_limit(self._name, "Gain"))
            hi = float(self._core.get_property_upper_limit(self._name, "Gain"))
            if hi > lo:
                return (lo, hi)
        except Exception:
            pass
        return None

    def extract_green_channel(self, img: np.ndarray) -> np.ndarray:
        """Extract green channel from Bayer-pattern image for autofocus.

        For raw Bayer images, extracts the two green sub-pixels and averages.
        For already-debayered RGB images, takes the green channel.
        For monochrome images, returns as-is.
        """
        if img.ndim == 2:
            # Monochrome or raw Bayer -- if Bayer, extract green pixels
            if self._bayer_pattern:
                green1 = img[0::2, 0::2]
                green2 = img[1::2, 1::2]
                return ((green1 + green2) / 2.0).astype(np.float32)
            return img.astype(np.float32)

        # RGB image -- take green channel
        if img.ndim == 3 and img.shape[2] >= 2:
            return img[:, :, 1].astype(np.float32)

        return img.astype(np.float32)

    # --- Streaming / live mode ---

    def start_continuous_acquisition(self) -> None:
        try:
            if self._core.is_sequence_running():
                logger.debug("Sequence already running, not starting another")
                return
            self._core.clear_circular_buffer()
            # Reset the per-acquisition diagnostic flags so each live
            # session gets fresh dimension/buffer probes (instead of
            # only firing once per server lifetime).
            self._live_dim_warn_logged = False
            self._live_first_frame_logged = False
            self._core.start_continuous_sequence_acquisition(0)
            # Diagnostic 2026-05-05: log the frame geometry MM commits to at
            # acquisition start. If a later popped frame has different
            # dimensions in its tags, the stale-trailing-row bug
            # (TODO_LIST.md) is in play and the diff is the source of the
            # contamination band.
            try:
                w = self._core.get_image_width()
                h = self._core.get_image_height()
                bpp = self._core.get_bytes_per_pixel()
                nch = self._core.get_number_of_components()
                buf_bytes = self._core.get_image_buffer_size()
                expected_bytes = int(w) * int(h) * int(bpp)
                logger.info(
                    "Continuous acquisition started: core dims=%dx%d, "
                    "bpp=%d, nch=%d, buf_size=%d B, expected=%d B%s",
                    w,
                    h,
                    bpp,
                    nch,
                    buf_bytes,
                    expected_bytes,
                    (
                        ""
                        if buf_bytes == expected_bytes
                        else f" [MISMATCH +{buf_bytes - expected_bytes} B]"
                    ),
                )
            except Exception as e:
                logger.info(
                    "Continuous sequence acquisition started " "(geometry probe failed: %s)",
                    e,
                )
        except Exception as e:
            logger.error("Failed to start continuous acquisition: %s", e)
            raise

    def stop_continuous_acquisition(self) -> None:
        try:
            if not self._core.is_sequence_running():
                logger.debug("No sequence running, nothing to stop")
                return
            self._core.stop_sequence_acquisition()
            time.sleep(0.05)
            # Verify the stop actually took effect
            if self._core.is_sequence_running():
                logger.warning("Sequence still running after stop -- retrying")
                self._core.stop_sequence_acquisition()
                time.sleep(0.1)
                if self._core.is_sequence_running():
                    logger.warning(
                        "Sequence STILL running after retry -- " "attempting studio live mode off"
                    )
                    if self._studio is not None:
                        try:
                            self._studio.live().set_live_mode(False)
                            time.sleep(0.1)
                        except Exception as e2:
                            logger.error("Failed to stop via studio fallback: %s", e2)
            logger.info("Continuous sequence acquisition stopped")
        except Exception as e:
            logger.error("Failed to stop continuous acquisition: %s", e)
            raise

    def get_live_frame(self) -> Tuple[Optional[np.ndarray], Optional[dict]]:
        try:
            remaining = self._core.get_remaining_image_count()
            if remaining == 0:
                return None, None

            # Diagnostic 2026-05-05: try to get per-frame tags via the
            # tagged variant so we can compare camera-reported dimensions
            # to MM Core's reported dimensions. The live-frame
            # contamination bar (TODO_LIST.md) might be a partial write
            # where the tags say one height and core.get_image_height()
            # says another. Falls back to plain get_last_image when the
            # tagged variant isn't supported in the live-mode path.
            tagged = None
            tag_dims = None
            try:
                tagged = self._core.get_last_tagged_image()
            except Exception:
                tagged = None

            if tagged is not None and hasattr(tagged, "pix"):
                pixels = tagged.pix
                try:
                    tags = dict(tagged.tags) if hasattr(tagged, "tags") else {}
                    tag_h = tags.get("Height")
                    tag_w = tags.get("Width")
                    if tag_h is not None and tag_w is not None:
                        tag_dims = (int(tag_w), int(tag_h))
                except Exception:
                    pass
            else:
                pixels = self._core.get_last_image()

            if pixels is None:
                return None, None

            width = self._core.get_image_width()
            height = self._core.get_image_height()
            nchannels = self._core.get_number_of_components()

            # Per-frame dimension consistency check. The ContaminationBar
            # bug shows up here: if the camera writes a frame of size
            # tag_dims while MM Core has a buffer slot sized for
            # (width, height), and tag_dims < (width, height), the
            # trailing rows are stale content from prior slot writes.
            # Logged once per session (per-frame would spam the log).
            if tag_dims is not None:
                tw, th = tag_dims
                if tw != int(width) or th != int(height):
                    if not getattr(self, "_live_dim_warn_logged", False):
                        logger.warning(
                            "LIVE: per-frame dimension mismatch -- core says "
                            "%dx%d, frame tags say %dx%d (delta_rows=%d, "
                            "delta_cols=%d). Normal while streaming autofocus "
                            "holds its crop ROI; frames are reshaped by the tag "
                            "geometry so no stale rows are shown. Logged once "
                            "per camera instance.",
                            width,
                            height,
                            tw,
                            th,
                            int(height) - th,
                            int(width) - tw,
                        )
                        self._live_dim_warn_logged = True

            # First-frame buffer-size probe -- runs once after start.
            # Records the actual size of the first delivered frame vs
            # what get_image_buffer_size() reports. If they differ,
            # that's a different signature (rare but possible).
            if not getattr(self, "_live_first_frame_logged", False):
                try:
                    arr = np.asarray(pixels)
                    expected_buf = int(self._core.get_image_buffer_size())
                    actual_buf = arr.nbytes
                    logger.info(
                        "LIVE: first frame after start -- pixel array "
                        "nbytes=%d, dtype=%s, shape=%s, MM expected buffer=%d",
                        actual_buf,
                        arr.dtype,
                        arr.shape,
                        expected_buf,
                    )
                except Exception as e:
                    logger.debug("LIVE first-frame probe failed: %s", e)
                self._live_first_frame_logged = True

            # Reshape by the CAMERA's per-frame geometry, not MM Core's.
            #
            # While streaming autofocus holds its centred crop ROI, the camera
            # delivers frames at the cropped size (JAI: a requested 1032x772
            # rounds to 1024x772) while core.get_image_width/height can still
            # report the full sensor. Trusting core then reshapes a full-sensor
            # buffer whose leading rows are the new cropped frame and whose
            # trailing rows are stale content from earlier frames -- the live
            # contamination bar. Observed on 12 of 19 autofocus runs in the
            # 2026-08-14 session, i.e. for the duration of most AF scans.
            #
            # The streaming-focus pop path already prefers tag geometry for the
            # same reason; this brings the live path in line, which also makes
            # it immune to any future ROI change from another caller.
            nch = max(int(nchannels), 1)
            core_expected = int(height) * int(width) * nch
            actual = pixels.size

            use_w, use_h = int(width), int(height)
            if tag_dims is not None and tag_dims != (int(width), int(height)):
                tw, th = tag_dims
                tag_expected = tw * th * nch
                if actual == tag_expected:
                    # Buffer is exactly the cropped frame.
                    use_w, use_h = tw, th
                elif actual == core_expected and tag_expected < core_expected:
                    # Buffer is full-sensor sized but only the leading
                    # tag-sized region was written this frame. Slice it off so
                    # the stale remainder is never displayed.
                    pixels = np.asarray(pixels).reshape(-1)[:tag_expected]
                    use_w, use_h = tw, th
                    actual = pixels.size
                # Any other size is left to the guard below, which skips it.

            # Validate pixel count matches the geometry we settled on. After an
            # ROI change the circular buffer may still hold a frame captured at
            # different dimensions; reshaping would crash, so skip it and let
            # the next call pick up a good one.
            expected = int(use_h) * int(use_w) * nch
            if actual != expected:
                logger.debug(
                    "Skipping stale live frame: pixel count %d does not match "
                    "%dx%dx%d (expected %d) -- likely ROI transition race",
                    actual,
                    use_w,
                    use_h,
                    nch,
                    expected,
                )
                return None, None

            processed = self._process_raw_image(pixels, use_w, use_h, nch)

            meta = {
                "width": processed.shape[1],
                "height": processed.shape[0],
                "channels": 1 if processed.ndim == 2 else processed.shape[2],
                "bytesPerPixel": processed.dtype.itemsize,
            }

            return processed, meta

        except Exception as e:
            msg = str(e)
            if "Circular buffer" in msg or "buffer is empty" in msg:
                logger.debug("Live frame buffer empty (race condition, harmless)")
            else:
                logger.error("get_live_frame failed: %s", e)
            return None, None

    def is_streaming(self) -> bool:
        try:
            return self._core.is_sequence_running()
        except Exception:
            return False

    # --- Protected methods for subclass customization ---

    def _pre_snap_setup(self) -> None:
        """Hook for subclasses to do camera-specific setup before snap.

        Called after stopping any running sequence but before the actual
        snap_image() call. Default: no-op.
        """
        pass

    def delivers_full_16_bit(self) -> bool:
        """True when frames are debayered here: _debayer_image rescales them to 0..65535."""
        return self._should_debayer()

    def _should_debayer(self) -> bool:
        """Whether this camera needs Bayer-pattern debayering.

        Decided per detector, from config only:

        - ``requires_debayering`` when the detector block declares it. This
          key already existed and is what the Java side uses to size disk
          estimates (``AcquisitionSpaceCheck``); the Python simply was not
          reading it.
        - otherwise, the presence of ``bayer_pattern``.

        Absent both, the answer is no -- correct for the JAI 3-CCD prism,
        the Hamamatsu on OWS3, and every laser-scanning detector, without
        those classes having to say so.

        This used to test ``self._name == "MicroPublisher6"``, putting the
        decision in a hardcoded device name instead of the detector block --
        and disagreeing with that block, which declares
        ``device: QCamera`` and ``requires_debayering: true`` for the very
        same camera. Whether debayering happened therefore depended on what
        Micro-Manager called the device at runtime.
        """
        declared = self._detector_config.get("requires_debayering")
        if declared is None:
            return self._bayer_pattern is not None
        return bool(declared)

    def _debayer_image(self, pixels: np.ndarray) -> np.ndarray:
        """Apply Bayer-pattern debayering to raw sensor data.

        Args:
            pixels: Raw sensor data, shape (H, W) or (H, W, nch)

        Returns:
            Debayered RGB image, uint16
        """
        from microscope_imageprocessing.debayering import CPUDebayer

        # Both of these are physical properties of the sensor and both must
        # come from the detector config. The old `or "GRBG"` / `or 14`
        # fallbacks set the R/B channel order and the full-scale value for
        # every output pixel, on no evidence -- a wrong mosaic silently
        # swaps red and blue, and a wrong bit depth mis-scales the whole
        # frame. Neither produces an error, so neither is visible.
        pattern = self._bayer_pattern
        bit_depth = self._bit_depth
        if pattern is None:
            raise ValueError(
                f"Camera {self._name}: cannot debayer without 'bayer_pattern' in the "
                "detector config. A sensor's mosaic order cannot be guessed."
            )
        if bit_depth is None:
            raise ValueError(
                f"Camera {self._name}: 'bayer_pattern' is set to '{pattern}' but "
                "'bit_depth' is missing from the detector config. Debayering scales "
                "by the sensor's full-scale value, so it must be declared too."
            )

        debayerx = CPUDebayer(
            pattern=pattern,
            image_bit_clipmax=(2**bit_depth) - 1,
            image_dtype=np.uint16,
            convolution_mode="wrap",
        )

        pixels = debayerx.debayer(pixels)
        logger.debug("Before bit scaling: mean %s", pixels.mean((0, 1)))
        # Scale to 16-bit range
        pixels = ((pixels.astype(np.float32) / ((2**bit_depth) - 1)) * 65535).astype(np.uint16)
        pixels = np.clip(pixels, 0, 65535).astype(np.uint16)
        logger.debug("After bit scaling: mean %s", pixels.mean((0, 1)))
        return pixels

    def _set_debayer_mode_for_snap(self, color_off: bool) -> None:
        """Put the camera into raw-Bayer mode before a snap, and back after.

        Some Bayer cameras debayer in firmware by default and must be told
        to hand over the raw mosaic instead (the MicroPublisher 6 does this
        via a 'Color' property: OFF before the snap, ON after). That is a
        per-detector quirk, so it is declared per detector rather than
        matched on a hardcoded device name:

            raw_mode:
              property: Color
              raw_value: 'OFF'
              normal_value: 'ON'

        Absent, this is a no-op -- correct for a camera that already
        delivers the raw mosaic.
        """
        cfg = self._detector_config.get("raw_mode") or {}
        prop = cfg.get("property")
        if not prop:
            return
        raw_value = cfg.get("raw_value")
        normal_value = cfg.get("normal_value")
        if raw_value is None or normal_value is None:
            raise ValueError(
                f"Camera {self._name}: detector config 'raw_mode' sets property "
                f"'{prop}' but is missing raw_value and/or normal_value."
            )
        self._core.set_property(self._name, prop, raw_value if color_off else normal_value)

    def _reorder_channels(
        self, pixels: np.ndarray, nchannels: int, remove_alpha: bool = True
    ) -> np.ndarray:
        """Reorder channels from BGRA to RGB and optionally remove alpha.

        Args:
            pixels: Image array, possibly (H, W, 4) BGRA
            nchannels: Number of channels detected
            remove_alpha: Whether to strip the alpha channel

        Returns:
            Reordered image array
        """
        if nchannels > 1 and pixels.ndim == 3:
            pixels = pixels[:, :, ::-1]  # BGRA to ARGB
            if remove_alpha and pixels.shape[2] == 4 and self._name != "QCamera":
                pixels = pixels[:, :, 1:]  # Remove alpha -> RGB
        return pixels

    def _stop_streaming_before_snap(self) -> None:
        """Stop any running sequence or live mode before a snap."""
        if self._core.is_sequence_running():
            try:
                self._core.stop_sequence_acquisition()
                time.sleep(0.1)
                logger.debug("Stopped sequence acquisition via core before snap")
            except Exception as e:
                logger.warning("Failed to stop sequence via core: %s", e)
                if self._studio is not None:
                    try:
                        self._studio.live().set_live_mode(False)
                        time.sleep(0.1)
                    except Exception as e2:
                        logger.warning("Failed to stop live mode via studio: %s", e2)

    def _process_raw_image(self, pixels, width, height, nchannels, debayering="auto"):
        """Shared post-processing for raw pixel data from snap or live buffer.

        Handles debayering, channel reordering (BGRA->RGB), and alpha removal.

        Args:
            pixels: Raw pixel array from MM
            width: Image width in pixels
            height: Image height in pixels
            nchannels: Number of channels
            debayering: Debayering mode ("auto", True, False)

        Returns:
            Processed numpy array
        """
        # Reshape if flat
        if pixels.ndim == 1:
            if nchannels > 1:
                pixels = pixels.reshape(height, width, nchannels)
            else:
                pixels = pixels.reshape(height, width)

        # Determine debayering
        needs_debayer = False
        if debayering == "auto" or debayering:
            needs_debayer = self._should_debayer()

        if needs_debayer:
            return self._debayer_image(pixels)

        # Channel reordering
        return self._reorder_channels(pixels, nchannels)

    # --- Device properties ---

    def get_device_properties(self, scope: str = "used") -> Dict[str, Any]:
        """Get all device properties for this camera from MM.

        Args:
            scope: 'used' for current values, 'allowed' for possible values

        Returns:
            Dict of property_name -> value
        """
        props = {}
        try:
            prop_names = self._core.get_device_property_names(self._name)
            for i in range(prop_names.size()):
                name = prop_names.get(i)
                if scope == "allowed":
                    values = self._core.get_allowed_property_values(self._name, name)
                    props[name] = [values.get(j) for j in range(values.size())]
                else:
                    props[name] = self._core.get_property(self._name, name)
        except Exception as e:
            logger.warning("Failed to read camera properties: %s", e)
        return props
