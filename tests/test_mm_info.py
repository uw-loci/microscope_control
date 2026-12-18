"""Micro-Manager version, folder and adapter dates recorded at connection."""

import os

from microscope_control.hardware import mm_info


class _Vec:
    def __init__(self, items):
        self._items = list(items)

    def size(self):
        return len(self._items)

    def get(self, i):
        return self._items[i]


class _Core:
    def get_version_info(self):
        return "MMCore version 11.1.1"

    def get_api_version_info(self):
        return "Device API version 73, Module API version 10"

    def get_loaded_devices(self):
        return _Vec(["Flash4", "Core"])

    def get_device_library(self, label):
        return {"Flash4": "HamamatsuHam", "Core": ""}[label]

    def get_device_description(self, label):
        return "Hamamatsu device adapter 2.2.1.71"


class _Compat:
    def get_version(self):
        return "2.0.3 20261022"


class _Studio:
    def compat(self):
        return _Compat()


class _BrokenStudio:
    def compat(self):
        raise RuntimeError("no compat")


def test_describe_reads_versions_folder_and_adapter_dates(tmp_path):
    for name in ("MMCoreJ_wrap.dll", "mmgr_dal_HamamatsuHam.dll"):
        f = tmp_path / name
        f.write_bytes(b"")
        os.utime(f, (1792650000, 1792650000))
    info = mm_info.describe_micromanager(_Core(), _Studio(), [str(tmp_path)])
    assert info["Micro-Manager"] == "2.0.3 20261022"
    assert info["Micro-Manager folder"] == str(tmp_path)
    assert info["MMCore"] == "MMCore version 11.1.1"
    assert info["MMCore API"].startswith("Device API version 73")
    assert info["MMCoreJ_wrap.dll dated"][:4] == "2026"
    flash = info["Device Flash4"]
    assert flash.startswith("HamamatsuHam (Hamamatsu device adapter 2.2.1.71)")
    assert "mmgr_dal_HamamatsuHam.dll dated 2026-" in flash
    assert "Device Core" not in info


def test_describe_reports_unknowns_instead_of_failing():
    info = mm_info.describe_micromanager(_Core(), _BrokenStudio(), [])
    assert info["Micro-Manager"] == "could not read (RuntimeError)"
    assert info["Micro-Manager folder"] == "not found"
    assert "MMCoreJ_wrap.dll dated" not in info
    assert info["Device Flash4"] == "HamamatsuHam (Hamamatsu device adapter 2.2.1.71)"


def test_two_running_copies_are_both_named(tmp_path):
    info = mm_info.describe_micromanager(_Core(), _Studio(), ["C:\\a", "C:\\b"])
    assert info["Micro-Manager folder"] == "several running: C:\\a; C:\\b"
    assert "dated" not in info["Device Flash4"]


def test_record_connection_is_kept_for_the_version_block():
    kept = mm_info.record_connection(_Core(), _Studio())
    assert mm_info.current() == kept
    assert mm_info.current()["MMCore"] == "MMCore version 11.1.1"


def test_install_root_climbs_from_the_bundled_java(tmp_path):
    """Micro-Manager runs as <root>/jre/bin/java.exe; the adapters sit in <root>."""
    from microscope_control.hardware.mm_info import _install_root

    root = tmp_path / "Micro-Manager-2.0_20261026"
    (root / "jre" / "bin").mkdir(parents=True)
    (root / "MMCoreJ_wrap.dll").write_text("x")
    assert _install_root(root / "jre" / "bin" / "java.exe") == str(root)
    assert _install_root(root / "ImageJ.exe") == str(root)


def test_install_root_keeps_the_exe_folder_when_no_core_library(tmp_path):
    from microscope_control.hardware.mm_info import _install_root

    (tmp_path / "bin").mkdir()
    assert _install_root(tmp_path / "bin" / "java.exe") == str(tmp_path / "bin")
