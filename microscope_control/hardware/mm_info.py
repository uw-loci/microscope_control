"""Which Micro-Manager build the server is connected to.

Read once per connection and kept for the version block that the server writes
to its logs and sends to QuPath, so each session records the Micro-Manager
version, its folder, and the build date of every device adapter in use.
"""

import datetime
import logging
import platform
from pathlib import Path

logger = logging.getLogger(__name__)

_current: dict[str, str] = {}


def _install_root(exe: Path) -> str:
    """Micro-Manager folder for a running executable.

    Micro-Manager runs either as ImageJ.exe in its folder or as the bundled
    jre/bin/java.exe, so this climbs up to two levels to the folder holding
    MMCoreJ_wrap.dll.

    Returns:
        That folder, or the executable's own folder when none holds the library.
    """
    for folder in (exe.parent, exe.parent.parent, exe.parent.parent.parent):
        if (folder / "MMCoreJ_wrap.dll").is_file():
            return str(folder)
    return str(exe.parent)


def micromanager_install_dirs() -> list[str]:
    """Folders of the running Micro-Manager programs (Windows only).

    Returns:
        One folder per running Micro-Manager executable, without repeats;
        empty when none is found or the platform is not Windows.
    """
    if platform.system() != "Windows":
        return []
    import psutil

    dirs = []
    for proc in psutil.process_iter(["name"]):
        try:
            exe = proc.exe()
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
        if exe.find("Micro-Manager") > 0:
            folder = _install_root(Path(exe))
            if folder not in dirs:
                dirs.append(folder)
    return dirs


def _file_date(folder: str, name: str) -> str:
    """Modification time of ``folder/name`` as 'YYYY-MM-DD HH:MM', or why it is unknown."""
    path = Path(folder) / name
    try:
        stamp = path.stat().st_mtime
    except OSError as e:
        return f"unknown ({type(e).__name__})"
    return datetime.datetime.fromtimestamp(stamp).strftime("%Y-%m-%d %H:%M")


def _ask(label: str, call) -> str:
    """Run ``call`` and return its text, or 'could not read (...)' and log why."""
    try:
        return str(call())
    except Exception as e:
        logger.warning("Micro-Manager info: could not read %s: %s", label, e)
        return f"could not read ({type(e).__name__})"


def describe_micromanager(core, studio, install_dirs: list[str]) -> dict[str, str]:
    """Version, folder and adapter build dates of the connected Micro-Manager.

    Args:
        core: Pycromanager Core.
        studio: Pycromanager Studio.
        install_dirs: folders of the running Micro-Manager programs.

    Returns:
        Ordered mapping of label to ASCII text, ready for the version block.
    """
    info = {}
    info["Micro-Manager"] = _ask("application version", lambda: studio.compat().get_version())
    if len(install_dirs) == 1:
        info["Micro-Manager folder"] = install_dirs[0]
    elif install_dirs:
        info["Micro-Manager folder"] = "several running: " + "; ".join(install_dirs)
    else:
        info["Micro-Manager folder"] = "not found"
    info["MMCore"] = _ask("core version", core.get_version_info)
    info["MMCore API"] = _ask("API version", core.get_api_version_info)
    folder = install_dirs[0] if len(install_dirs) == 1 else None
    if folder:
        info["MMCoreJ_wrap.dll dated"] = _file_date(folder, "MMCoreJ_wrap.dll")

    try:
        devices = core.get_loaded_devices()
        labels = [devices.get(i) for i in range(devices.size())]
    except Exception as e:
        logger.warning("Micro-Manager info: could not list devices: %s", e)
        info["Devices"] = f"could not read ({type(e).__name__})"
        labels = []
    for label in labels:
        library = _ask(f"library of {label}", lambda: core.get_device_library(label))
        if not library or library.startswith("could not read"):
            continue  # the Core pseudo-device has no library
        description = _ask(f"description of {label}", lambda: core.get_device_description(label))
        text = f"{library} ({description})"
        if folder:
            text += f", mmgr_dal_{library}.dll dated " + _file_date(
                folder, f"mmgr_dal_{library}.dll"
            )
        info[f"Device {label}"] = text

    return {k: v.encode("ascii", "replace").decode("ascii") for k, v in info.items()}


def record_connection(core, studio) -> dict[str, str]:
    """Read and keep the Micro-Manager details for this connection, and log them.

    Args:
        core: Pycromanager Core.
        studio: Pycromanager Studio.

    Returns:
        The details now kept (see ``current``).
    """
    global _current
    _current = describe_micromanager(core, studio, micromanager_install_dirs())
    logger.info("=== Micro-Manager ===")
    for name, value in _current.items():
        logger.info("  %s: %s", name, value)
    return dict(_current)


def current() -> dict[str, str]:
    """Micro-Manager details of the latest connection; empty before the first one."""
    return dict(_current)
