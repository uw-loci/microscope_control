"""Motorized objective change: retract, turn the turret, then return to focus or stay retracted.

Config keys:

- ``obj_slider``: ``[device, property]`` that selects the turret position (e.g.
  ``[Nosepiece, Label]``). Required for a change by objective id.
- ``hardware.objectives[].turret_label``: the turret position holding that objective. Required
  for the target of a change by objective id.
- ``hardware.objectives[].immersion``: ``air``, ``water`` or ``oil``.
- ``hardware.objectives[].focus_offset_um`` (optional): parfocal offset. Z returns to
  (Z before the change) + (target offset - previous offset) only when both objectives have one.
- The safe retract: ``stage.z_stage``, ``stage.focus.retract_sign`` (``positive`` or
  ``negative``, the Z direction away from the sample), ``stage.focus.objective_change_z_um``
  (the Z to retract to before the turret turns) inside ``stage.limits.z_um``.
- ``stage.focus.objective_change_z_tolerance_um`` (optional): how far short of the retract Z the
  drive may read back and still count as retracted, measured from the drive's own readback at
  the rig. Absent (or invalid, which is reported): Z is compared exactly.

A missing obj_slider, target, turret_label or invalid immersion refuses the change and nothing
moves. A safe retract that is not usable does not refuse: nothing moves until a person confirms
that every objective clears the slide (``clearance_confirmed``); the turret then turns and Z is
not moved at all. A caller with no person present (``pause_for_medium`` False) is refused.
"""

from __future__ import annotations

import logging
import math
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

IMMERSIONS = ("air", "water", "oil")
RETRACT_SIGNS = ("positive", "negative")


class ObjectiveChangeRefused(Exception):
    """The change was refused before anything moved."""


class ObjectiveChangeFailed(Exception):
    """The change failed after something may have moved.

    Attributes:
        retracted: True when Z is known to be at or beyond the retract Z.
        z_um: the last Z read or commanded, or None when unknown.
        turret_label: the turret label last read, or None when unknown.
    """

    def __init__(self, message: str, retracted: bool, z_um: Optional[float], turret_label):
        super().__init__(message)
        self.retracted = retracted
        self.z_um = z_um
        self.turret_label = turret_label


@dataclass
class ObjectiveChangeResult:
    """What a change did and where it left the scope.

    status: ``changed``; ``already_in_place``; ``medium_needed`` (the turret has not turned,
    waiting for the user to add or clean immersion medium; Z retracted when the retract is
    usable); ``confirm_needed`` (no usable safe retract: nothing moved, waiting for a person to
    confirm that every objective clears the slide).
    """

    status: str
    objective_id: Optional[str]
    previous_objective_id: Optional[str]
    from_immersion: Optional[str]
    to_immersion: Optional[str]
    z_um: Optional[float]
    z_before_um: Optional[float]
    retracted: bool
    message: str
    medium_change: bool = False
    retract_usable: bool = True
    retract_z_um: Optional[float] = None
    retract_problems: List[str] = field(default_factory=list)
    retract_sign: Optional[str] = None
    profile_applied: Optional[str] = None
    profile_message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _Plan:
    device: Optional[str]
    prop: Optional[str]
    z_device: Optional[str]
    retract_sign: Optional[str]
    retract_z: Optional[float]
    z_low: Optional[float]
    z_high: Optional[float]
    objectives: Dict[str, dict]
    by_label: Dict[str, str]
    target_id: Optional[str]
    retract_problems: List[str]
    retract_tolerance: Optional[float] = None
    tolerance_problem: Optional[str] = None

    @property
    def retract_usable(self) -> bool:
        return not self.retract_problems


def _number(value) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _as_list(values) -> List[str]:
    if values is None:
        return []
    try:
        return [str(v) for v in values]
    except TypeError:
        return [str(values.get(i)) for i in range(int(values.size()))]


def preset_changes_device(core, group: str, preset: str, device: str, prop: str) -> Optional[bool]:
    """Whether applying a Micro-Manager preset would change ``device.prop``.

    Returns:
        True or False from the preset's settings and the property's current value; None when
        the preset's settings (or the current value) cannot be read.
    """
    try:
        data = core.get_config_data(group, preset)
        settings = [data.get_setting(i) for i in range(int(data.size()))]
        for setting in settings:
            if (
                str(setting.get_device_label()) == device
                and str(setting.get_property_name()) == prop
            ):
                return str(setting.get_property_value()) != str(core.get_property(device, prop))
        return False
    except Exception as exc:
        logger.info("Settings of preset [%s] '%s' not readable: %s", group, preset, exc)
        return None


def plan_objective_change(
    settings: dict, target_id: Optional[str], *, by_label: bool = True
) -> _Plan:
    """Check every config value the change needs.

    Args:
        settings: the scope config.
        target_id: objective id, or None when a preset names no configured objective.
        by_label: the turret is turned to the target's turret_label (OBJSWAP), so obj_slider,
            the target and its turret_label are required. False for a Micro-Manager preset.

    Returns:
        the plan; ``retract_problems`` lists why the safe retract is not usable.

    Raises:
        ObjectiveChangeRefused: naming every missing or invalid key that refuses the change.
    """
    problems: List[str] = []
    slider = settings.get("obj_slider")
    if not (
        isinstance(slider, (list, tuple))
        and len(slider) == 2
        and all(isinstance(s, str) and s for s in slider)
    ):
        if by_label:
            problems.append(
                "obj_slider is not set (expected [device, property], e.g. [Nosepiece, Label])"
            )
        slider = (None, None)

    retract_problems: List[str] = []
    stage = settings.get("stage") or {}
    z_device = stage.get("z_stage")
    if not z_device:
        retract_problems.append("stage.z_stage is not set")
    focus = stage.get("focus") or {}
    sign = focus.get("retract_sign")
    if sign not in RETRACT_SIGNS:
        retract_problems.append("stage.focus.retract_sign is not set to positive or negative")
    z_lim = ((stage.get("limits") or {}).get("z_um")) or {}
    low, high = _number(z_lim.get("low")), _number(z_lim.get("high"))
    if low is None or high is None:
        retract_problems.append("stage.limits.z_um low/high are not set")
    else:
        low, high = min(low, high), max(low, high)
    retract_z = _number(focus.get("objective_change_z_um"))
    if retract_z is None:
        retract_problems.append(
            "stage.focus.objective_change_z_um is not set (the Z to retract to before the turret turns)"
        )
    elif low is not None and not (low <= retract_z <= high):
        retract_problems.append(
            f"stage.focus.objective_change_z_um {retract_z} is outside stage.limits.z_um [{low}, {high}]"
        )

    tolerance = None
    tolerance_problem = None
    raw_tolerance = focus.get("objective_change_z_tolerance_um")
    if raw_tolerance is not None:
        tolerance = _number(raw_tolerance)
        if tolerance is None or tolerance < 0:
            tolerance = None
            tolerance_problem = (
                f"stage.focus.objective_change_z_tolerance_um {raw_tolerance!r} is not a "
                "non-negative number, so Z was compared exactly"
            )
            logger.warning(tolerance_problem)

    objectives: Dict[str, dict] = {}
    for obj in (settings.get("hardware") or {}).get("objectives") or []:
        if isinstance(obj, dict) and obj.get("id"):
            objectives[str(obj["id"])] = obj
    labels: Dict[str, str] = {}
    for oid, obj in objectives.items():
        label = obj.get("turret_label")
        if label in (None, ""):
            continue
        label = str(label)
        if label in labels:
            problems.append(
                f"objectives {labels[label]} and {oid} have the same turret_label '{label}'"
            )
        labels[label] = oid

    target = objectives.get(target_id) if target_id else None
    if target is None:
        if by_label:
            problems.append(f"objective '{target_id}' is not in hardware.objectives")
    else:
        if by_label and target.get("turret_label") in (None, ""):
            problems.append(
                f"hardware.objectives[{target_id}].turret_label is not set (which turret position holds it)"
            )
        imm = target.get("immersion")
        if by_label and imm not in IMMERSIONS:
            problems.append(
                f"hardware.objectives[{target_id}].immersion is not set to air, water or oil"
            )
        elif imm is not None and imm not in IMMERSIONS:
            problems.append(
                f"hardware.objectives[{target_id}].immersion {imm!r} is not air, water or oil"
            )
        offset = target.get("focus_offset_um")
        if offset is not None and _number(offset) is None:
            problems.append(f"hardware.objectives[{target_id}].focus_offset_um is not a number")

    if problems:
        raise ObjectiveChangeRefused("Objective change refused: " + "; ".join(problems))
    return _Plan(
        device=slider[0],
        prop=slider[1],
        z_device=z_device,
        retract_sign=sign,
        retract_z=retract_z,
        z_low=low,
        z_high=high,
        objectives=objectives,
        by_label=labels,
        target_id=target_id if target is not None else None,
        retract_problems=retract_problems,
        retract_tolerance=tolerance,
        tolerance_problem=tolerance_problem,
    )


def _is_retracted(plan: _Plan, z: float) -> bool:
    if plan.retract_sign == "negative":
        return z <= plan.retract_z
    return z >= plan.retract_z


def away_from_sample_text(retract_sign: Optional[str]) -> str:
    """Which way Z moves the objective away from the sample, from stage.focus.retract_sign."""
    if retract_sign == "negative":
        return "On this microscope, a lower Z moves the objective away from the sample."
    if retract_sign == "positive":
        return "On this microscope, a higher Z moves the objective away from the sample."
    return (
        "Which way Z moves the objective away from the sample is not configured "
        "(stage.focus.retract_sign); find out before moving the focus."
    )


def _clearance_text(plan: "_Plan", target_desc: str) -> str:
    return (
        f"No usable safe retract Z ({'; '.join(plan.retract_problems)}), so Z will not be moved. "
        "Move the focus by hand, away from the sample, until every objective clears the slide and "
        f"holder, then confirm to turn the turret to {target_desc}. "
        + away_from_sample_text(plan.retract_sign if plan.retract_sign in RETRACT_SIGNS else None)
    )


def _immersion_text(from_imm, to_imm, from_desc: str, target_desc: str) -> str:
    if from_imm is None:
        return (
            f"the objective now in place ({from_desc}) is not known, so its immersion is not known"
            + (f"; {target_desc} uses {to_imm}" if to_imm else "")
        )
    if to_imm is None:
        return f"the immersion of {target_desc} is not configured"
    return f"immersion changes from {from_imm} to {to_imm}"


def change_objective(
    core,
    settings: dict,
    target_id: Optional[str],
    *,
    medium_confirmed: bool = False,
    pause_for_medium: bool = False,
    clearance_confirmed: bool = False,
    z_before_um: Optional[float] = None,
    lock=None,
    turn: Optional[Callable[[], None]] = None,
    turn_description: Optional[str] = None,
    preview: bool = False,
) -> ObjectiveChangeResult:
    """Change the objective: retract Z, turn the turret, then return to focus or stay retracted.

    Without a usable safe retract nothing moves until a person confirms the objectives clear the
    slide (``clearance_confirmed``); the turret then turns and Z is never commanded.

    Args:
        core: Micro-Manager core.
        settings: the scope config.
        target_id: objective id from ``hardware.objectives``; with ``turn`` it may be None.
        medium_confirmed: the user has added or cleaned the immersion medium.
        pause_for_medium: a person can be asked. An immersion change then stops with status
            ``medium_needed``, and a missing safe retract with ``confirm_needed``. Without it,
            both are refused before anything moves.
        clearance_confirmed: a person has moved the focus by hand, away from the sample, so every
            objective clears the slide;
            only honored with ``pause_for_medium``.
        z_before_um: the Z before the change, when an earlier call already retracted.
        lock: held for the whole motion (the stage lock).
        turn: turns the turret instead of setting obj_slider to the target's turret_label (a
            Micro-Manager preset). The caller has checked that it changes the turret.
        turn_description: what ``turn`` does, for messages.
        preview: move nothing; return status ``confirm_needed`` describing what the change would
            do (retract or not, immersion), for a person to confirm first.

    Returns:
        ObjectiveChangeResult.

    Raises:
        ObjectiveChangeRefused: nothing moved.
        ObjectiveChangeFailed: something moved; the exception says where the scope is.
    """
    plan = plan_objective_change(settings, target_id, by_label=turn is None)
    target = plan.objectives.get(target_id) if target_id else None
    target_label = (
        str(target["turret_label"])
        if target is not None and target.get("turret_label") not in (None, "")
        else None
    )
    to_imm = target.get("immersion") if target is not None else None
    target_desc = target_id or turn_description or "the new objective"

    with lock if lock is not None else nullcontext():
        current_label = None
        if plan.device:
            try:
                current_label = str(core.get_property(plan.device, plan.prop))
            except Exception as e:
                if turn is None:
                    raise ObjectiveChangeRefused(
                        f"Objective change refused: could not read {plan.device}.{plan.prop}: {e}"
                    ) from e
                logger.warning("Could not read %s.%s: %s", plan.device, plan.prop, e)
        if turn is None:
            try:
                allowed = _as_list(core.get_allowed_property_values(plan.device, plan.prop))
            except Exception as e:
                logger.warning(
                    "Could not read the allowed %s.%s values: %s", plan.device, plan.prop, e
                )
                allowed = []
            if allowed and target_label not in allowed:
                raise ObjectiveChangeRefused(
                    f"Objective change refused: turret_label '{target_label}' of {target_id} is not a "
                    f"{plan.device}.{plan.prop} value ({', '.join(allowed)})"
                )

        from_id = plan.by_label.get(current_label) if current_label is not None else None
        from_obj = plan.objectives.get(from_id) if from_id else None
        from_imm = from_obj.get("immersion") if from_obj else None
        if from_imm not in IMMERSIONS:
            from_imm = None
        from_desc = (
            f"{plan.device} '{current_label}'" if current_label is not None else "turret not read"
        )

        def result(status, z_um, z_before, retracted, message, medium_change=False):
            return ObjectiveChangeResult(
                status=status,
                objective_id=target_id,
                previous_objective_id=from_id,
                from_immersion=from_imm,
                to_immersion=to_imm,
                z_um=z_um,
                z_before_um=z_before,
                retracted=retracted,
                message=message,
                medium_change=medium_change,
                retract_usable=plan.retract_usable,
                retract_z_um=plan.retract_z if plan.retract_usable else None,
                retract_problems=list(plan.retract_problems),
                retract_sign=plan.retract_sign if plan.retract_sign in RETRACT_SIGNS else None,
            )

        if turn is None and current_label == target_label:
            logger.info("Objective %s is already in place (%s)", target_id, current_label)
            return result(
                "already_in_place",
                None,
                None,
                False,
                f"{target_id} is already in place; nothing moved.",
            )

        medium_change = from_imm is None or to_imm is None or from_imm != to_imm
        change_text = _immersion_text(from_imm, to_imm, from_desc, target_desc)
        if preview:
            z_read = _read_z_without_moving(core, plan)
            if plan.retract_usable:
                message = (
                    f"Z will retract to {plan.retract_z} um, away from the sample, then the turret "
                    f"turns to {target_desc}."
                )
            else:
                message = _clearance_text(plan, target_desc)
            if medium_change:
                message += f" Also: {change_text}; add or clean the medium before confirming."
            return result("confirm_needed", z_read, None, False, message, medium_change)
        if medium_change and not medium_confirmed and not pause_for_medium:
            raise ObjectiveChangeRefused(
                f"Objective change refused: {change_text}. A person has to add or clean the "
                "immersion medium; change objectives from QPSC's Change Objective dialog."
            )
        if not plan.retract_usable and not (clearance_confirmed and pause_for_medium):
            reason = "; ".join(plan.retract_problems)
            if not pause_for_medium:
                raise ObjectiveChangeRefused(
                    f"Objective change refused: no usable safe retract Z ({reason}), and no person "
                    "is present to confirm that every objective clears the slide. Set "
                    "stage.focus.objective_change_z_um, or change objectives from QPSC."
                )
            z_read = _read_z_without_moving(core, plan)
            message = _clearance_text(plan, target_desc)
            if medium_change:
                message += f" Also: {change_text}; add or clean the medium before confirming."
            return result("confirm_needed", z_read, z_before_um, False, message, medium_change)

        if not plan.retract_usable:
            return _turn_without_retract(
                core,
                plan,
                target_id,
                target_label,
                turn,
                target_desc,
                change_text,
                medium_change,
                medium_confirmed,
                current_label,
                result,
            )

        original_focus = None
        retracted = False
        z_now: Optional[float] = None
        label_now: Optional[str] = current_label
        moving_to_focus = False
        try:
            original_focus = core.get_focus_device()
            if original_focus != plan.z_device:
                core.set_focus_device(plan.z_device)
            z_read = _number(core.get_position())
            z_now = z_read
            if z_before_um is None:
                z_before_um = z_read
            if z_read is None or not _is_retracted(plan, z_read):
                logger.info("Objective change: retracting Z to %.2f um", plan.retract_z)
                core.set_position(plan.retract_z)
                core.wait_for_device(plan.z_device)
                z_now = None
                z_now = _number(core.get_position())
                problem = _retract_readback_problem(plan, z_now)
                if problem:
                    raise RuntimeError(problem)
            retracted = True

            if medium_change and not medium_confirmed:
                return result(
                    "medium_needed",
                    z_now,
                    z_before_um,
                    True,
                    f"Z is retracted and {from_desc} is still in place: {change_text}. "
                    "Add or clean the immersion medium, then confirm to turn the turret.",
                    True,
                )

            label_now = None
            _turn(core, plan, target_label, turn, target_desc)
            label_now = _verify_turn(core, plan, target_label)

            from_off = _number(from_obj.get("focus_offset_um")) if from_obj else None
            to_off = _number(target.get("focus_offset_um")) if target is not None else None
            if from_off is None or to_off is None or z_before_um is None:
                missing = [
                    oid
                    for oid, off in ((from_id or from_desc, from_off), (target_desc, to_off))
                    if off is None
                ]
                note = (
                    f"no focus_offset_um for {', '.join(missing)}"
                    if missing
                    else "the Z before the change is not known"
                )
                message = (
                    f"{target_desc} is in place; Z stays retracted at {z_now} um ({note}). Refocus."
                )
            else:
                target_z = z_before_um + (to_off - from_off)
                if not (plan.z_low <= target_z <= plan.z_high):
                    message = (
                        f"{target_desc} is in place; Z stays retracted at {z_now} um: the return Z "
                        f"{target_z} is outside stage.limits.z_um [{plan.z_low}, {plan.z_high}]. Refocus."
                    )
                else:
                    moving_to_focus = True
                    core.set_position(target_z)
                    core.wait_for_device(plan.z_device)
                    moving_to_focus = False
                    z_now = target_z
                    retracted = _is_retracted(plan, target_z)
                    message = (
                        f"{target_desc} is in place; Z moved to {target_z} um by the focus offsets."
                    )
            logger.info("Objective change done: %s", message)
            return result("changed", z_now, z_before_um, retracted, message, medium_change)
        except ObjectiveChangeRefused:
            raise
        except Exception as e:
            if moving_to_focus:
                try:
                    core.set_position(plan.retract_z)
                    core.wait_for_device(plan.z_device)
                    z_now = plan.retract_z
                    retracted = True
                except Exception as back:
                    logger.error("Objective change: moving back to the retract Z failed: %s", back)
                    retracted = False
                    z_now = None
            if label_now is None:
                label_now = _read_label(core, plan)
            where = (
                f"Z is retracted at {z_now} um"
                if retracted
                else "Z may NOT be retracted (position "
                + (f"{z_now} um" if z_now is not None else "unknown")
                + ")"
            )
            msg = f"Objective change to {target_desc} failed: {e}. {where}; {_turret_text(plan, label_now)}."
            logger.error(msg)
            raise ObjectiveChangeFailed(msg, retracted, z_now, label_now) from e
        finally:
            if original_focus and original_focus != plan.z_device:
                try:
                    core.set_focus_device(original_focus)
                except Exception as e:
                    logger.error("Could not restore the focus device %s: %s", original_focus, e)


def _retract_readback_problem(plan: "_Plan", z: Optional[float]) -> Optional[str]:
    """Why the Z read back after the retract does not count as retracted, or None when it does."""
    if z is None:
        return f"Z could not be read after the retract to {plan.retract_z} um; the turret was not turned"
    if _is_retracted(plan, z):
        return None
    short = abs(z - plan.retract_z)
    tol = plan.retract_tolerance
    if tol is not None and short <= tol:
        return None
    text = (
        f"Z reads {z} um after the retract to {plan.retract_z} um, {short:.3f} um short of it "
        "toward the sample; the turret was not turned"
    )
    if plan.tolerance_problem:
        text += f" ({plan.tolerance_problem})"
    elif tol is None:
        text += (
            ". If the drive only settles this close to its target, set "
            "stage.focus.objective_change_z_tolerance_um from its readback measured at the rig"
        )
    else:
        text += f": more than stage.focus.objective_change_z_tolerance_um ({tol} um)"
    return text


def _read_z_without_moving(core, plan: _Plan) -> Optional[float]:
    """The focus position, read only when the active focus device is the configured one."""
    try:
        if plan.z_device and core.get_focus_device() != plan.z_device:
            return None
        return _number(core.get_position())
    except Exception as e:
        logger.warning("Could not read Z: %s", e)
        return None


def _read_label(core, plan: _Plan) -> Optional[str]:
    if not plan.device:
        return None
    try:
        return str(core.get_property(plan.device, plan.prop))
    except Exception:
        return None


def _turret_text(plan: _Plan, label: Optional[str]) -> str:
    if not plan.device:
        return "turret position not read (obj_slider is not set)"
    return f"{plan.device} reads '{label}'" if label else f"{plan.device} position unknown"


def _turn(core, plan: _Plan, target_label, turn, target_desc) -> None:
    if turn is not None:
        logger.info("Objective change: turning the turret (%s)", target_desc)
        turn()
        return
    logger.info("Objective change: %s.%s -> %s", plan.device, plan.prop, target_label)
    core.set_property(plan.device, plan.prop, target_label)
    core.wait_for_device(plan.device)


def _verify_turn(core, plan: _Plan, target_label) -> Optional[str]:
    """Reads the turret back; raises when it is not on the target's label."""
    if not plan.device or target_label is None:
        return None
    label_now = str(core.get_property(plan.device, plan.prop))
    if label_now != target_label:
        raise RuntimeError(
            f"{plan.device} reports '{label_now}' after being set to '{target_label}'"
        )
    return label_now


def _turn_without_retract(
    core,
    plan,
    target_id,
    target_label,
    turn,
    target_desc,
    change_text,
    medium_change,
    medium_confirmed,
    current_label,
    result,
) -> ObjectiveChangeResult:
    """A person has confirmed the objectives clear the slide: turn the turret, never touch Z."""
    z_read = _read_z_without_moving(core, plan)
    if medium_change and not medium_confirmed:
        return result(
            "medium_needed",
            z_read,
            None,
            False,
            f"The turret has not turned and Z was not moved: {change_text}. Add or clean the "
            "immersion medium, then confirm to turn the turret.",
            True,
        )
    label_now = current_label
    try:
        label_now = None
        _turn(core, plan, target_label, turn, target_desc)
        label_now = _verify_turn(core, plan, target_label)
    except Exception as e:
        if label_now is None:
            label_now = _read_label(core, plan)
        msg = (
            f"Objective change to {target_desc} failed: {e}. Z was not moved by the change "
            f"(no safe retract Z); {_turret_text(plan, label_now)}."
        )
        logger.error(msg)
        raise ObjectiveChangeFailed(msg, False, z_read, label_now) from e
    message = (
        f"{target_desc} is in place. Z was not moved (no safe retract Z is configured: "
        f"{'; '.join(plan.retract_problems)}); refocus."
    )
    logger.info("Objective change done without a retract: %s", message)
    return result("changed", z_read, None, False, message, medium_change)
