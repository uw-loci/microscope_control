"""Motorized objective change: retract, turn the turret, then return to focus or stay retracted.

Config keys (all required unless marked optional; a missing one refuses the change and
nothing moves):

- ``obj_slider``: ``[device, property]`` that selects the turret position (e.g.
  ``[Nosepiece, Label]``).
- ``stage.z_stage``: the focus drive moved for the retract.
- ``stage.focus.retract_sign``: ``positive`` or ``negative``, the Z direction that moves the
  objective away from the sample.
- ``stage.focus.objective_change_z_um``: the Z to retract to before the turret turns.
- ``stage.limits.z_um``: ``low`` and ``high``; every Z this module commands lies inside.
- ``hardware.objectives[].turret_label``: the turret position holding that objective.
- ``hardware.objectives[].immersion``: ``air``, ``water`` or ``oil``.
- ``hardware.objectives[].focus_offset_um`` (optional): parfocal offset. Z returns to
  (Z before the change) + (target offset - previous offset) only when both objectives have one.
"""

from __future__ import annotations

import logging
import math
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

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

    status: ``changed``, ``already_in_place`` or ``medium_needed`` (retracted, turret not
    turned, waiting for the user to add or clean immersion medium).
    """

    status: str
    objective_id: str
    previous_objective_id: Optional[str]
    from_immersion: Optional[str]
    to_immersion: str
    z_um: Optional[float]
    z_before_um: Optional[float]
    retracted: bool
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _Plan:
    device: str
    prop: str
    z_device: str
    retract_sign: str
    retract_z: float
    z_low: float
    z_high: float
    objectives: Dict[str, dict]
    by_label: Dict[str, str]
    target_id: str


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


def plan_objective_change(settings: dict, target_id: str) -> _Plan:
    """Check every config value the change needs.

    Raises:
        ObjectiveChangeRefused: naming every missing or invalid key.
    """
    problems: List[str] = []
    slider = settings.get("obj_slider")
    if not (
        isinstance(slider, (list, tuple))
        and len(slider) == 2
        and all(isinstance(s, str) and s for s in slider)
    ):
        problems.append(
            "obj_slider is not set (expected [device, property], e.g. [Nosepiece, Label])"
        )
        slider = (None, None)

    stage = settings.get("stage") or {}
    z_device = stage.get("z_stage")
    if not z_device:
        problems.append("stage.z_stage is not set")
    focus = stage.get("focus") or {}
    sign = focus.get("retract_sign")
    if sign not in RETRACT_SIGNS:
        problems.append("stage.focus.retract_sign is not set to positive or negative")
    z_lim = ((stage.get("limits") or {}).get("z_um")) or {}
    low, high = _number(z_lim.get("low")), _number(z_lim.get("high"))
    if low is None or high is None:
        problems.append("stage.limits.z_um low/high are not set")
    else:
        low, high = min(low, high), max(low, high)
    retract_z = _number(focus.get("objective_change_z_um"))
    if retract_z is None:
        problems.append(
            "stage.focus.objective_change_z_um is not set (the Z to retract to before the turret turns)"
        )
    elif low is not None and not (low <= retract_z <= high):
        problems.append(
            f"stage.focus.objective_change_z_um {retract_z} is outside stage.limits.z_um [{low}, {high}]"
        )

    objectives: Dict[str, dict] = {}
    for obj in (settings.get("hardware") or {}).get("objectives") or []:
        if isinstance(obj, dict) and obj.get("id"):
            objectives[str(obj["id"])] = obj
    by_label: Dict[str, str] = {}
    for oid, obj in objectives.items():
        label = obj.get("turret_label")
        if label in (None, ""):
            continue
        label = str(label)
        if label in by_label:
            problems.append(
                f"objectives {by_label[label]} and {oid} have the same turret_label '{label}'"
            )
        by_label[label] = oid

    target = objectives.get(target_id)
    if target is None:
        problems.append(f"objective '{target_id}' is not in hardware.objectives")
    else:
        if target.get("turret_label") in (None, ""):
            problems.append(
                f"hardware.objectives[{target_id}].turret_label is not set (which turret position holds it)"
            )
        if target.get("immersion") not in IMMERSIONS:
            problems.append(
                f"hardware.objectives[{target_id}].immersion is not set to air, water or oil"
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
        by_label=by_label,
        target_id=target_id,
    )


def _is_retracted(plan: _Plan, z: float) -> bool:
    if plan.retract_sign == "negative":
        return z <= plan.retract_z
    return z >= plan.retract_z


def change_objective(
    core,
    settings: dict,
    target_id: str,
    *,
    medium_confirmed: bool = False,
    pause_for_medium: bool = False,
    z_before_um: Optional[float] = None,
    lock=None,
) -> ObjectiveChangeResult:
    """Change to ``target_id``: retract Z, turn the turret, then return to focus or stay retracted.

    Args:
        core: Micro-Manager core.
        settings: the scope config.
        target_id: objective id from ``hardware.objectives``.
        medium_confirmed: the user has added or cleaned the immersion medium.
        pause_for_medium: a person can be asked; an immersion change stops after the retract
            with status ``medium_needed``. Without it (and without ``medium_confirmed``) an
            immersion change is refused before anything moves.
        z_before_um: the Z before the change, when an earlier call already retracted.
        lock: held for the whole motion (the stage lock).

    Returns:
        ObjectiveChangeResult.

    Raises:
        ObjectiveChangeRefused: nothing moved.
        ObjectiveChangeFailed: something moved; the exception says where the scope is.
    """
    plan = plan_objective_change(settings, target_id)
    target = plan.objectives[target_id]
    target_label = str(target["turret_label"])
    to_imm = target["immersion"]

    with lock if lock is not None else nullcontext():
        try:
            current_label = str(core.get_property(plan.device, plan.prop))
        except Exception as e:
            raise ObjectiveChangeRefused(
                f"Objective change refused: could not read {plan.device}.{plan.prop}: {e}"
            ) from e
        try:
            allowed = _as_list(core.get_allowed_property_values(plan.device, plan.prop))
        except Exception as e:
            logger.warning("Could not read the allowed %s.%s values: %s", plan.device, plan.prop, e)
            allowed = []
        if allowed and target_label not in allowed:
            raise ObjectiveChangeRefused(
                f"Objective change refused: turret_label '{target_label}' of {target_id} is not a "
                f"{plan.device}.{plan.prop} value ({', '.join(allowed)})"
            )

        from_id = plan.by_label.get(current_label)
        from_obj = plan.objectives.get(from_id) if from_id else None
        from_imm = from_obj.get("immersion") if from_obj else None
        if from_imm not in IMMERSIONS:
            from_imm = None

        if current_label == target_label:
            logger.info("Objective %s is already in place (%s)", target_id, current_label)
            return ObjectiveChangeResult(
                status="already_in_place",
                objective_id=target_id,
                previous_objective_id=from_id,
                from_immersion=from_imm,
                to_immersion=to_imm,
                z_um=None,
                z_before_um=None,
                retracted=False,
                message=f"{target_id} is already in place; nothing moved.",
            )

        medium_change = from_imm is None or from_imm != to_imm
        if from_imm is None:
            change_text = (
                f"the objective now in place ({plan.device} '{current_label}') is not known, "
                f"so its immersion is not known; {target_id} uses {to_imm}"
            )
        else:
            change_text = f"immersion changes from {from_imm} to {to_imm}"
        if medium_change and not medium_confirmed and not pause_for_medium:
            raise ObjectiveChangeRefused(
                f"Objective change refused: {change_text}. A person has to add or clean the "
                "immersion medium; change objectives from QPSC's Change Objective dialog."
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
                z_now = plan.retract_z
            retracted = True

            if medium_change and not medium_confirmed:
                return ObjectiveChangeResult(
                    status="medium_needed",
                    objective_id=target_id,
                    previous_objective_id=from_id,
                    from_immersion=from_imm,
                    to_immersion=to_imm,
                    z_um=z_now,
                    z_before_um=z_before_um,
                    retracted=True,
                    message=(
                        f"Z is retracted and {current_label} is still in place: {change_text}. "
                        "Add or clean the immersion medium, then confirm to turn the turret."
                    ),
                )

            logger.info("Objective change: %s.%s -> %s", plan.device, plan.prop, target_label)
            label_now = None
            core.set_property(plan.device, plan.prop, target_label)
            core.wait_for_device(plan.device)
            label_now = str(core.get_property(plan.device, plan.prop))
            if label_now != target_label:
                raise RuntimeError(
                    f"{plan.device} reports '{label_now}' after being set to '{target_label}'"
                )

            from_off = _number(from_obj.get("focus_offset_um")) if from_obj else None
            to_off = _number(target.get("focus_offset_um"))
            if from_off is None or to_off is None or z_before_um is None:
                missing = [
                    oid
                    for oid, off in ((from_id or current_label, from_off), (target_id, to_off))
                    if off is None
                ]
                note = (
                    f"no focus_offset_um for {', '.join(missing)}"
                    if missing
                    else "the Z before the change is not known"
                )
                message = (
                    f"{target_id} is in place; Z stays retracted at {z_now} um ({note}). Refocus."
                )
            else:
                target_z = z_before_um + (to_off - from_off)
                if not (plan.z_low <= target_z <= plan.z_high):
                    message = (
                        f"{target_id} is in place; Z stays retracted at {z_now} um: the return Z "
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
                        f"{target_id} is in place; Z moved to {target_z} um by the focus offsets."
                    )
            logger.info("Objective change done: %s", message)
            return ObjectiveChangeResult(
                status="changed",
                objective_id=target_id,
                previous_objective_id=from_id,
                from_immersion=from_imm,
                to_immersion=to_imm,
                z_um=z_now,
                z_before_um=z_before_um,
                retracted=retracted,
                message=message,
            )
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
                try:
                    label_now = str(core.get_property(plan.device, plan.prop))
                except Exception:
                    label_now = None
            where = (
                f"Z is retracted at {z_now} um"
                if retracted
                else "Z may NOT be retracted (position "
                + (f"{z_now} um" if z_now is not None else "unknown")
                + ")"
            )
            turret = (
                f"{plan.device} reads '{label_now}'"
                if label_now
                else f"{plan.device} position unknown"
            )
            msg = f"Objective change to {target_id} failed: {e}. {where}; {turret}."
            logger.error(msg)
            raise ObjectiveChangeFailed(msg, retracted, z_now, label_now) from e
        finally:
            if original_focus and original_focus != plan.z_device:
                try:
                    core.set_focus_device(original_focus)
                except Exception as e:
                    logger.error("Could not restore the focus device %s: %s", original_focus, e)
