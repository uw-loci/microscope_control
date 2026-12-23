"""Motorized objective change, driven against a fake Micro-Manager core.

The real config_OWS3.yml is loaded from the microscope_configurations repository (a sibling
checkout, or the folder named by QPSC_CONFIGS_DIR). Its objective-change values are not
measured yet, so the swap must refuse; the tests that drive a swap overlay TEST-ONLY values
(``TEST_ONLY_RIG_VALUES`` below) on an in-memory copy. Those numbers are made up for the test
and are not the rig's.
"""

import copy
import os
from pathlib import Path

import pytest
import yaml

from microscope_control.hardware.objective_change import (
    ObjectiveChangeFailed,
    ObjectiveChangeRefused,
    change_objective,
    plan_objective_change,
)
from microscope_control.hardware.pycromanager import PycromanagerHardware


def _configs_dir() -> Path:
    env = os.environ.get("QPSC_CONFIGS_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "microscope_configurations"


OWS3_PATH = _configs_dir() / "config_OWS3.yml"

pytestmark = pytest.mark.skipif(
    not OWS3_PATH.exists(),
    reason=f"microscope_configurations not found at {OWS3_PATH}; set QPSC_CONFIGS_DIR",
)

# TEST-ONLY values, invented for these tests. They are NOT the OWS3 rig's values.
TEST_ONLY_RIG_VALUES = {
    "objective_change_z_um": 100.0,
    "objectives": {
        "0.5NA_AIR_10x": {"turret_label": "2-", "immersion": "air", "focus_offset_um": 0.0},
        "0.75NA_AIR_20x": {"turret_label": "3-", "immersion": "air", "focus_offset_um": 12.0},
        "1.15NA_WATER_LWD_40x": {"turret_label": "4-", "immersion": "water"},
        "1.3NA_OIL_40x": {"turret_label": "5-", "immersion": "oil", "focus_offset_um": 30.0},
        "1.4NA_OIL_60x": {"turret_label": "6-", "immersion": "oil", "focus_offset_um": 35.0},
        # 1.2NA_WATER_60x has no label on purpose: it is not mounted in this test turret.
        "1.2NA_WATER_60x": {"immersion": "water"},
    },
}

NOSEPIECE_LABELS = ["2-", "3-", "4-", "5-", "6-", "Open Hole"]


def load_ows3() -> dict:
    with open(OWS3_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def ows3_with_test_values() -> dict:
    settings = copy.deepcopy(load_ows3())
    settings["obj_slider"] = ["Nosepiece", "Label"]
    settings["stage"]["focus"]["objective_change_z_um"] = TEST_ONLY_RIG_VALUES[
        "objective_change_z_um"
    ]
    for obj in settings["hardware"]["objectives"]:
        obj.update(TEST_ONLY_RIG_VALUES["objectives"].get(obj["id"], {}))
    return settings


class FakeCore:
    """Records every call; the nosepiece and the focus drive hold their state."""

    def __init__(self, label="2-", z=1500.0, focus_device="ZDrive", fail_on=None):
        self.calls = []
        self.label = label
        self.z = z
        self.focus_device = focus_device
        self.fail_on = fail_on or {}
        self.ignore_label_set = False

    def _maybe_fail(self, name, *args):
        check = self.fail_on.get(name)
        if check is not None and check(*args):
            raise RuntimeError(f"fake {name} failure")

    def get_property(self, device, prop):
        self.calls.append(("get_property", device, prop))
        return self.label

    def set_property(self, device, prop, value):
        self.calls.append(("set_property", device, prop, value))
        self._maybe_fail("set_property", device, prop, value)
        if not self.ignore_label_set:
            self.label = value

    def get_allowed_property_values(self, device, prop):
        self.calls.append(("get_allowed_property_values", device, prop))
        return list(NOSEPIECE_LABELS)

    def get_focus_device(self):
        self.calls.append(("get_focus_device",))
        return self.focus_device

    def set_focus_device(self, device):
        self.calls.append(("set_focus_device", device))
        self.focus_device = device

    def get_position(self):
        self.calls.append(("get_position",))
        return self.z

    def set_position(self, z):
        self.calls.append(("set_position", z))
        self._maybe_fail("set_position", z)
        self.z = z

    def wait_for_device(self, device):
        self.calls.append(("wait_for_device", device))

    def names(self):
        return [c[0] for c in self.calls]

    def z_moves(self):
        return [c[1] for c in self.calls if c[0] == "set_position"]

    def label_sets(self):
        return [c[3] for c in self.calls if c[0] == "set_property"]


def moving_calls(core):
    return [c for c in core.calls if c[0] in ("set_position", "set_property")]


# ------------------------------------------------------------ the real config


def test_the_real_ows3_config_refuses_naming_each_missing_key_or_plans_the_change():
    """Until the rig values are in config_OWS3.yml, the refusal names every key still absent."""
    settings = load_ows3()
    focus = (settings.get("stage") or {}).get("focus") or {}
    for obj in settings["hardware"]["objectives"]:
        expected = []
        if not settings.get("obj_slider"):
            expected.append("obj_slider")
        if obj.get("turret_label") in (None, ""):
            expected.append("turret_label")
        if obj.get("immersion") is None:
            expected.append("immersion")
        if expected:
            with pytest.raises(ObjectiveChangeRefused) as err:
                plan_objective_change(settings, obj["id"])
            for key in expected:
                assert key in str(err.value), (obj["id"], key)
        else:
            plan = plan_objective_change(settings, obj["id"])
            if focus.get("objective_change_z_um") is None:
                assert any("objective_change_z_um" in p for p in plan.retract_problems)


def test_a_missing_retract_z_with_no_person_refuses_and_names_the_key():
    settings = ows3_with_test_values()
    del settings["stage"]["focus"]["objective_change_z_um"]
    core = FakeCore()
    with pytest.raises(ObjectiveChangeRefused, match="stage.focus.objective_change_z_um"):
        change_objective(core, settings, "0.75NA_AIR_20x")
    assert moving_calls(core) == []


def test_a_target_without_a_turret_label_refuses():
    core = FakeCore()
    with pytest.raises(ObjectiveChangeRefused, match="1.2NA_WATER_60x.*turret_label"):
        change_objective(core, ows3_with_test_values(), "1.2NA_WATER_60x")
    assert moving_calls(core) == []


def test_an_unknown_objective_refuses():
    core = FakeCore()
    with pytest.raises(ObjectiveChangeRefused, match="not in hardware.objectives"):
        change_objective(core, ows3_with_test_values(), "OBJ_DOES_NOT_EXIST")
    assert moving_calls(core) == []


def test_a_retract_z_outside_the_limits_with_no_person_refuses():
    settings = ows3_with_test_values()
    settings["stage"]["focus"]["objective_change_z_um"] = 5000.0
    core = FakeCore()
    with pytest.raises(ObjectiveChangeRefused, match="outside"):
        change_objective(core, settings, "0.75NA_AIR_20x")
    assert moving_calls(core) == []


def test_two_objectives_on_one_label_refuses():
    settings = ows3_with_test_values()
    settings["hardware"]["objectives"][1]["turret_label"] = "2-"
    core = FakeCore()
    with pytest.raises(ObjectiveChangeRefused, match="same turret_label"):
        change_objective(core, settings, "0.75NA_AIR_20x")
    assert moving_calls(core) == []


def test_a_label_the_nosepiece_does_not_have_refuses():
    settings = ows3_with_test_values()
    settings["hardware"]["objectives"][1]["turret_label"] = "7-"
    core = FakeCore()
    with pytest.raises(ObjectiveChangeRefused, match="7-"):
        change_objective(core, settings, "0.75NA_AIR_20x")
    assert moving_calls(core) == []


# ------------------------------------------------------------ the sequence


def test_retract_comes_before_the_turret_and_z_returns_by_the_offsets():
    core = FakeCore(label="2-", z=1500.0)
    result = change_objective(core, ows3_with_test_values(), "0.75NA_AIR_20x")
    moves = moving_calls(core)
    assert moves[0] == ("set_position", 100.0)
    assert moves[1] == ("set_property", "Nosepiece", "Label", "3-")
    # 1500 + (12 - 0): the configured offsets, nothing else.
    assert moves[2] == ("set_position", 1512.0)
    assert len(moves) == 3
    assert result.status == "changed"
    assert result.objective_id == "0.75NA_AIR_20x"
    assert result.previous_objective_id == "0.5NA_AIR_10x"
    assert result.z_um == 1512.0
    assert not result.retracted
    # the turret move is waited for before Z moves again
    i_label = core.calls.index(("set_property", "Nosepiece", "Label", "3-"))
    assert ("wait_for_device", "Nosepiece") in core.calls[i_label:]


def test_without_an_offset_the_swap_ends_retracted():
    core = FakeCore(label="5-", z=1500.0)
    settings = ows3_with_test_values()
    # 1.3NA_OIL_40x -> 1.4NA_OIL_60x has offsets; drop the target's.
    del settings["hardware"]["objectives"][4]["focus_offset_um"]
    result = change_objective(core, settings, "1.4NA_OIL_60x")
    assert core.z_moves() == [100.0]
    assert result.retracted
    assert result.z_um == 100.0
    assert "Refocus" in result.message


def test_z_already_further_retracted_is_not_moved_toward_the_sample():
    # OWS3 retracts toward LOW Z; at Z=50 the objective is already below the 100 um retract Z.
    core = FakeCore(label="2-", z=50.0)
    settings = ows3_with_test_values()
    del settings["hardware"]["objectives"][1]["focus_offset_um"]
    change_objective(core, settings, "0.75NA_AIR_20x")
    assert core.z_moves() == []


def test_a_return_z_outside_the_limits_stays_retracted():
    core = FakeCore(label="2-", z=2795.0)
    result = change_objective(core, ows3_with_test_values(), "0.75NA_AIR_20x")
    assert core.z_moves() == [100.0]
    assert result.retracted
    assert "outside" in result.message


def test_the_objective_already_in_place_moves_nothing():
    core = FakeCore(label="3-", z=1500.0)
    result = change_objective(core, ows3_with_test_values(), "0.75NA_AIR_20x")
    assert moving_calls(core) == []
    assert result.status == "already_in_place"


def test_the_focus_device_is_set_and_restored():
    core = FakeCore(label="2-", z=1500.0, focus_device="OtherZ")
    change_objective(core, ows3_with_test_values(), "0.75NA_AIR_20x")
    assert ("set_focus_device", "ZDrive") in core.calls
    assert core.focus_device == "OtherZ"


# ------------------------------------------------------------ immersion


def test_an_immersion_change_with_no_person_refuses_before_moving():
    core = FakeCore(label="2-", z=1500.0)
    with pytest.raises(ObjectiveChangeRefused, match="air to oil"):
        change_objective(core, ows3_with_test_values(), "1.3NA_OIL_40x")
    assert moving_calls(core) == []


def test_an_immersion_change_pauses_after_the_retract():
    core = FakeCore(label="2-", z=1500.0)
    result = change_objective(core, ows3_with_test_values(), "1.3NA_OIL_40x", pause_for_medium=True)
    assert result.status == "medium_needed"
    assert core.z_moves() == [100.0]
    assert core.label_sets() == []
    assert result.retracted
    assert result.z_before_um == 1500.0
    assert result.from_immersion == "air" and result.to_immersion == "oil"


def test_a_confirmed_immersion_change_continues_from_the_pre_swap_z():
    settings = ows3_with_test_values()
    core = FakeCore(label="2-", z=1500.0)
    first = change_objective(core, settings, "1.3NA_OIL_40x", pause_for_medium=True)
    second = change_objective(
        core, settings, "1.3NA_OIL_40x", medium_confirmed=True, z_before_um=first.z_before_um
    )
    assert core.label_sets() == ["5-"]
    # 1500 + (30 - 0), from the Z before the first call, not from the retracted Z.
    assert core.z_moves() == [100.0, 1530.0]
    assert second.status == "changed"


def test_an_unknown_current_objective_counts_as_an_immersion_change():
    core = FakeCore(label="Open Hole", z=1500.0)
    with pytest.raises(ObjectiveChangeRefused, match="not known"):
        change_objective(core, ows3_with_test_values(), "0.75NA_AIR_20x")
    assert moving_calls(core) == []


def test_water_to_water_is_not_an_immersion_change():
    settings = ows3_with_test_values()
    settings["hardware"]["objectives"][5]["turret_label"] = "6-"
    settings["hardware"]["objectives"][4]["turret_label"] = None
    core = FakeCore(label="4-", z=1500.0)
    result = change_objective(core, settings, "1.2NA_WATER_60x")
    assert result.status == "changed"


# ------------------------------------------------------------ failures


def test_a_turret_failure_leaves_z_retracted_and_says_so():
    core = FakeCore(label="2-", z=1500.0, fail_on={"set_property": lambda *a: True})
    with pytest.raises(ObjectiveChangeFailed) as err:
        change_objective(core, ows3_with_test_values(), "0.75NA_AIR_20x")
    assert core.z_moves() == [100.0]
    assert err.value.retracted
    assert "retracted" in str(err.value)
    assert core.focus_device == "ZDrive"


def test_a_turret_that_does_not_arrive_is_a_failure():
    core = FakeCore(label="2-", z=1500.0)
    core.ignore_label_set = True
    with pytest.raises(ObjectiveChangeFailed, match="reports '2-'"):
        change_objective(core, ows3_with_test_values(), "0.75NA_AIR_20x")
    assert core.z_moves() == [100.0]


def test_a_failed_return_move_goes_back_to_the_retract_z():
    core = FakeCore(label="2-", z=1500.0, fail_on={"set_position": lambda z: z == 1512.0})
    with pytest.raises(ObjectiveChangeFailed) as err:
        change_objective(core, ows3_with_test_values(), "0.75NA_AIR_20x")
    assert core.z_moves() == [100.0, 1512.0, 100.0]
    assert err.value.retracted


def test_a_failed_retract_moves_nothing_else():
    core = FakeCore(label="2-", z=1500.0, fail_on={"set_position": lambda z: True})
    with pytest.raises(ObjectiveChangeFailed) as err:
        change_objective(core, ows3_with_test_values(), "0.75NA_AIR_20x")
    assert core.label_sets() == []
    assert not err.value.retracted


def test_an_unconfigured_z_is_never_commanded_through_the_hardware_method():
    """The old swap_objective sent Z to 0 when a mode_positions value was missing."""
    settings = {
        "stage": {"z_stage": "ZDrive", "limits": {"z_um": {"low": 0, "high": 2800}}},
        "obj_slider": ["Nosepiece", "Label"],
        "acquisition_profiles": {"bf_20x": {"objective": "OBJ_20X"}},
        "mode_positions": {"bf_20x": {"turret_label": "3-"}},
        "objective_swap_sequences": {
            "high_mag": {
                "objectives": ["OBJ_20X"],
                "sequence": [
                    {"action": "set_turret"},
                    {"action": "move_position", "device_key": "z_stage", "value_key": "z"},
                ],
            }
        },
    }
    hw = PycromanagerHardware.__new__(PycromanagerHardware)
    hw.core = FakeCore(label="2-", z=1500.0)
    hw.settings = settings
    with pytest.raises(ObjectiveChangeRefused):
        hw.swap_objective("bf_20x")
    assert 0 not in hw.core.z_moves()
    assert hw.core.z_moves() == []


def test_the_hardware_method_records_the_objective_in_use():
    hw = PycromanagerHardware.__new__(PycromanagerHardware)
    hw.core = FakeCore(label="2-", z=1500.0)
    hw.settings = ows3_with_test_values()
    hw.swap_objective("0.75NA_AIR_20x")
    assert hw.settings["objective_in_use"] == "0.75NA_AIR_20x"
    assert hw.settings["microscope"]["objective_in_use"] == "0.75NA_AIR_20x"


def test_the_hardware_method_remembers_the_pre_swap_z_across_the_medium_pause():
    hw = PycromanagerHardware.__new__(PycromanagerHardware)
    hw.core = FakeCore(label="2-", z=1500.0)
    hw.settings = ows3_with_test_values()
    first = hw.swap_objective("1.3NA_OIL_40x", pause_for_medium=True)
    assert first.status == "medium_needed"
    second = hw.swap_objective("1.3NA_OIL_40x", medium_confirmed=True)
    assert second.status == "changed"
    assert hw.core.z_moves() == [100.0, 1530.0]


# ------------------------------------------------------------ no usable safe retract Z


def without_retract_z() -> dict:
    settings = ows3_with_test_values()
    del settings["stage"]["focus"]["objective_change_z_um"]
    return settings


def z_or_focus_calls(core):
    return [c for c in core.calls if c[0] in ("set_position", "set_focus_device")]


def test_without_a_retract_z_a_person_is_asked_and_nothing_moves():
    core = FakeCore(label="2-", z=1500.0)
    result = change_objective(core, without_retract_z(), "0.75NA_AIR_20x", pause_for_medium=True)
    assert result.status == "confirm_needed"
    assert not result.retract_usable
    assert any("objective_change_z_um" in p for p in result.retract_problems)
    assert result.z_um == 1500.0
    assert "by hand" in result.message
    assert moving_calls(core) == [] and z_or_focus_calls(core) == []


def test_a_retract_z_outside_the_limits_is_asked_about_too():
    settings = ows3_with_test_values()
    settings["stage"]["focus"]["objective_change_z_um"] = 5000.0
    core = FakeCore(label="2-", z=1500.0)
    result = change_objective(core, settings, "0.75NA_AIR_20x", pause_for_medium=True)
    assert result.status == "confirm_needed"
    assert any("outside" in p for p in result.retract_problems)
    assert moving_calls(core) == []


def test_confirmed_without_a_retract_z_turns_the_turret_only():
    core = FakeCore(label="2-", z=1500.0)
    result = change_objective(
        core,
        without_retract_z(),
        "0.75NA_AIR_20x",
        pause_for_medium=True,
        clearance_confirmed=True,
    )
    assert result.status == "changed"
    assert core.label_sets() == ["3-"]
    # No Z command and no focus offsets, although both objectives have one.
    assert z_or_focus_calls(core) == []
    assert core.z == 1500.0
    assert "refocus" in result.message


def test_a_clearance_confirmation_with_no_person_is_not_honored():
    core = FakeCore(label="2-", z=1500.0)
    with pytest.raises(ObjectiveChangeRefused, match="objective_change_z_um"):
        change_objective(core, without_retract_z(), "0.75NA_AIR_20x", clearance_confirmed=True)
    assert moving_calls(core) == []


def test_without_a_retract_z_both_questions_come_in_one_reply():
    core = FakeCore(label="2-", z=1500.0)
    result = change_objective(core, without_retract_z(), "1.3NA_OIL_40x", pause_for_medium=True)
    assert result.status == "confirm_needed"
    assert result.medium_change
    assert "air to oil" in result.message
    assert moving_calls(core) == []


def test_clearance_alone_does_not_answer_the_immersion_question():
    core = FakeCore(label="2-", z=1500.0)
    result = change_objective(
        core, without_retract_z(), "1.3NA_OIL_40x", pause_for_medium=True, clearance_confirmed=True
    )
    assert result.status == "medium_needed"
    assert moving_calls(core) == [] and z_or_focus_calls(core) == []


def test_both_confirmed_without_a_retract_z_turns_the_turret_only():
    core = FakeCore(label="2-", z=1500.0)
    result = change_objective(
        core,
        without_retract_z(),
        "1.3NA_OIL_40x",
        pause_for_medium=True,
        clearance_confirmed=True,
        medium_confirmed=True,
    )
    assert result.status == "changed"
    assert core.label_sets() == ["5-"]
    assert z_or_focus_calls(core) == []


def test_a_failed_turn_without_a_retract_z_never_moves_z():
    core = FakeCore(label="2-", z=1500.0, fail_on={"set_property": lambda *a: True})
    with pytest.raises(ObjectiveChangeFailed, match="Z was not moved"):
        change_objective(
            core,
            without_retract_z(),
            "0.75NA_AIR_20x",
            pause_for_medium=True,
            clearance_confirmed=True,
        )
    assert z_or_focus_calls(core) == []


# ------------------------------------------------------------ a preset turns the turret


def test_a_turning_preset_runs_after_the_retract():
    core = FakeCore(label="2-", z=1500.0)
    order = []

    def turn():
        order.append(("preset", len(core.z_moves())))
        core.label = "3-"

    result = change_objective(
        core, ows3_with_test_values(), "0.75NA_AIR_20x", turn=turn, turn_description="preset 20x"
    )
    assert order == [("preset", 1)]
    assert core.z_moves() == [100.0, 1512.0]
    assert core.label_sets() == []
    assert result.status == "changed"


def test_a_turning_preset_without_a_retract_z_waits_for_a_person():
    core = FakeCore(label="2-", z=1500.0)
    turned = []
    result = change_objective(
        core,
        without_retract_z(),
        "0.75NA_AIR_20x",
        pause_for_medium=True,
        turn=lambda: turned.append(1),
    )
    assert result.status == "confirm_needed"
    assert turned == [] and moving_calls(core) == []


def test_a_turning_preset_with_no_objective_configured_still_asks_about_the_medium():
    core = FakeCore(label="2-", z=1500.0)
    with pytest.raises(ObjectiveChangeRefused, match="not configured|not known"):
        change_objective(core, ows3_with_test_values(), None, turn=lambda: None)
    assert moving_calls(core) == []


def test_the_hardware_method_records_nothing_while_waiting_for_confirmation():
    hw = PycromanagerHardware.__new__(PycromanagerHardware)
    hw.core = FakeCore(label="2-", z=1500.0)
    hw.settings = without_retract_z()
    result = hw.swap_objective("0.75NA_AIR_20x", pause_for_medium=True)
    assert result.status == "confirm_needed"
    assert "objective_in_use" not in hw.settings
    assert hw.settings["microscope"].get("objective_in_use") is None


def test_a_preset_change_through_the_hardware_applies_the_preset_after_the_retract():
    hw = PycromanagerHardware.__new__(PycromanagerHardware)
    hw.core = FakeCore(label="2-", z=1500.0)
    applied = []

    def set_config(group, preset):
        applied.append((group, preset, list(hw.core.z_moves())))
        hw.core.label = "3-"

    hw.core.set_config = set_config
    hw.core.wait_for_config = lambda g, p: None
    hw.settings = ows3_with_test_values()
    result = hw.change_objective_by_preset("Objective", "20x", "0.75NA_AIR_20x")
    assert applied == [("Objective", "20x", [100.0])]
    assert result.status == "changed"
    assert hw.settings["objective_in_use"] == "0.75NA_AIR_20x"


def test_a_preview_moves_nothing_and_says_what_would_happen():
    core = FakeCore(label="2-", z=1500.0)
    result = change_objective(
        core, ows3_with_test_values(), "1.3NA_OIL_40x", pause_for_medium=True, preview=True
    )
    assert result.status == "confirm_needed"
    assert result.retract_usable and result.retract_z_um == 100.0
    assert "retract to 100.0 um" in result.message and "air to oil" in result.message
    assert moving_calls(core) == [] and z_or_focus_calls(core) == []


def test_a_preview_without_a_retract_z_names_the_key():
    core = FakeCore(label="2-", z=1500.0)
    hw = PycromanagerHardware.__new__(PycromanagerHardware)
    hw.core = core
    hw.settings = without_retract_z()
    result = hw.preview_objective_change("0.75NA_AIR_20x", "Objective", "20x")
    assert result.status == "confirm_needed" and not result.retract_usable
    assert "objective_change_z_um" in result.message
    assert moving_calls(core) == []


# ------------------------------------------------------------ the profile after a change


class ProfileRecorder:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def __call__(self, key, *, move_stage=True, turret=None):
        self.calls.append((key, move_stage, turret))
        if self.fail:
            raise RuntimeError("lamp did not answer")
        return {"profile": key, "skipped_presets": [], "stage_moved": False}


def hardware_with_profile(settings, active="Brightfield_10x", core=None, fail=False):
    hw = PycromanagerHardware.__new__(PycromanagerHardware)
    hw.core = core or FakeCore(label="2-", z=1500.0)
    hw.settings = settings
    hw._active_profile = active
    hw._active_detector_id = "HAMAMATSU_DCAM_01"
    hw.apply_mode_setup = ProfileRecorder(fail=fail)
    return hw


def test_a_completed_change_applies_the_active_modalitys_profile_and_never_moves_z():
    hw = hardware_with_profile(ows3_with_test_values())
    result = hw.swap_objective("0.75NA_AIR_20x")
    assert hw.apply_mode_setup.calls == [("Brightfield_20x", False, ("Nosepiece", "Label"))]
    assert result.profile_applied == "Brightfield_20x"
    assert "Z was not moved by it" in result.profile_message


def test_no_profile_is_applied_unless_the_change_completed():
    hw = hardware_with_profile(ows3_with_test_values())
    hw.core = FakeCore(label="3-", z=1500.0)
    assert hw.swap_objective("0.75NA_AIR_20x").status == "already_in_place"
    hw.core = FakeCore(label="2-", z=1500.0)
    assert hw.swap_objective("1.3NA_OIL_40x", pause_for_medium=True).status == "medium_needed"
    hw.settings = without_retract_z()
    hw.core = FakeCore(label="2-", z=1500.0)
    assert hw.swap_objective("0.75NA_AIR_20x", pause_for_medium=True).status == "confirm_needed"
    hw.core = FakeCore(label="2-", z=1500.0, fail_on={"set_property": lambda *a: True})
    with pytest.raises(ObjectiveChangeFailed):
        hw.swap_objective("0.75NA_AIR_20x", pause_for_medium=True, clearance_confirmed=True)
    assert hw.apply_mode_setup.calls == []


def test_with_no_active_profile_nothing_is_applied_and_the_lamp_stays():
    hw = hardware_with_profile(ows3_with_test_values(), active=None)
    result = hw.swap_objective("0.75NA_AIR_20x")
    assert result.status == "changed" and result.profile_applied is None
    assert "No acquisition profile is active" in result.profile_message
    assert hw.apply_mode_setup.calls == []


def test_with_no_profile_for_the_new_objective_nothing_is_applied():
    settings = ows3_with_test_values()
    del settings["acquisition_profiles"]["Brightfield_20x"]
    hw = hardware_with_profile(settings)
    result = hw.swap_objective("0.75NA_AIR_20x")
    assert result.profile_applied is None
    assert "No Brightfield profile is configured for 0.75NA_AIR_20x" in result.profile_message
    assert hw.apply_mode_setup.calls == []


def test_a_failed_profile_leaves_the_change_done_and_says_so():
    hw = hardware_with_profile(ows3_with_test_values(), fail=True)
    result = hw.swap_objective("0.75NA_AIR_20x")
    assert result.status == "changed"
    assert result.profile_applied is None
    assert "was not applied: lamp did not answer" in result.profile_message
    assert hw.settings["objective_in_use"] == "0.75NA_AIR_20x"


class _Setting:
    def __init__(self, device, prop, value):
        self.d, self.p, self.v = device, prop, value

    def get_device_label(self):
        return self.d

    def get_property_name(self):
        return self.p

    def get_property_value(self):
        return self.v


class _Config:
    def __init__(self, settings):
        self.s = settings

    def size(self):
        return len(self.s)

    def get_setting(self, i):
        return _Setting(*self.s[i])


def test_the_profile_skips_a_preset_that_turns_the_turret_and_the_mode_z():
    core = FakeCore(label="2-", z=1500.0)
    groups = {
        ("Light Path", "BF"): [("LightPath", "Label", "BF")],
        ("Objective", "20x"): [("Nosepiece", "Label", "3-")],
    }
    core.get_config_data = lambda g, p: _Config(groups[(g, p)])
    applied = []
    hw = PycromanagerHardware.__new__(PycromanagerHardware)
    hw.core = core
    hw.settings = {
        "acquisition_profiles": {
            "Brightfield_20x": {
                "modality": "Brightfield",
                "mm_setup_presets": [
                    {"group": "Light Path", "preset": "BF"},
                    {"group": "Objective", "preset": "20x"},
                ],
            }
        },
        "mode_positions": {"Brightfield_20x": {"z": 50.0}},
    }
    hw._active_detector_id = None
    hw._camera_registry = {}
    hw._illumination = None
    hw._safe_disable_pmt_and_shutters = lambda: applied.append("pmt-safe")
    hw._disable_all_modality_illuminations = lambda: applied.append("lights-off")
    hw.get_illumination_for_modality = lambda m: None
    hw.apply_config_preset = lambda g, p: applied.append((g, p))

    class Stage:
        def move_z_no_wait(self, z):
            applied.append(("z", z))

    hw._stage = Stage()
    report = hw.apply_mode_setup("Brightfield_20x", move_stage=False, turret=("Nosepiece", "Label"))
    assert applied == ["pmt-safe", "lights-off", ("Light Path", "BF")]
    assert report["profile"] == "Brightfield_20x"
    assert report["skipped_presets"] == [["Objective", "20x", "it would change Nosepiece.Label"]]
    assert report["stage_moved"] is False


# ------------------------------------------------------------ the retract is read back


class StallingCore(FakeCore):
    """A focus drive that stops short of the commanded Z (stalled or limited)."""

    def __init__(self, stop_at, **kw):
        super().__init__(**kw)
        self.stop_at = stop_at

    def set_position(self, z):
        self.calls.append(("set_position", z))
        self.z = self.stop_at


def test_a_retract_that_does_not_arrive_stops_before_the_turret():
    core = StallingCore(stop_at=900.0, label="2-", z=1500.0)
    with pytest.raises(ObjectiveChangeFailed, match="900.0") as err:
        change_objective(core, ows3_with_test_values(), "0.75NA_AIR_20x")
    assert core.label_sets() == []
    assert not err.value.retracted
    assert err.value.z_um == 900.0
    assert "turret was not turned" in str(err.value)


def test_an_unreadable_z_after_the_retract_stops_before_the_turret():
    core = FakeCore(label="2-", z=1500.0)
    reads = []

    def get_position():
        reads.append(1)
        if len(reads) > 1:
            raise RuntimeError("ZDrive did not answer")
        return 1500.0

    core.get_position = get_position
    with pytest.raises(ObjectiveChangeFailed) as err:
        change_objective(core, ows3_with_test_values(), "0.75NA_AIR_20x")
    assert core.label_sets() == []
    assert not err.value.retracted


def test_a_preset_turn_waits_for_the_retract_to_be_read_back():
    core = StallingCore(stop_at=900.0, label="2-", z=1500.0)
    turned = []
    with pytest.raises(ObjectiveChangeFailed):
        change_objective(
            core, ows3_with_test_values(), "0.75NA_AIR_20x", turn=lambda: turned.append(1)
        )
    assert turned == []


def test_the_confirmed_call_after_a_medium_pause_checks_the_retract_again():
    settings = ows3_with_test_values()
    core = FakeCore(label="2-", z=1500.0)
    first = change_objective(core, settings, "1.3NA_OIL_40x", pause_for_medium=True)
    assert first.status == "medium_needed"
    # Someone moved the focus toward the sample during the pause, and now the drive stalls.
    stalled = StallingCore(stop_at=700.0, label="2-", z=1400.0)
    with pytest.raises(ObjectiveChangeFailed):
        change_objective(
            stalled, settings, "1.3NA_OIL_40x", medium_confirmed=True, z_before_um=first.z_before_um
        )
    assert stalled.label_sets() == []


# ------------------------------------------------------------ which way is away from the sample


def test_the_confirmation_says_which_way_z_moves_away_from_the_sample():
    core = FakeCore(label="2-", z=1500.0)
    result = change_objective(core, without_retract_z(), "0.75NA_AIR_20x", pause_for_medium=True)
    assert "a lower Z moves the objective away from the sample" in result.message
    assert result.retract_sign == "negative"
    assert "lower the stage" not in result.message.lower()
    settings = without_retract_z()
    settings["stage"]["focus"]["retract_sign"] = "positive"
    result = change_objective(FakeCore(), settings, "0.75NA_AIR_20x", pause_for_medium=True)
    assert "a higher Z moves the objective away from the sample" in result.message


def test_without_a_retract_sign_the_direction_is_said_to_be_unknown():
    settings = without_retract_z()
    del settings["stage"]["focus"]["retract_sign"]
    result = change_objective(FakeCore(), settings, "0.75NA_AIR_20x", pause_for_medium=True)
    assert "not configured" in result.message and "retract_sign" in result.message
    assert result.retract_sign is None


# ------------------------------------------------------------ retract tolerance (TEST-ONLY values)


def with_tolerance(value):
    settings = ows3_with_test_values()
    settings["stage"]["focus"]["objective_change_z_tolerance_um"] = value
    return settings


def test_a_drive_that_settles_within_the_tolerance_turns_the_turret():
    core = StallingCore(stop_at=100.3, label="2-", z=1500.0)
    result = change_objective(core, with_tolerance(0.5), "0.75NA_AIR_20x")
    assert result.status == "changed"
    assert core.label_sets() == ["3-"]


def test_without_a_tolerance_a_hair_short_stops_and_names_the_key():
    core = StallingCore(stop_at=100.3, label="2-", z=1500.0)
    with pytest.raises(ObjectiveChangeFailed) as err:
        change_objective(core, ows3_with_test_values(), "0.75NA_AIR_20x")
    msg = str(err.value)
    assert "100.3" in msg and "100.0" in msg and "0.300 um" in msg
    assert "stage.focus.objective_change_z_tolerance_um" in msg
    assert core.label_sets() == []


def test_beyond_the_tolerance_stops_and_says_by_how_much():
    core = StallingCore(stop_at=101.0, label="2-", z=1500.0)
    with pytest.raises(ObjectiveChangeFailed) as err:
        change_objective(core, with_tolerance(0.5), "0.75NA_AIR_20x")
    msg = str(err.value)
    assert "1.000 um" in msg and "0.5 um" in msg
    assert core.label_sets() == []


@pytest.mark.parametrize("bad", [-0.5, "half", float("nan")])
def test_an_invalid_tolerance_is_reported_and_z_is_compared_exactly(bad):
    core = StallingCore(stop_at=100.3, label="2-", z=1500.0)
    with pytest.raises(ObjectiveChangeFailed) as err:
        change_objective(core, with_tolerance(bad), "0.75NA_AIR_20x")
    assert "compared exactly" in str(err.value)
    assert core.label_sets() == []
