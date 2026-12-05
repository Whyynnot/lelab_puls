from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from PI05client.run_hardware_grasp import configure_and_hold


@pytest.fixture
def follower():
    motors = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    values = {
        "Return_Delay_Time": 0, "Maximum_Acceleration": 254, "Acceleration": 254,
        "Phase": 12, "Operating_Mode": 0, "P_Coefficient": 16,
        "I_Coefficient": 0, "D_Coefficient": 32, "Torque_Enable": 0,
        "Max_Torque_Limit": 500, "Protection_Current": 250, "Overload_Torque": 25,
    }
    registers = {key: dict.fromkeys(motors, value) for key, value in values.items()}
    registers["Present_Position"] = {motor: 1800 + n for n, motor in enumerate(motors)}
    registers["Goal_Position"] = dict.fromkeys(motors, 2100)
    bus = Mock(motors=motors)
    bus.sync_read.side_effect = lambda reg, names=None, **kw: {
        name: registers[reg][name] for name in (names or motors)
    }
    bus.write.side_effect = lambda reg, name, value, **kw: registers[reg].update({name: value})
    bus.sync_write.side_effect = lambda reg, values, **kw: registers[reg].update(values)
    bus.enable_torque.side_effect = lambda **kw: registers["Torque_Enable"].update(dict.fromkeys(motors, 1))
    config = SimpleNamespace(position_p_coefficient=16, position_i_coefficient=0, position_d_coefficient=32)
    return SimpleNamespace(bus=bus, config=config), registers


def test_existing_configuration_only_needs_a_fresh_hold_target(follower):
    robot, registers = follower
    assert configure_and_hold(robot) == registers["Present_Position"]
    assert registers["Goal_Position"] == registers["Present_Position"]
    robot.bus.write.assert_not_called()
    robot.bus.disable_torque.assert_not_called()
    robot.bus.enable_torque.assert_called_once()


def test_only_different_settings_are_written_and_verified(follower):
    robot, registers = follower
    registers["Phase"]["wrist_roll"] |= 0x10
    registers["D_Coefficient"]["gripper"] = 0
    configure_and_hold(robot)
    assert registers["Phase"]["wrist_roll"] == 12
    assert registers["D_Coefficient"]["gripper"] == 32
    assert robot.bus.write.call_count == 2


@pytest.mark.parametrize("failure", ["timeout", "unchanged", "torque_still_on", "stale_goal"])
def test_startup_failure_stops_before_torque_enable(follower, failure):
    robot, registers = follower
    registers["D_Coefficient"]["gripper"] = 0
    if failure == "timeout":
        robot.bus.write.side_effect = ConnectionError("D_Coefficient timeout")
    elif failure == "unchanged":
        robot.bus.write.side_effect = None
    elif failure == "torque_still_on":
        registers["Torque_Enable"]["gripper"] = 1
    else:
        robot.bus.sync_write.side_effect = None
    with pytest.raises((RuntimeError, ConnectionError)):
        configure_and_hold(robot)
    robot.bus.enable_torque.assert_not_called()
