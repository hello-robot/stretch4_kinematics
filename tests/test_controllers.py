import numpy as np
import pinocchio as pin
import pytest

from stretch4_kinematics.state import StretchJointPositions, StretchJointVelocities
from stretch4_kinematics.controllers import (
    FlyingGripperTrackingController,
    FlyingGripperTrackingState,
    FlyingGripperVelocityController,
)
from stretch4_kinematics.kinematic_models import ToolFrameKinematics


def test_flying_gripper_tracking_controller_modes():
    controller = FlyingGripperTrackingController()
    dt = 0.05
    current_pos = StretchJointPositions()
    current_vel = StretchJointVelocities()

    # 1. Target SE3 Pose
    target_pose = pin.SE3.Identity()
    target_pose.translation = np.array([0.4, 0.0, 0.6])
    v_cmd, state = controller.update(
        dt=dt,
        current_pos=current_pos,
        current_vel=current_vel,
        target_pose=target_pose
    )
    assert isinstance(v_cmd, StretchJointVelocities)
    assert state == FlyingGripperTrackingState.APPROACH

    controller.reset()

    # 2. Target XYZ Only
    v_cmd, state = controller.update(
        dt=dt,
        current_pos=current_pos,
        current_vel=current_vel,
        target_xyz=np.array([0.4, 0.0, 0.6])
    )
    assert isinstance(v_cmd, StretchJointVelocities)

    controller.reset()

    # 3. Target XYZ + Quat
    v_cmd, state = controller.update(
        dt=dt,
        current_pos=current_pos,
        current_vel=current_vel,
        target_xyz=np.array([0.4, 0.0, 0.6]),
        target_quat=np.array([0.0, 0.0, 0.0, 1.0])
    )
    assert isinstance(v_cmd, StretchJointVelocities)

    controller.reset()

    # 4. Target XYZ + RPY
    v_cmd, state = controller.update(
        dt=dt,
        current_pos=current_pos,
        current_vel=current_vel,
        target_xyz=np.array([0.4, 0.0, 0.6]),
        target_rpy=np.array([0.1, -0.1, 0.2])
    )
    assert isinstance(v_cmd, StretchJointVelocities)


def test_flying_gripper_tracking_controller_missing_target():
    controller = FlyingGripperTrackingController()
    with pytest.raises(ValueError):
        controller.update(
            dt=0.05,
            current_pos=StretchJointPositions(),
            current_vel=StretchJointVelocities()
        )


TOOL = "tool_attachment_site_link"


@pytest.fixture(scope="module")
def kinematics():
    return ToolFrameKinematics()


def step(q: StretchJointPositions, v: StretchJointVelocities, dt: float) -> StretchJointPositions:
    """Moves the joints at these velocities for a short time."""
    q, v = q.to_numpy(), v.to_numpy()
    c, s = np.cos(q[2]), np.sin(q[2])
    v[:2] = c * v[0] - s * v[1], s * v[0] + c * v[1]
    return StretchJointPositions.from_numpy(q + v * dt)


def track(controller, q, target_pose, steps=600, dt=1 / 30, **kwargs):
    for _ in range(steps):
        v, state = controller.update(dt, q, None, target_pose, **kwargs)
        if state == FlyingGripperTrackingState.FINISH:
            break
        q = step(q, v, dt)
    return q, state


def test_velocity_controller_follows_rotation_and_translation(kinematics):
    controller = FlyingGripperVelocityController(kinematics)
    q = StretchJointPositions(base_theta=0.7, lift=0.6, arm=0.2, wrist_yaw=0.5, wrist_pitch=0.3, wrist_roll=0.2)
    for twist in ([0.05, 0.02, -0.03, 0, 0, 0], [0, 0, 0, 0.2, -0.1, 0.2], [0.02, 0.02, 0.02, -0.1, 0.1, -0.1]):
        dq = controller.update(0.05, q, None, np.array(twist))
        np.testing.assert_allclose(kinematics.forward_velocity(q, dq, TOOL), twist, atol=2e-3)


def test_velocity_controller_keeps_its_direction_at_the_speed_limits(kinematics):
    controller = FlyingGripperVelocityController(kinematics)
    q = StretchJointPositions(lift=0.6, arm=0.2, wrist_yaw=0.5)
    v = kinematics.forward_velocity(q, controller.update(0.05, q, None, np.array([0, 1.0, 1.0, 0, 0, 0])), TOOL)[:3]
    np.testing.assert_allclose(v / np.linalg.norm(v), np.array([0, 1, 1]) / np.sqrt(2), atol=0.02)


def test_shifting_velocity_to_the_base_does_not_change_the_motion(kinematics):
    rng = np.random.default_rng(0)
    for _ in range(20):
        q, v = StretchJointPositions.from_numpy(rng.uniform(-1, 1, 8)), StretchJointVelocities.from_numpy(rng.uniform(-1, 1, 8))
        expected = kinematics.forward_velocity(q, v, TOOL)
        arm = kinematics.shift_arm_to_base(v, v.arm)
        yaw = kinematics.shift_wrist_yaw_to_base(q, v, v.wrist_yaw)
        assert arm.arm == 0 and yaw.wrist_yaw == 0
        np.testing.assert_allclose(kinematics.forward_velocity(q, arm, TOOL), expected, atol=1e-9)
        np.testing.assert_allclose(kinematics.forward_velocity(q, yaw, TOOL), expected, atol=1e-9)


@pytest.mark.parametrize("extended_yaw", [True, False])
@pytest.mark.parametrize("limit, direction", [("lower", -1), ("upper", 1)])
def test_extended_yaw(kinematics, extended_yaw, limit, direction):
    controller = FlyingGripperVelocityController(kinematics, extended_yaw=extended_yaw)
    controller.set_position_limits({"wrist_yaw": -1.0}, {"wrist_yaw": 4.0})
    at_limit = StretchJointPositions(base_theta=0.4, lift=0.6, arm=0.2, wrist_yaw=-1.0 if limit == "lower" else 4.0)
    twist = np.array([0, 0, 0, 0, 0, 0.1 * direction])
    dq = controller.update(0.05, at_limit, None, twist)
    assert dq.wrist_yaw == pytest.approx(0, abs=1e-6)
    expected = twist if extended_yaw else np.zeros(6)
    np.testing.assert_allclose(kinematics.forward_velocity(at_limit, dq, TOOL), expected, atol=2e-3)

    # The base stays out of it away from the limit, and when turning back
    for q, v in ((StretchJointPositions(lift=0.6, arm=0.2, wrist_yaw=1.5), twist), (at_limit, -twist)):
        dq = controller.update(0.05, q, None, v)
        assert np.hypot(dq.base_x, dq.base_y) < 0.005
        assert dq.wrist_yaw == pytest.approx(v[5], rel=0.5)


def test_base_takes_over_more_of_a_turn_closer_to_the_yaw_limit(kinematics):
    controller = FlyingGripperVelocityController(kinematics, yaw_blend_margin=0.4)
    controller.set_position_limits({"wrist_yaw": -1.0}, {"wrist_yaw": 4.0})
    shares = [controller.get_wrist_yaw_share(StretchJointPositions(wrist_yaw=yaw), -1) for yaw in (0.0, -0.6, -0.8, -1.0, -1.1)]
    np.testing.assert_allclose(shares, [1, 1, 0.5, 0, 0], atol=1e-9)
    assert controller.get_wrist_yaw_share(StretchJointPositions(wrist_yaw=-1.0), 1) == 1

    q = StretchJointPositions(lift=0.6, arm=0.4, wrist_yaw=-1.0)
    dq = controller.get_base_yaw_velocity(q, -1.0)
    assert np.hypot(dq.base_x, dq.base_y) == pytest.approx(0.15)
    twist = kinematics.forward_velocity(q, dq, TOOL)
    assert twist[5] == pytest.approx(dq.base_theta) and dq.base_theta < 0


def test_update_base_holds_the_tool(kinematics):
    controller = FlyingGripperVelocityController(kinematics)
    q = StretchJointPositions(base_theta=0.5, lift=0.6, arm=0.2, wrist_yaw=0.4)
    start = kinematics.forward(q, TOOL).copy()
    for _ in range(60):
        q = step(q, controller.update_base(q, np.array([0.0, 0.08])), 1 / 30)
    assert np.hypot(q.base_x, q.base_y) > 0.1
    offset = pin.log6(start.actInv(kinematics.forward(q, TOOL))).vector
    assert np.linalg.norm(offset[:3]) < 0.005 and np.linalg.norm(offset[3:]) < 0.02


@pytest.mark.parametrize("rpy", [(0, 0, 0.5), (0, -0.5, 0), (0.5, 0, 0), (0.2, -0.3, 0.4)])
def test_tracking_controller_only_finishes_with_the_right_orientation(kinematics, rpy):
    controller = FlyingGripperTrackingController(FlyingGripperVelocityController(kinematics))
    q = StretchJointPositions(lift=0.7, arm=0.2, wrist_pitch=-0.1)
    target = kinematics.forward(q, TOOL) * pin.SE3(pin.rpy.rpyToMatrix(*map(float, rpy)), np.zeros(3))
    _, state = controller.update(0.05, q, None, target)
    assert state == FlyingGripperTrackingState.APPROACH
    q, state = track(controller, q, target)
    assert state == FlyingGripperTrackingState.FINISH
    assert np.linalg.norm(pin.log3(kinematics.forward(q, TOOL).rotation.T @ target.rotation)) < np.deg2rad(2.1)


def test_tracking_controller_limits_the_tool_speed(kinematics):
    controller = FlyingGripperTrackingController(
        FlyingGripperVelocityController(kinematics), max_linear_speed=0.03, linear_deceleration=0.2)
    controller.set_gains(1.5)
    q = StretchJointPositions(lift=0.6, arm=0.2)
    target = kinematics.forward(q, TOOL) * pin.SE3(np.eye(3), np.array([0, 0.1, 0.2]))
    dq, _ = controller.update(0.05, q, None, target)
    assert np.linalg.norm(kinematics.forward_velocity(q, dq, TOOL)[:3]) == pytest.approx(0.03, rel=0.02)
    _, state = track(controller, q, target)
    assert state == FlyingGripperTrackingState.FINISH


def test_joints_at_limit(kinematics):
    controller = FlyingGripperVelocityController(kinematics)
    controller.set_position_limits({"arm": 0.0}, {"arm": 0.5, "lift": 1.1})
    assert controller.get_joints_at_limit(StretchJointPositions(lift=1.1, arm=0.49)) == ["lift", "arm"]
    assert controller.get_joints_at_limit(StretchJointPositions(lift=0.5, arm=0.2)) == []
