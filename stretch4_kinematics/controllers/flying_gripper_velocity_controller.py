import numpy as np
import pinocchio as pin

from stretch4_kinematics.state.joint_positions import StretchJointPositions
from stretch4_kinematics.state.joint_velocities import StretchJointVelocities
from stretch4_kinematics.kinematic_models.tool_frame_kinematics import ToolFrameKinematics
from stretch4_kinematics.controllers.base_controllers import StretchVelocityController

# Joints brake in time to stop at their position limits, if it takes this long until a command has an effect.
REACTION_TIME_S = 0.15

# If the tool's direction would change by less than the first angle without the joints that are near their limits, only
# those joints slow down. Above the second angle all joints do, so that the tool stops instead of swinging to the side.
SMALL_DEVIATION_DEG = 12.0
LARGE_DEVIATION_DEG = 25.0
# The tool counts as turning in place if it moves less than this per radian, in meters. Then all joints slow down too.
TURNING_IN_PLACE_M = 0.05

# update_base() pulls the tool back to where it should stay with this gain, in 1/s, and slows down when a joint would
# reach its limit within this time.
HOLD_GAIN = 2.0
HOLD_LIMIT_HORIZON_S = 1 / 15


class FlyingGripperVelocityController(StretchVelocityController):
    def __init__(
        self,
        kinematics: ToolFrameKinematics = None,
        extended_yaw: bool = True,
        yaw_blend_margin: float = 0.4,
        max_yaw_base_speed: float = 0.15,
    ):
        """
        Initializes the FlyingGripperVelocityController, setting up the internal
        kinematics solver. The position limits are those of the URDF, until set_position_limits() is called.

        Args:
            kinematics (ToolFrameKinematics): The kinematics solver, to share one that is already loaded.
            extended_yaw (bool): Whether the base takes over from the wrist's yaw joint near its limits, by driving
                around the wrist. Otherwise the tool stops turning there.
            yaw_blend_margin (float): How far from the limit the base starts to take over, in radians.
            max_yaw_base_speed (float): How fast the base may drive around the wrist, in m/s. The tool leaves its path
                while the base speeds up, and more so at higher speeds.
        """
        super().__init__()
        self._kinematics_solver = kinematics or ToolFrameKinematics()
        self._extended_yaw = extended_yaw
        self._yaw_blend_margin = yaw_blend_margin
        self._max_yaw_base_speed = max_yaw_base_speed
        self._hold_anchor = None  # The tool's pose and the base's heading when update_base() started

        model = self._kinematics_solver.model
        joints = self._position_lower.get_joint_names()[3:]
        self.set_position_limits(
            lower=dict(zip(joints, model.lowerPositionLimit[4:])),
            upper=dict(zip(joints, model.upperPositionLimit[4:])),
        )

    def update(
        self,
        dt: float,
        current_pos: StretchJointPositions,
        current_vel: StretchJointVelocities,
        target_vel: np.ndarray,
        wrist_lookahead_gain: float = 1.0,
        target_frame: str = "tool_attachment_site_link",
        allow_base_translation: bool = True,
    ) -> StretchJointVelocities:
        """
        Computes joint velocities from a desired task space velocity, and enforces the joints' limits.

        The tool keeps the desired direction. If a joint is too fast, all joints slow down equally. If a joint is near
        its position limit, the base takes over where it can. The tool stops if it could only move in another direction.

        Args:
            dt (float): The time step. Unused.
            current_pos (StretchJointPositions): The current joint positions.
            current_vel (StretchJointVelocities): The current joint velocities. Unused.
            target_vel (np.ndarray): The desired 6D task space velocity, in the target frame.
            wrist_lookahead_gain (float): Gain factor applied to wrist joint velocities. Accounts for move_by lags.
            target_frame (str): The name of the frame to move.
            allow_base_translation (bool): Whether the base may drive. If False, it only rotates, and the base does
                not take over from the arm or the wrist's yaw joint.

        Returns:
            StretchJointVelocities: The limited velocity commands.
        """
        self.reset()
        kinematics = self._kinematics_solver
        target_vel = np.asarray(target_vel, dtype=float)

        # differential_ik() decides how much the base drives, which is more when the lift or arm are near their limits.
        # It ignores rotation, so nullspace_base_control() then solves for all joints, given how the base drives.
        v_base_world = np.zeros(2)
        if allow_base_translation:
            dq = kinematics.differential_ik(current_pos, target_frame, target_vel)
            v_base_world = _rotation_2d(current_pos.base_theta) @ np.array([dq.base_x, dq.base_y])
        dq = self.scale_to_velocity_limits(kinematics.nullspace_base_control(
            q=current_pos,
            v_ee_local_desired=target_vel,
            v_base_world_desired=v_base_world,
            target_frame=target_frame,
        ))
        dq = self._slow_down_at_position_limits(current_pos, dq, target_frame, allow_base_translation)

        if wrist_lookahead_gain != 1.0:
            dq.wrist_pitch *= wrist_lookahead_gain
            dq.wrist_yaw *= wrist_lookahead_gain
            dq.wrist_roll *= wrist_lookahead_gain
            dq = self._enforce_joint_velocity_limits(dq)
        return dq

    def extend_yaw(self, q: StretchJointPositions, dq: StretchJointVelocities) -> StretchJointVelocities:
        """
        Lets the base take over from the wrist's yaw joint near its limits, without changing how the tool moves.

        All joints slow down equally if the base would drive around the wrist too fast.

        Args:
            q (StretchJointPositions): The current joint positions.
            dq (StretchJointVelocities): The desired velocity commands.

        Returns:
            StretchJointVelocities: The velocity commands, with a slower wrist yaw joint near its limits.
        """
        shifted = self._kinematics_solver.shift_wrist_yaw_to_base(
            q, dq, dq.wrist_yaw * (1 - self.get_wrist_yaw_share(q, dq.wrist_yaw)))
        speed = np.hypot(shifted.base_x - dq.base_x, shifted.base_y - dq.base_y)
        if speed > self._max_yaw_base_speed:
            return StretchJointVelocities.from_numpy(shifted.to_numpy() * self._max_yaw_base_speed / speed)
        return shifted

    def get_wrist_yaw_share(self, q: StretchJointPositions, direction: float) -> float:
        """
        How much of a turn the wrist's yaw joint does itself. The base does the rest.

        Args:
            q (StretchJointPositions): The current joint positions.
            direction (float): Positive to turn left, and negative to turn right.

        Returns:
            float: 1 away from the limits and without extended yaw, down to 0 at the limit in this direction.
        """
        if not self._extended_yaw or direction == 0:
            return 1.0
        room_lower, room_upper = self._room_to_position_limits(q)
        return float(np.clip((room_upper if direction > 0 else room_lower)[5] / self._yaw_blend_margin, 0.0, 1.0))

    def get_base_yaw_velocity(self, q: StretchJointPositions, turn: float) -> StretchJointVelocities:
        """
        The joint velocities with which the base turns the tool, by driving around the wrist.

        Args:
            q (StretchJointPositions): The current joint positions.
            turn (float): How fast to turn, from -1 (right) to 1 (left) times the highest allowed speed.

        Returns:
            StretchJointVelocities: The velocity commands. Only the base moves.
        """
        # The base turns the tool by 1 rad/s here, while the wrist's yaw joint stands still
        dq = self._kinematics_solver.shift_wrist_yaw_to_base(q, StretchJointVelocities(wrist_yaw=1.0), 1.0)
        fastest = min(self._v_max_abs.base_theta, self._max_yaw_base_speed / max(np.hypot(dq.base_x, dq.base_y), 1e-6))
        return StretchJointVelocities.from_numpy(dq.to_numpy() * turn * fastest)

    def update_base(
        self,
        current_pos: StretchJointPositions,
        v_base: np.ndarray,
        target_frame: str = "tool_attachment_site_link",
    ) -> StretchJointVelocities:
        """
        Computes joint velocities that drive the base while the tool holds still.

        The tool holds the pose, and the base keeps the directions, from the first of consecutive calls. The base may
        rotate. Everything stops when a joint reaches its position limit.

        Args:
            current_pos (StretchJointPositions): The current joint positions.
            v_base (np.ndarray): The desired velocity of the base, forward and left, in m/s.
            target_frame (str): The name of the frame that holds still.

        Returns:
            StretchJointVelocities: The limited velocity commands.
        """
        pose = self._kinematics_solver.forward(current_pos, target_frame).copy()
        if self._hold_anchor is None:
            self._hold_anchor = (pose, current_pos.base_theta)
        anchor_pose, anchor_theta = self._hold_anchor

        dq = self.scale_to_velocity_limits(self._kinematics_solver.nullspace_base_control(
            q=current_pos,
            v_ee_local_desired=HOLD_GAIN * pin.log6(pose.actInv(anchor_pose)).vector,
            v_base_world_desired=_rotation_2d(anchor_theta) @ np.asarray(v_base, dtype=float),
            target_frame=target_frame,
        )).to_numpy()

        # Slowing every joint together keeps the tool still
        room_lower, room_upper = self._room_to_position_limits(current_pos)
        moving = dq != 0
        if np.any(moving):
            room = np.where(dq > 0, room_upper, room_lower)[moving]
            dq = dq * np.clip(np.min(room / (np.abs(dq[moving]) * HOLD_LIMIT_HORIZON_S)), 0.0, 1.0)
        return StretchJointVelocities.from_numpy(dq)

    def reset(self) -> None:
        """
        Makes the next update_base() hold the pose that the tool has then.
        """
        self._hold_anchor = None

    def _slow_down_at_position_limits(
        self,
        q: StretchJointPositions,
        dq: StretchJointVelocities,
        target_frame: str,
        allow_base_translation: bool,
    ) -> StretchJointVelocities:
        """
        Brakes for the joints' position limits, without sending the tool in another direction.

        Args:
            q (StretchJointPositions): The current joint positions.
            dq (StretchJointVelocities): The desired velocity commands.
            target_frame (str): The name of the frame that should keep its direction.
            allow_base_translation (bool): Whether the base may take over from joints that are near their limits.

        Returns:
            StretchJointVelocities: The limited velocity commands.
        """
        kinematics = self._kinematics_solver
        room_lower, room_upper = self._room_to_position_limits(q)
        lag = self._acceleration.to_numpy() * REACTION_TIME_S

        def braking_speed(room):
            return np.sqrt(lag**2 + 2 * self._acceleration.to_numpy() * np.maximum(room, 0.0)) - lag

        slowest, fastest = (StretchJointVelocities.from_numpy(v) for v in (-braking_speed(room_lower), braking_speed(room_upper)))

        if allow_base_translation:
            dq = self.extend_yaw(q, dq)
            if self._extended_yaw:
                wrist_yaw = np.clip(dq.wrist_yaw, slowest.wrist_yaw, fastest.wrist_yaw)
                dq = kinematics.shift_wrist_yaw_to_base(q, dq, dq.wrist_yaw - wrist_yaw)
            dq = kinematics.shift_arm_to_base(dq, dq.arm - np.clip(dq.arm, slowest.arm, fastest.arm))
            dq = self.scale_to_velocity_limits(dq)

        desired = dq.to_numpy()
        clipped = np.clip(desired, slowest.to_numpy(), fastest.to_numpy())
        limited = ~np.isclose(clipped, desired, rtol=1e-9, atol=1e-12)
        if not np.any(limited):
            return dq

        # Compare the tool's motion with and without the joints that are near their limits
        wanted, remaining = (
            kinematics.forward_velocity(q, StretchJointVelocities.from_numpy(v), target_frame)
            for v in (desired, np.where(limited, 0.0, desired))
        )
        deviation = 180.0
        size = np.linalg.norm(wanted[:3]) * np.linalg.norm(remaining[:3])
        if np.linalg.norm(wanted[:3]) > TURNING_IN_PLACE_M * np.linalg.norm(wanted[3:]) and size > 1e-12:
            deviation = np.degrees(np.arccos(np.clip(wanted[:3] @ remaining[:3] / size, -1.0, 1.0)))
        slow_all = np.interp(deviation, [SMALL_DEVIATION_DEG, LARGE_DEVIATION_DEG], [0.0, 1.0])
        ratio = np.min(clipped[limited] / desired[limited])
        return StretchJointVelocities.from_numpy(slow_all * ratio * desired + (1 - slow_all) * clipped)


def _rotation_2d(angle: float) -> np.ndarray:
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
