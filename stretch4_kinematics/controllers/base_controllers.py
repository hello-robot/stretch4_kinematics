import copy
from dataclasses import replace
import numpy as np
import pinocchio as pin

from stretch4_kinematics.state.joint_positions import StretchJointPositions
from stretch4_kinematics.state.joint_velocities import StretchJointVelocities

class StretchVelocityController:
    """
    Base velocity controller class for the Stretch 4 robot.
    Provides utilities for enforcing joint velocity and position limits.
    """
    def __init__(self):
        """
        Initializes the StretchVelocityController base class, defining maximum 
        joint velocities for safety clamping.
        """
        # joint velocity limits
        self._v_max_abs = StretchJointVelocities(
            base_x=0.15,
            base_y=0.15,
            base_theta=np.deg2rad(60),
            lift=0.1,
            arm=0.1,
            wrist_yaw=np.deg2rad(60),
            wrist_pitch=np.deg2rad(60),
            wrist_roll=np.deg2rad(60)
        )

        # How fast the joints can slow down for their position limits
        self._acceleration = StretchJointVelocities(
            base_x=0.25,
            base_y=0.25,
            base_theta=2.0,
            lift=0.3,
            arm=0.4,
            wrist_yaw=7.0,
            wrist_pitch=7.0,
            wrist_roll=7.0
        )

        # joint position limits. The base has none.
        self._position_lower = StretchJointPositions.from_numpy(np.full(8, -np.inf))
        self._position_upper = StretchJointPositions.from_numpy(np.full(8, np.inf))

    def set_joint_limits(
        self,
        velocity: StretchJointVelocities = None,
        acceleration: StretchJointVelocities = None,
    ) -> None:
        """
        Replaces the speed limits and accelerations, for example with those of the robot that is being controlled.

        Args:
            velocity (StretchJointVelocities): The highest speeds, in m/s and rad/s. None keeps the current ones.
            acceleration (StretchJointVelocities): The accelerations, in m/s^2 and rad/s^2. None keeps the current ones.
        """
        self._v_max_abs = velocity or self._v_max_abs
        self._acceleration = acceleration or self._acceleration

    def set_position_limits(self, lower: dict[str, float], upper: dict[str, float]) -> None:
        """
        Replaces the position limits of some joints. Those that are left out stay the same.

        Args:
            lower (dict[str, float]): The lowest position by joint name, in meters or radians.
            upper (dict[str, float]): The highest position by joint name, in meters or radians.
        """
        self._position_lower = replace(self._position_lower, **lower)
        self._position_upper = replace(self._position_upper, **upper)

    def scale_to_velocity_limits(self, v: StretchJointVelocities) -> StretchJointVelocities:
        """
        Slows all joints equally, so that none exceeds its velocity limit.
        Unlike clipping each joint, this keeps the direction in which the tool moves.

        Args:
            v (StretchJointVelocities): The desired velocity commands.

        Returns:
            StretchJointVelocities: The limited velocity commands.
        """
        velocities = v.to_numpy()
        ratio = np.max(np.abs(velocities) / self._v_max_abs.to_numpy())
        return StretchJointVelocities.from_numpy(velocities / ratio) if ratio > 1 else v

    def get_joints_at_limit(self, q: StretchJointPositions, tolerance: float = 0.02) -> list[str]:
        """
        The joints that are at their position limits.

        Args:
            q (StretchJointPositions): The joint positions.
            tolerance (float): How close counts as at the limit, in meters or radians.

        Returns:
            list[str]: The joint names.
        """
        room_lower, room_upper = self._room_to_position_limits(q)
        return [name for name, lower, upper in zip(q.get_joint_names(), room_lower, room_upper) if min(lower, upper) < tolerance]

    def _room_to_position_limits(self, q: StretchJointPositions) -> tuple[np.ndarray, np.ndarray]:
        """
        How far each joint can still move down and up. Negative if it is past its limit.
        """
        positions = q.to_numpy()
        return positions - self._position_lower.to_numpy(), self._position_upper.to_numpy() - positions

    def _enforce_joint_velocity_limits(
        self,
        v_desired: StretchJointVelocities,
    ) -> StretchJointVelocities:
        """
        Enforces joint velocity limits on the desired velocity commands.
        
        Args:
            v_desired (StretchJointVelocities): The desired velocity commands.
            
        Returns:
            StretchJointVelocities: The limited velocity commands.
        """
        v_limited = copy.deepcopy(v_desired)

        # clip each joint
        v_limited.base_x = np.clip(
            v_limited.base_x,
            -self._v_max_abs.base_x,
            self._v_max_abs.base_x
        )
        v_limited.base_y = np.clip(
            v_limited.base_y,
            -self._v_max_abs.base_y,
            self._v_max_abs.base_y
        )
        v_limited.base_theta = np.clip(
            v_limited.base_theta,
            -self._v_max_abs.base_theta,
            self._v_max_abs.base_theta
        )
        v_limited.lift = np.clip(
            v_limited.lift,
            -self._v_max_abs.lift,
            self._v_max_abs.lift
        )
        v_limited.arm = np.clip(
            v_limited.arm,
            -self._v_max_abs.arm,
            self._v_max_abs.arm
        )
        v_limited.wrist_yaw = np.clip(
            v_limited.wrist_yaw,
            -self._v_max_abs.wrist_yaw,
            self._v_max_abs.wrist_yaw
        )
        v_limited.wrist_pitch = np.clip(
            v_limited.wrist_pitch,
            -self._v_max_abs.wrist_pitch,
            self._v_max_abs.wrist_pitch
        )
        v_limited.wrist_roll = np.clip(
            v_limited.wrist_roll,
            -self._v_max_abs.wrist_roll,
            self._v_max_abs.wrist_roll
        )
        return v_limited

    def _enforce_joint_position_limits(self, q_desired: StretchJointPositions) -> StretchJointPositions:
        """
        Enforces joint position limits on the desired joint positions.
        Currently a placeholder that returns the input positions unchanged.

        Args:
             q_desired (StretchJointPositions): The desired joint positions.

        Returns:
             StretchJointPositions: The joint positions after enforcing limits.
        """
        q_limited = copy.deepcopy(q_desired)
        # TODO: Implement limits
        return q_limited

    def update(
        self,
        dt: float,
        current_pos: StretchJointPositions,
        current_vel: StretchJointVelocities,
        target_vel: np.ndarray
    ) -> StretchJointVelocities:
        """
        Abstract method to update the controller. Must be implemented by subclasses.

        Provide either a target_pose, or a target_xyz and target_quat/target_rpy.
        If target_pose is provided, the other arguments will be ignored.

        Args:
            dt (float): Time step since last update.
            current_pos (StretchJointPositions): Current joint positions.
            current_vel (StretchJointVelocities): Current joint velocities.
            target_vel (np.ndarray): The desired task space velocity (6D twist).

        Returns:
            StretchJointVelocities: The computed joint velocities.
        """
        raise NotImplementedError()


class StretchTrackingController:
    """
    Abstract class for tracking controllers.
    """
    def __init__(self):
        """
        Initializes the tracking controller.
        """
        pass

    def _parse_target_input(
        self,
        target_pose,
        target_xyz,
        target_quat,
        target_rpy
    ) -> pin.SE3:
        """
        Parses the provided target inputs into a standard pin.SE3 pose object.
        Provide either a target_pose, or a target_xyz and target_quat/target_rpy.
        If target_pose is provided, the other arguments will be ignored.

        Args:
            target_pose (pin.SE3, optional): The desired pose of the target frame in the world frame.
            target_xyz (np.ndarray, optional): The desired position of the target frame in the world frame.
            target_quat (np.ndarray, optional): The desired orientation of the target frame as a quaternion (scalar-last: [x, y, z, w]).
            target_rpy (np.ndarray, optional): The desired orientation of the target frame as RPY angles (radians).

        Returns:
            pin.SE3: The parsed target pose.

        Raises:
            ValueError: If both target_pose and target_xyz are None.
        """
        if target_pose is None:
            if target_xyz is None:
                raise ValueError("Must specify either 'target_pose' or 'target_xyz' position.")
            
            # Position
            translation = np.array(target_xyz, dtype=float)
            
            # Orientation
            if target_quat is not None:
                # Normalize quaternion to prevent numerical issues
                q_xyzw = np.array(target_quat, dtype=float)
                q_xyzw /= np.linalg.norm(q_xyzw)
                # Pinocchio Quaternion constructor signature: Quaternion(w, x, y, z)
                rotation = pin.Quaternion(q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]).matrix()
            elif target_rpy is not None:
                # Convert RPY (Roll-Pitch-Yaw) in radians to a rotation matrix
                rotation = pin.rpy.rpyToMatrix(np.array(target_rpy, dtype=float))
            else:
                # Default to identity rotation if none specified
                rotation = np.eye(3)
                
            target_pose = pin.SE3(rotation, translation)

            return target_pose
        else:
            return target_pose

    def update(
        self,
        dt: float,
        current_pos: StretchJointPositions,
        current_vel: StretchJointVelocities,
        target_pose: pin.SE3 = None,
        target_xyz: np.ndarray = None,
        target_quat: np.ndarray = None,
        target_rpy: np.ndarray = None,
    ) -> StretchJointVelocities:
        """
        Abstract method to update the controller. Must be implemented by subclasses.

        Provide either a target_pose, or a target_xyz and target_quat/target_rpy.
        If target_pose is provided, the other arguments will be ignored.

        Args:
            dt (float): Time step since last update.
            current_pos (StretchJointPositions): Current joint positions.
            current_vel (StretchJointVelocities): Current joint velocities.
            target_pose (pin.SE3, optional): The desired pose of the target frame in the world frame.
            target_xyz (np.ndarray, optional): The desired position of the target frame in the world frame.
            target_quat (np.ndarray, optional): The desired orientation of the target frame as a quaternion (scalar-last: [x, y, z, w]).
            target_rpy (np.ndarray, optional): The desired orientation of the target frame as RPY angles (radians).

        Returns:
            StretchJointVelocities: The computed joint velocities.
        """
        raise NotImplementedError()
