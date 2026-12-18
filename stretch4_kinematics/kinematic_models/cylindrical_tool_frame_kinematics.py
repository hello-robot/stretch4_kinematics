from stretch4_kinematics.kinematic_models.base_kinematic_models import StretchKinematics
from stretch4_kinematics.kinematic_models.utils import DEFAULT_TOOL_NAME

class CylindricalToolFrameKinematics(StretchKinematics):
    def __init__(self, use_calibrated_urdf: bool = False, tool_name: str = DEFAULT_TOOL_NAME):
        """
        Kinematic model for the constrained "Cylindrical" control mode.
        Locks base translation (X/Y) and all wrist orientation joints (yaw, pitch, roll). 
        Resolves task-space translation at the grasp center solely using base rotation (theta), 
        lift (Z), and telescoping arm extension (radius), tracking a cylindrical coordinate grid.

        Args:
            use_calibrated_urdf (bool): Whether to use the calibrated URDF model.
            tool_name (str): The end of arm tool to model, as robot_params names it. Defaults to the SG4 gripper.
        """
        super().__init__(use_calibrated_urdf, tool_name)
        raise NotImplementedError(
            "CylindricalToolFrameKinematics is under active development and not yet implemented."
        )
