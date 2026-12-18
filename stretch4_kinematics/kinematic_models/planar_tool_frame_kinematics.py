from stretch4_kinematics.kinematic_models.base_kinematic_models import StretchKinematics
from stretch4_kinematics.kinematic_models.utils import DEFAULT_TOOL_NAME

class PlanarToolFrameKinematics(StretchKinematics):
    def __init__(self, use_calibrated_urdf: bool = False, tool_name: str = DEFAULT_TOOL_NAME):
        """
        Kinematic model for the gravity-aligned "Planar Tool Frame" control mode.
        Projects the tool's X (forward) and Y (left) axes onto the horizontal ground plane 
        while aligning the Z axis with gravity. This enables camera-intuitive planar 
        manipulation, preventing the tool from digging into the floor or lifting up when pitched.

        Args:
            use_calibrated_urdf (bool): Whether to use the calibrated URDF model.
            tool_name (str): The end of arm tool to model, as robot_params names it. Defaults to the SG4 gripper.
        """
        super().__init__(use_calibrated_urdf, tool_name)
        raise NotImplementedError(
            "PlanarToolFrameKinematics is under active development and not yet implemented."
        )
