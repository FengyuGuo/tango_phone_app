"""ROS CameraInfo for the recorder's unrectified color images."""

import numpy as np
from sensor_msgs.msg import CameraInfo

COLOR_INFO = "/color/camera_info"


def load_camera_info(path):
    width, height, model, fx, fy, cx, cy, k1, k2, d3, d4, d5 = np.loadtxt(path)
    if not np.isfinite([width, height, model, fx, fy, cx, cy, k1, k2, d3, d4, d5]).all():
        raise ValueError("Non-finite Tango color calibration")
    if min(width, height, fx, fy) <= 0 or width != int(width) or height != int(height):
        raise ValueError("Invalid Tango color camera dimensions or focal lengths")
    info = CameraInfo()
    info.width, info.height = int(width), int(height)
    info.header.frame_id = "color_optical"
    info.K = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
    info.R = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    info.P = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    info.distortion_model = "plumb_bob"
    if model == 0:
        info.D = [0.0] * 5
    elif model == 1:
        info.distortion_model = "tango_fov"
        info.D = [k1]
    elif model == 2:
        info.D = [k1, k2, 0.0, 0.0, 0.0]
    elif model == 3:
        info.D = [k1, k2, 0.0, 0.0, d3]
    elif model == 4:
        info.D = [k1, k2, d3, d4, d5]
    else:
        raise ValueError("Unsupported Tango color calibration model {}".format(model))
    return info
