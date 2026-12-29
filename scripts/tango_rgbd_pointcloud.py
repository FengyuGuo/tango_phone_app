#!/usr/bin/env python
"""Publish RGB PointCloud2 while playing a converted Tango ROS 1 bag."""

from __future__ import print_function

import argparse

import cv2
import message_filters
import numpy as np
import rospy
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2, PointField

from tango_camera_model import COLOR_INFO, load_camera_info

POINT_LAYOUT = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])
POINT_FIELDS = [PointField(name=name, offset=4*i, datatype=PointField.FLOAT32, count=1)
                for i, name in enumerate(POINT_LAYOUT.names)]


def camera_rays(u, v, info):
    matrix = np.asarray(info.K, dtype=np.float64).reshape(3, 3)
    distortion = np.asarray(info.D, dtype=np.float64)
    if (not np.isfinite(matrix).all() or not np.isfinite(distortion).all()
            or matrix[0, 0] <= 0 or matrix[1, 1] <= 0):
        raise ValueError("Invalid camera intrinsics")

    pixels = np.stack((u, v), axis=-1).astype(np.float64)
    if not len(pixels):
        return pixels
    if info.distortion_model == "tango_fov":
        x = (u - matrix[0, 2]) / matrix[0, 0]
        y = (v - matrix[1, 2]) / matrix[1, 1]
        if distortion.size != 1 or abs(distortion[0]) >= np.pi:
            raise ValueError("Invalid Tango FOV coefficient")
        w = distortion[0]
        if abs(w) > 1e-8:
            radius = np.hypot(x, y)
            angle = radius * w
            scale = np.full_like(radius, w / (2 * np.tan(w / 2)))
            np.divide(np.tan(angle), 2 * np.tan(w / 2) * radius, out=scale, where=radius != 0)
            scale[np.abs(angle) >= np.pi / 2] = np.nan
            x, y = x*scale, y*scale
        return np.stack((x, y), axis=-1)
    if info.distortion_model == "equidistant":
        return cv2.fisheye.undistortPoints(pixels.reshape(-1, 1, 2), matrix, distortion).reshape(-1, 2)
    if info.distortion_model in ("", "plumb_bob", "rational_polynomial"):
        return cv2.undistortPoints(pixels.reshape(-1, 1, 2), matrix, distortion).reshape(-1, 2)
    raise ValueError("Unknown camera distortion model: " + info.distortion_model)


def colorize(color, depth, info):
    if depth.encoding not in ("16UC1", "mono16"):
        raise ValueError("Expected a 16-bit depth image in millimeters")
    if (depth.width, depth.height) != (info.width, info.height):
        raise ValueError("Depth dimensions differ from the color calibration")
    if depth.header.frame_id != color.header.frame_id:
        raise ValueError("RGB-D frames must share the same optical frame")
    if info.header.frame_id and depth.header.frame_id != info.header.frame_id:
        raise ValueError("CameraInfo and image frame IDs differ")

    if depth.step < depth.width * 2 or len(depth.data) != depth.step * depth.height:
        raise ValueError("Invalid depth image stride or data length")
    samples = np.ndarray((depth.height, depth.width),
                         dtype=">u2" if depth.is_bigendian else "<u2",
                         buffer=depth.data, strides=(depth.step, 2))
    bgr = cv2.imdecode(np.frombuffer(color.data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape[:2] != samples.shape:
        raise ValueError("Color image dimensions differ from depth")

    v, u = samples.nonzero()
    rays = camera_rays(u, v, info)
    valid = np.isfinite(rays).all(axis=1)
    v, u, rays = v[valid], u[valid], rays[valid]
    z = samples[v, u].astype(np.float32) * 0.001
    blue, green, red = bgr[v, u].astype(np.uint32).T
    points = np.empty(z.size, dtype=POINT_LAYOUT)
    points["x"] = rays[:, 0] * z
    points["y"] = rays[:, 1] * z
    points["z"] = z
    points["rgb"] = (red << 16) | (green << 8) | blue

    cloud = PointCloud2()
    cloud.header = depth.header
    cloud.height = 1
    cloud.width = points.size
    cloud.fields = POINT_FIELDS
    cloud.is_bigendian = False
    cloud.point_step = POINT_LAYOUT.itemsize
    cloud.row_step = cloud.width * cloud.point_step
    cloud.is_dense = True
    cloud.data = points.tobytes()
    return cloud


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", help="color_calibration.txt for older bags without CameraInfo")
    parser.add_argument("--color", default="/color/image_raw/compressed")
    parser.add_argument("--depth", default="/depth/aligned_to_color/image_raw")
    parser.add_argument("--camera-info", default=COLOR_INFO)
    parser.add_argument("--output", default="/tango/points_rgb")
    args = parser.parse_args(rospy.myargv()[1:])
    try:
        fixed_info = load_camera_info(args.calibration) if args.calibration else None
    except (IOError, ValueError) as error:
        parser.error(str(error))

    rospy.init_node("tango_rgbd_pointcloud")
    publisher = rospy.Publisher(args.output, PointCloud2, queue_size=2)

    def publish(color, depth, info=None):
        try:
            publisher.publish(colorize(color, depth, fixed_info if info is None else info))
        except (ValueError, cv2.error) as error:
            rospy.logwarn_throttle(5, "Cannot colorize Tango depth: %s" % error)

    subscriptions = [
        message_filters.Subscriber(args.color, CompressedImage),
        message_filters.Subscriber(args.depth, Image),
    ]
    if fixed_info is None:
        camera_info = message_filters.Subscriber(args.camera_info, CameraInfo)
        subscriptions.append(camera_info)

        def warn_missing_calibration(_):
            if camera_info.sub.get_num_connections() == 0:
                rospy.logwarn_throttle(
                    5, "No publisher on %s. For a bag without CameraInfo, start this node "
                    "with --calibration /path/to/color_calibration.txt." % args.camera_info)

        subscriptions[1].registerCallback(warn_missing_calibration)
    sync = message_filters.TimeSynchronizer(subscriptions, 10)
    sync.registerCallback(publish)
    rospy.loginfo("Publishing %s. Set RViz Fixed Frame to color_optical.", args.output)
    rospy.spin()


if __name__ == "__main__":
    main()
