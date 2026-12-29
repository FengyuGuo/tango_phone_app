#!/usr/bin/env python
"""Convert a Tango Sensor Recorder session to ROS 1 IMU and RGB-D topics."""

from __future__ import print_function

import argparse
from bisect import bisect_left
from collections import Counter
import csv
import glob
from heapq import merge
import os
import struct
import tempfile
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import rosbag
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Header

from convert_tango_bag import (compressed_tango_images, find_topic, imu_messages,
                               ordered_image_payloads, ros_time, tango_image_records)
from tango_camera_model import COLOR_INFO, load_camera_info

FISHEYE = "/cam0/image_raw/compressed"
COLOR = "/color/image_raw/compressed"
DEPTH = "/depth/aligned_to_color/image_raw"
FRAME = struct.Struct("<qIIII16f")


def frames(path, metadata_only=False, check_order=True):
    previous = 0
    with open(path, "rb") as source:
        while True:
            header = source.read(FRAME.size)
            if not header:
                return
            if len(header) != FRAME.size:
                raise ValueError("Incomplete frame header in " + path)
            values = FRAME.unpack(header)
            stamp, width, height, encoding, size = values[:5]
            if stamp <= 0 or (check_order and stamp <= previous) or size > 64 * 1024 * 1024:
                raise ValueError("Invalid timestamp or size in " + path)
            previous = stamp
            pose = np.array(values[5:], dtype=np.float64).reshape(4, 4, order="F")
            if metadata_only:
                source.seek(size, os.SEEK_CUR)
                payload = None
            else:
                payload = source.read(size)
                if len(payload) != size:
                    raise ValueError("Incomplete frame payload in " + path)
            yield stamp, width, height, encoding, pose, payload


def read_imu(session):
    streams = {1: {}, 4: {}}
    with open(os.path.join(session, "imu.csv")) as source:
        for row in csv.DictReader(source):
            streams[int(row["type"])][int(row["timestamp_ns"])] = tuple(
                float(row[axis]) for axis in ("x", "y", "z"))
    return sorted(streams[1].items()), sorted(streams[4].items())


def encode(stamp, topic, frame_id, pixels, color):
    suffix = ".jpg" if color else ".png"
    ok, data = cv2.imencode(suffix, pixels)
    if not ok:
        raise ValueError("Image compression failed for " + topic)
    result = CompressedImage()
    result.header = Header(stamp=ros_time(stamp), frame_id=frame_id)
    result.format = "bgr8; jpeg compressed bgr8" if color else "mono8; png compressed"
    result.data = data.tobytes()
    return stamp, topic, result


def camera_records(path, check_order=True):
    for stamp, width, height, encoding, _, payload in frames(path, check_order=check_order):
        yield stamp, (width, height, encoding), payload


def images(records, topic):
    for stamp, metadata, payload in records:
        width, height, encoding = metadata
        if encoding == 5 and topic == COLOR:
            if not (payload.startswith(b"\xff\xd8") and payload.endswith(b"\xff\xd9")):
                raise ValueError("Invalid color JPEG frame at {}".format(stamp))
            message = CompressedImage()
            message.header = Header(stamp=ros_time(stamp), frame_id="color_optical")
            message.format = "bgr8; jpeg compressed bgr8"
            message.data = payload
            yield stamp, topic, message
            continue
        data = np.frombuffer(payload, dtype=np.uint8)
        if encoding == 1:
            pixels = data.reshape(height, width)
        elif encoding == 2:
            pixels = cv2.cvtColor(data.reshape(height * 3 // 2, width), cv2.COLOR_YUV2BGR_NV21)
        elif encoding == 3:
            rgba = data.reshape(height, width, 4)
            conversion = cv2.COLOR_RGBA2GRAY if topic == FISHEYE else cv2.COLOR_RGBA2BGR
            pixels = cv2.cvtColor(rgba, conversion)
        else:
            raise ValueError("Unknown camera encoding: {}".format(encoding))
        color = topic == COLOR
        yield encode(stamp, topic, "color_optical" if color else "fisheye_optical", pixels, color)


def fisheye_messages(session):
    path = os.path.join(session, "fisheye.bin")
    if os.path.getsize(path):
        records = camera_records(path, check_order=False)
        return images(ordered_image_payloads(records), FISHEYE)

    # Older Recorder versions saved a Tango dataset when live fisheye frames
    # were unavailable. Keep their original frames when converting those sessions.
    bag_paths = []
    for directory, _, files in os.walk(os.path.join(session, "tango")):
        bag_paths.extend(os.path.join(directory, name) for name in files if name.endswith(".bag"))

    def dataset_records():
        for path in sorted(bag_paths):
            with rosbag.Bag(path) as source:
                topics = source.get_type_and_topic_info().topics
                if not any(name.lstrip("/") == "feature_tracking_primary/data" for name in topics):
                    continue
                topic = find_topic(source, "feature_tracking_primary/data", "tango_msgs/TangoImage")
                for record in tango_image_records(source, topic):
                    yield record

    return compressed_tango_images(dataset_records(), FISHEYE, "fisheye_optical")


def color_messages(session):
    info = load_camera_info(os.path.join(session, "color_calibration.txt"))
    records = camera_records(os.path.join(session, "color.bin"))
    for stamp, topic, image in images(records, COLOR):
        info.header = image.header
        yield stamp, COLOR_INFO, info
        yield stamp, topic, image


def project(points, width, height, calibration):
    _, _, model, fx, fy, cx, cy, k1, k2, p1, p2, k3 = calibration
    points = points[np.isfinite(points).all(axis=1) & (points[:, 2] > 0)]
    x, y = (points[:, :2] / points[:, 2:3]).T
    r2 = x*x + y*y
    if model == 1 and abs(k1) > 1e-8:
        r = np.sqrt(r2)
        scale = np.full_like(r, 2 * np.tan(k1 / 2) / k1)
        np.divide(np.arctan(2 * r * np.tan(k1 / 2)), k1 * r, out=scale, where=r > 0)
        x, y = x * scale, y * scale
    elif model in (2, 3, 4):
        radial = 1 + k1*r2 + k2*r2*r2
        if model == 3:
            radial += p1*r2*r2*r2
        if model == 4:
            radial += k3*r2*r2*r2
            x, y = (x*radial + 2*p1*x*y + p2*(r2 + 2*x*x),
                    y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y)
        else:
            x, y = x*radial, y*radial
    elif model not in (0, 1):
        raise ValueError("Unsupported Tango color calibration model {}".format(model))

    u, v = np.rint(x*fx + cx), np.rint(y*fy + cy)
    millimeters = np.rint(points[:, 2] * 1000)
    inside = ((u >= 0) & (u < width) & (v >= 0) & (v < height)
              & (millimeters > 0) & (millimeters <= 65535))
    pixels = v[inside].astype(np.int64) * width + u[inside].astype(np.int64)
    z_buffer = np.full(width * height, 65536, dtype=np.int32)
    np.minimum.at(z_buffer, pixels, millimeters[inside].astype(np.int32))
    z_buffer[z_buffer == 65536] = 0
    return z_buffer.astype("<u2").tobytes()


def calibrated_color_from_depth(session):
    paths = glob.glob(os.path.join(session, "tango", "*", "calibration.xml"))
    if len(paths) != 1:
        return None
    # Tango calibration uses frame 100 for the IMU, 1 for color and 3 for depth.
    # Each A_q_B is xyzw and A_p_B is in meters.
    try:
        rig = ET.parse(paths[0]).getroot()
        transforms = {}
        for frame in ("1", "3"):
            node = rig.find("./extrinsic_calibration[@frame_A_id='100'][@frame_B_id='{}']".format(frame))
            if node is None:
                return None
            translation = np.fromstring(node.findtext("A_p_B", "").strip(" []\n"), sep=";")
            quaternion = np.fromstring(node.findtext("A_q_B", "").strip(" []\n"), sep=";")
            if (translation.size != 3 or quaternion.size != 4 or
                    not np.isfinite(np.r_[translation, quaternion]).all() or
                    abs(np.linalg.norm(quaternion) - 1) > 0.01):
                return None
            x, y, z, w = quaternion / np.linalg.norm(quaternion)
            transform = np.eye(4)
            transform[:3, :3] = [
                [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
                [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
                [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)],
            ]
            transform[:3, 3] = translation
            transforms[frame] = transform
        return np.linalg.solve(transforms["1"], transforms["3"])
    except (IOError, ValueError, ET.ParseError):
        return None


def aligned_depth(session, max_delta_ns):
    calibration = np.loadtxt(os.path.join(session, "color_calibration.txt"))
    fixed = calibrated_color_from_depth(session)
    colors = [(stamp, width, height, pose)
              for stamp, width, height, _, pose, _ in frames(
                  os.path.join(session, "color.bin"), metadata_only=True)
              if fixed is not None or np.isfinite(pose).all()]
    if not colors:
        return
    times = [color[0] for color in colors]
    last_color = -1
    static_count = 0
    for stamp, size, _, encoding, pose, data in frames(os.path.join(session, "depth.bin")):
        if encoding != 4 or len(data) != size * 16:
            raise ValueError("Invalid XYZC point cloud")
        index = bisect_left(times, stamp)
        candidates = range(max(0, index - 1), min(index + 1, len(colors)))
        nearest = min(candidates, key=lambda i: abs(times[i] - stamp))
        color_stamp, width, height, color_pose = colors[nearest]
        delta = abs(color_stamp - stamp)
        if delta > max_delta_ns or color_stamp <= last_color:
            continue
        if width != calibration[0] or height != calibration[1]:
            raise ValueError("Color frame size does not match Tango calibration")

        if np.isfinite(pose).all() and np.isfinite(color_pose).all():
            color_from_depth = np.linalg.solve(color_pose, pose)
        elif fixed is not None and delta <= 20000000:
            # Without tracking poses, minimize the uncorrected motion between frames.
            color_from_depth = fixed
            static_count += 1
        else:
            continue
        cloud = np.frombuffer(data, dtype="<f4").reshape(-1, 4)
        points = cloud[cloud[:, 3] > 0, :3]
        points = np.dot(points, color_from_depth[:3, :3].T) + color_from_depth[:3, 3]
        message = Image()
        message.header = Header(stamp=ros_time(color_stamp), frame_id="color_optical")
        message.height = height
        message.width = width
        message.encoding = "16UC1"
        message.is_bigendian = 0
        message.step = width * 2
        message.data = project(points, width, height, calibration)
        yield color_stamp, DEPTH, message
        last_color = color_stamp
    if static_count:
        print("{} depth frames used static Tango calibration without motion compensation.".format(
            static_count))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", help="directory pulled from /sdcard/TangoRecorder")
    parser.add_argument("output", help="new ROS 1 bag")
    parser.add_argument("--max-rgbd-delta-ms", type=float, default=60.0)
    args = parser.parse_args()
    if not np.isfinite(args.max_rgbd_delta_ms) or args.max_rgbd_delta_ms <= 0:
        parser.error("--max-rgbd-delta-ms must be a finite positive number")
    args.imu_frame = "imu"
    args.imu_topic = "/imu"
    args.max_accel_gap_ms = 50.0
    session = args.session
    # Exclusive output creation protects existing recordings.
    temporary = None
    try:
        if os.path.exists(args.output):
            raise ValueError("Output already exists: " + args.output)
        accel, gyro = read_imu(session)
        fd, temporary = tempfile.mkstemp(prefix=".recorder-", dir=os.path.dirname(
            os.path.abspath(args.output)))
        os.close(fd)
        streams = merge(imu_messages(accel, gyro, args), fisheye_messages(session),
                        color_messages(session),
                        aligned_depth(session, args.max_rgbd_delta_ms * 1000000))
        counts = Counter()
        with rosbag.Bag(temporary, "w") as output:
            for stamp, topic, message in streams:
                output.write(topic, message, ros_time(stamp))
                counts[topic] += 1
        if not counts:
            raise ValueError("No usable sensor messages")
        os.link(temporary, args.output)
        for topic in (args.imu_topic, FISHEYE, COLOR, COLOR_INFO, DEPTH):
            print("{}: {}".format(topic, counts[topic]))
        missing = [topic for topic in (args.imu_topic, FISHEYE, COLOR, DEPTH) if not counts[topic]]
        if missing:
            parser.exit(2, "Partial bag saved; streams with no usable data: {}\n".format(
                ", ".join(missing)))
    except (ValueError, IOError, OSError, rosbag.ROSBagException) as error:
        parser.exit(1, "{}: {}\n".format(parser.prog, error))
    finally:
        if temporary is not None:
            os.unlink(temporary)


if __name__ == "__main__":
    main()
