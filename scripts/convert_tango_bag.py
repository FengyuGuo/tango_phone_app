#!/usr/bin/env python
"""Convert a Tango ROS 1 dataset to standard IMU and PNG CompressedImage topics."""

from __future__ import print_function

import argparse
from bisect import bisect_right
from collections import defaultdict
from heapq import merge
import os
import sys
import tempfile

import cv2
import numpy as np
import rosbag
from genpy import Time
from sensor_msgs.msg import CompressedImage, Imu

NS_PER_SECOND = 1000000000
ACCELEROMETER = 1
GYROSCOPE = 4
GYROSCOPE_UNCALIBRATED = 16


def ros_time(timestamp_ns):
    return Time(*divmod(timestamp_ns, NS_PER_SECOND))


def find_topic(bag, name, message_type):
    for actual, info in bag.get_type_and_topic_info().topics.items():
        if actual.lstrip("/") == name.lstrip("/"):
            if info.msg_type != message_type:
                raise ValueError("Unexpected message type on {}".format(actual))
            return actual
    raise ValueError("Missing input topic {}".format(name))


def select_stream(streams, sensor_types, sensor_id, name):
    for sensor_type in sensor_types:
        candidates = sorted(
            key for key in streams
            if key[0] == sensor_type and (sensor_id is None or key[1] == sensor_id)
        )
        if len(candidates) > 1:
            raise ValueError("Multiple {} streams {}. Specify --{}-id.".format(
                name, [key[1] for key in candidates], name))
        if candidates:
            key = candidates[0]
            return key, sorted(streams[key].items())
    raise ValueError("No {} samples found".format(name))


def read_imu(bag, sensor_topic, args):
    streams = defaultdict(dict)
    for _, event, _ in bag.read_messages(topics=[sensor_topic]):
        if event.type in (ACCELEROMETER, GYROSCOPE, GYROSCOPE_UNCALIBRATED):
            streams[event.type, event.sensor][event.timestamp_ns] = (event.x, event.y, event.z)
    accel_key, accel = select_stream(streams, (ACCELEROMETER,), args.accel_id, "accel")
    gyro_key, gyro = select_stream(
        streams, (GYROSCOPE, GYROSCOPE_UNCALIBRATED), args.gyro_id, "gyro")
    print("Accelerometer ID {}: {} samples. Gyroscope ID {}, type {}: {} samples.".format(
        accel_key[1], len(accel), gyro_key[1], gyro_key[0], len(gyro)))
    return accel, gyro


def imu_messages(accel, gyro, args):
    accel_times = [stamp for stamp, _ in accel]
    max_gap_ns = args.max_accel_gap_ms * 1000000
    sequence = 0
    for stamp, angular_velocity in gyro:
        right = bisect_right(accel_times, stamp)
        if right and accel_times[right - 1] == stamp:
            acceleration = accel[right - 1][1]
        else:
            if right == 0 or right == len(accel):
                continue
            left_time, left_value = accel[right - 1]
            right_time, right_value = accel[right]
            if right_time - left_time > max_gap_ns:
                continue
            fraction = float(stamp - left_time) / (right_time - left_time)
            acceleration = tuple(
                start + fraction * (end - start)
                for start, end in zip(left_value, right_value)
            )
        message = Imu()
        message.header.seq = sequence
        message.header.stamp = ros_time(stamp)
        message.header.frame_id = args.imu_frame
        message.orientation.w = 1.0
        message.orientation_covariance[0] = -1.0
        message.angular_velocity.x, message.angular_velocity.y, message.angular_velocity.z = angular_velocity
        message.linear_acceleration.x, message.linear_acceleration.y, message.linear_acceleration.z = acceleration
        yield stamp, args.imu_topic, message
        sequence += 1


def ordered_image_payloads(records):
    # Keep only metadata in memory. Camera acquisition timestamps can arrive
    # out of order relative to bag receive timestamps or Tango bag file splits.
    with tempfile.TemporaryFile() as spool:
        index = []
        for stamp, metadata, payload in records:
            index.append((stamp, metadata, spool.tell(), len(payload)))
            spool.write(payload)
        for stamp, metadata, offset, size in sorted(index, key=lambda entry: entry[0]):
            spool.seek(offset)
            yield stamp, metadata, spool.read(size)


def tango_image_records(bag, image_topic):
    for _, wrapped, _ in bag.read_messages(topics=[image_topic]):
        image = wrapped.image
        header = image.header if image.header.stamp.to_nsec() else wrapped.metadata.header
        stamp = header.stamp.to_nsec()
        if stamp <= 0:
            raise ValueError("Missing camera acquisition timestamp")
        if image.encoding.lower() not in ("mono8", "8uc1"):
            raise ValueError("Unsupported camera encoding: {}".format(image.encoding))
        if (not image.width or not image.height or image.step < image.width
                or len(image.data) != image.height * image.step):
            raise ValueError("Invalid frame dimensions or stride at {}".format(stamp))
        yield stamp, (header, image.width, image.height, image.step), bytes(image.data)


def compressed_tango_images(records, output_topic, frame_id=None):
    for stamp, metadata, payload in ordered_image_payloads(records):
        header, width, height, step = metadata
        rows = np.frombuffer(payload, dtype=np.uint8).reshape(height, step)
        ok, png = cv2.imencode(".png", rows[:, :width])
        if not ok:
            raise ValueError("PNG encoding failed at {}".format(stamp))
        message = CompressedImage()
        message.header = header
        if frame_id is not None:
            message.header.frame_id = frame_id
        message.format = "mono8; png compressed"
        message.data = png.tobytes()
        yield stamp, output_topic, message


def convert(args):
    if os.path.exists(args.output):
        raise ValueError("Output already exists: {}".format(args.output))
    with rosbag.Bag(args.input, "r") as source:
        sensor_topic = find_topic(source, args.sensor_topic, "tango_msgs/TangoSensorEvent")
        image_topic = find_topic(source, args.camera_topic, "tango_msgs/TangoImage")
        accel, gyro = read_imu(source, sensor_topic, args)
        fd, temporary = tempfile.mkstemp(prefix=".tango-bag-", dir=os.path.dirname(
            os.path.abspath(args.output)))
        os.close(fd)
        try:
            counts = {args.imu_topic: 0, args.image_topic: 0}
            with rosbag.Bag(temporary, "w") as output:
                imu = imu_messages(accel, gyro, args)
                images = compressed_tango_images(
                    tango_image_records(source, image_topic), args.image_topic)
                for stamp, topic, message in merge(imu, images):
                    output.write(topic, message, ros_time(stamp))
                    counts[topic] += 1
            if not all(counts.values()):
                raise ValueError("Conversion did not produce both IMU and camera messages")
            os.link(temporary, args.output)
        finally:
            os.unlink(temporary)
    print("{}: {} IMU messages, {} PNG images. Skipped {} gyro samples without usable accelerometer coverage.".format(
        args.output, counts[args.imu_topic], counts[args.image_topic],
        len(gyro) - counts[args.imu_topic]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="input Tango ROS 1 bag")
    parser.add_argument("output", help="new ROS 1 bag to create")
    parser.add_argument("--sensor-topic", default="sensor/data")
    parser.add_argument("--camera-topic", default="feature_tracking_primary/data")
    parser.add_argument("--imu-topic", default="/imu")
    parser.add_argument("--image-topic", default="/cam0/image_raw/compressed")
    parser.add_argument("--imu-frame", default="imu")
    parser.add_argument("--accel-id", type=int, help="accelerometer sensor ID")
    parser.add_argument("--gyro-id", type=int, help="gyroscope sensor ID")
    parser.add_argument("--max-accel-gap-ms", type=float, default=50.0,
                        help="largest accelerometer interval to interpolate across (default: 50)")
    args = parser.parse_args()
    if args.imu_topic == args.image_topic:
        parser.error("use different IMU and image output topics")
    if not np.isfinite(args.max_accel_gap_ms) or args.max_accel_gap_ms <= 0:
        parser.error("--max-accel-gap-ms must be a finite positive number")
    try:
        convert(args)
    except (ValueError, IOError, OSError, rosbag.ROSBagException) as error:
        parser.exit(1, "{}: {}\n".format(parser.prog, error))


if __name__ == "__main__":
    main()
