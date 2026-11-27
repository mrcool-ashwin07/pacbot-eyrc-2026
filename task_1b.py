#!/usr/bin/env python3
"""
e-Yantra Robotics Competition (eYRC 2026-27)
Theme: PacBot (Team #6709)
File: task_1b.py
Description: Continuous 3D wall-following and corridor-centering controller over
             MQTT (pacbot/sensors -> pacbot/wheel_vel) using Time-of-Flight (ToF)
             distance sensors and Z-axis gyroscope heading stabilization.
"""

import json
import math
import paho.mqtt.client as mqtt

MQTT_HOST = "localhost"
MQTT_PORT = 1883

TOPIC_SENSORS = "pacbot/sensors"
TOPIC_WHEEL_VEL = "pacbot/wheel_vel"

WHEEL_LIMIT = 30.0
NO_HIT = 2.0
SIDE_WALL_THRESHOLD = 0.150

KP_LAT = 4.3
KD_LAT = 0.095
KP_YAW = 7.8
KD_YAW = 0.60


def clamp(val, low, high):
    return max(low, min(high, val))


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def mix_wheels(forward, turn):
    left = forward - turn
    right = forward + turn
    peak = max(abs(left), abs(right))
    if peak > WHEEL_LIMIT:
        scale = WHEEL_LIMIT / peak
        left *= scale
        right *= scale
    return float(left), float(right)


class Task1BController:
    def __init__(self):
        self.yaw = 0.0
        self.target_yaw = 0.0
        self.prev_lat_err = 0.0
        self.filtered_lat_rate = 0.0
        self.target_side_dist = 0.100
        self.calibrated = False

    def compute_velocities(self, sensors):
        dt = float(sensors.get("dt", 0.01))
        fl = float(sensors.get("fl", NO_HIT))
        fr = float(sensors.get("fr", NO_HIT))
        sl = float(sensors.get("sl", NO_HIT))
        sr = float(sensors.get("sr", NO_HIT))
        gyro = sensors.get("gyro", [0.0, 0.0, 0.0])
        yaw_rate = float(gyro[2]) if len(gyro) > 2 else 0.0

        fl = NO_HIT if fl <= 0.0 else fl
        fr = NO_HIT if fr <= 0.0 else fr
        sl = NO_HIT if sl <= 0.0 else sl
        sr = NO_HIT if sr <= 0.0 else sr

        if dt > 0.0:
            self.yaw = wrap_angle(self.yaw + yaw_rate * dt)

        if not self.calibrated and 0.025 < fl < 0.14 and 0.025 < fr < 0.14:
            self.target_side_dist = clamp(0.5 * (fl + fr), 0.065, 0.115)
            self.calibrated = True

        near_seam_or_doorway = (
            abs(fl - fr) > 0.085
            or (fl > SIDE_WALL_THRESHOLD and fr < SIDE_WALL_THRESHOLD)
            or (fr > SIDE_WALL_THRESHOLD and fl < SIDE_WALL_THRESHOLD)
        )

        if near_seam_or_doorway or dt <= 0.0:
            lat_err = 0.0
            self.filtered_lat_rate *= 0.85
        else:
            if fl < SIDE_WALL_THRESHOLD and fr < SIDE_WALL_THRESHOLD:
                lat_err = fl - fr
            elif fl < SIDE_WALL_THRESHOLD:
                lat_err = 1.8 * (fl - self.target_side_dist)
            elif fr < SIDE_WALL_THRESHOLD:
                lat_err = 1.8 * (self.target_side_dist - fr)
            else:
                lat_err = 0.0

            raw_rate = (lat_err - self.prev_lat_err) / dt
            alpha = clamp(dt / (0.08 + dt), 0.0, 1.0)
            self.filtered_lat_rate += alpha * (raw_rate - self.filtered_lat_rate)

        self.prev_lat_err = lat_err

        front_dist = min(sl, sr)
        if front_dist < 0.11:
            self.target_yaw = wrap_angle(self.target_yaw + (math.pi / 2.0))
            forward_cmd = 8.0
        elif front_dist < 0.18:
            forward_cmd = 14.0
        else:
            forward_cmd = 22.0

        yaw_err = wrap_angle(self.target_yaw - self.yaw)
        lat_corr = clamp(
            KP_LAT * lat_err + KD_LAT * self.filtered_lat_rate, -0.22, 0.22
        )
        turn_cmd = clamp(
            KP_YAW * wrap_angle(yaw_err + lat_corr) - KD_YAW * yaw_rate, -4.2, 4.2
        )

        return mix_wheels(forward_cmd, turn_cmd)


def main():
    controller = Task1BController()
    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    except AttributeError:
        client = mqtt.Client()

    def on_connect(cli, userdata, flags, rc, properties=None):
        cli.subscribe(TOPIC_SENSORS)

    def on_message(cli, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode())
            left, right = controller.compute_velocities(payload)
            cli.publish(TOPIC_WHEEL_VEL, json.dumps({"left": left, "right": right}))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            print(f"Sensor payload error: {exc}", flush=True)

    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(MQTT_HOST, MQTT_PORT, keepalive=30)

    try:
        sock = client.socket()
        if sock is not None:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except Exception:
        pass

    try:
        client.loop_forever()
    except KeyboardInterrupt:
        client.publish(TOPIC_WHEEL_VEL, json.dumps({"left": 0.0, "right": 0.0}))
        client.disconnect()


if __name__ == "__main__":
    main()
