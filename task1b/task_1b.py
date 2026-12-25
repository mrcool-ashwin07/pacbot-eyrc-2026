"""
# Team ID:          6709
# Author Name:      Ashwin Govindaraj
# Theme:            PacBot
# Filename:         task_1b.py
# Description:      Bulletproof Gyro + PID Maze Solver
"""

import json
import time
import paho.mqtt.client as mqtt

# ============================================================
# CONFIGURATION
# ============================================================
MQTT_HOST = "localhost"
MQTT_PORT = 1883
TOPIC_SENSORS = "pacbot/sensors"
TOPIC_WHEEL_VEL = "pacbot/wheel_vel"

# Speed tuned for 0 collisions
FORWARD_SPEED = 2.8
TURN_SPEED = 1.5

# Distances
FRONT_TURN_DISTANCE = 0.115   
SIDE_OPEN_DISTANCE = 0.250    
TARGET_WALL_DIST = 0.105      

# Aggressive PID to force the bot into the center instantly
CENTER_KP = 2.50
CENTER_KD = 0.15
MAX_CENTER_CORRECTION = 1.50

TARGET_YAW = 1.48 # ~85 degrees. Momentum carries it to 90.

LOOP_DELAY = 0.005

# States
STATE_SPAWN = "SPAWN"
STATE_FORWARD = "FORWARD"
STATE_PRE_TURN = "PRE_TURN"
STATE_TURNING = "TURNING"
STATE_COMMIT = "COMMIT"

# Globals
state = STATE_SPAWN
latest_sensor = None
turn_direction = 0
yaw_accumulated = 0.0

# Timers
spawn_start = time.monotonic()
turn_start_time = 0.0
stop_start = 0.0
commit_start = 0.0
previous_center_error = 0.0

# ============================================================
# MQTT & MOVEMENT HELPERS
# ============================================================
def create_client():
    try:
        return mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    except AttributeError:
        return mqtt.Client()

def set_wheels(client, left, right):
    client.publish(TOPIC_WHEEL_VEL, json.dumps({
        "left": float(left),
        "right": float(right)
    }))

def stop_robot(client):
    set_wheels(client, 0.0, 0.0)

def on_sensor_message(client, userdata, msg):
    global latest_sensor
    try:
        latest_sensor = json.loads(msg.payload.decode())
    except Exception:
        pass

def get_sl(data): return 2.0 if data["sl"] < 0 else float(data["sl"])
def get_sr(data): return 2.0 if data["sr"] < 0 else float(data["sr"])
def get_fl(data): return 2.0 if data["fl"] < 0 else float(data["fl"])
def get_fr(data): return 2.0 if data["fr"] < 0 else float(data["fr"])
def get_gyro_z(data): return float(data["gyro"][2])

# ============================================================
# DYNAMIC CENTERING LOGIC
# ============================================================
def drive_centered(client, data):
    global previous_center_error
    left = get_fl(data)
    right = get_fr(data)

    error = 0.0

    if left < SIDE_OPEN_DISTANCE and right < SIDE_OPEN_DISTANCE:
        error = left - right
    elif left < SIDE_OPEN_DISTANCE:
        error = (left - TARGET_WALL_DIST) * 2.0
    elif right < SIDE_OPEN_DISTANCE:
        error = (TARGET_WALL_DIST - right) * 2.0
    else:
        error = 0.0

    derivative = error - previous_center_error
    previous_center_error = error

    correction = (CENTER_KP * error) + (CENTER_KD * derivative)
    correction = max(-MAX_CENTER_CORRECTION, min(MAX_CENTER_CORRECTION, correction))

    set_wheels(client, FORWARD_SPEED - correction, FORWARD_SPEED + correction)

# ============================================================
# MAIN CONTROL LOOP
# ============================================================
def control_loop(client):
    global state, previous_center_error, yaw_accumulated
    global turn_direction, turn_start_time, stop_start, commit_start, spawn_start

    while True:
        if latest_sensor is None:
            time.sleep(LOOP_DELAY)
            continue
            
        data = latest_sensor.copy()
        
        front = min(get_sl(data), get_sr(data))
        fl = get_fl(data)
        fr = get_fr(data)
        gyro_z = get_gyro_z(data)
        dt = float(data.get("dt", 0.002))

        # ----------------------------------------------------
        # STATE: SPAWN
        # ----------------------------------------------------
        if state == STATE_SPAWN:
            drive_centered(client, data)
            if time.monotonic() - spawn_start > 1.0:
                state = STATE_FORWARD
            time.sleep(LOOP_DELAY)
            continue

        # ----------------------------------------------------
        # STATE: FORWARD
        # ----------------------------------------------------
        if state == STATE_FORWARD:
            if front <= FRONT_TURN_DISTANCE:
                stop_robot(client)
                stop_start = time.monotonic()
                state = STATE_PRE_TURN
            else:
                drive_centered(client, data)
                
            time.sleep(LOOP_DELAY)
            continue

        # ----------------------------------------------------
        # STATE: PRE_TURN
        # ----------------------------------------------------
        if state == STATE_PRE_TURN:
            if time.monotonic() - stop_start > 0.15:
                if fl > fr:
                    turn_direction = -1  # Turn Left
                else:
                    turn_direction = 1   # Turn Right
                    
                yaw_accumulated = 0.0
                turn_start_time = time.monotonic()
                state = STATE_TURNING
            continue

        # ----------------------------------------------------
        # STATE: TURNING
        # ----------------------------------------------------
        if state == STATE_TURNING:
            yaw_accumulated += abs(gyro_z * dt)
            
            # Snap out of the turn purely based on Gyro or Timeout
            if yaw_accumulated >= TARGET_YAW or time.monotonic() - turn_start_time > 1.5:
                stop_robot(client)
                stop_start = time.monotonic()
                state = STATE_COMMIT
            else:
                if turn_direction == 1:
                    set_wheels(client, TURN_SPEED, -TURN_SPEED)
                else:
                    set_wheels(client, -TURN_SPEED, TURN_SPEED)
                
            time.sleep(LOOP_DELAY)
            continue

        # ----------------------------------------------------
        # STATE: COMMIT (The Fix)
        # ----------------------------------------------------
        if state == STATE_COMMIT:
            # Let momentum die for 150ms
            if time.monotonic() - stop_start < 0.15:
                stop_robot(client)
            else:
                # Instantly apply the aggressive PID to fix any angle error while moving forward
                drive_centered(client, data)
                
                # Push forward for 0.4 seconds to clear the intersection completely
                if time.monotonic() - stop_start > 0.55:
                    previous_center_error = 0.0
                    state = STATE_FORWARD
            
            time.sleep(LOOP_DELAY)

# ============================================================
# ENTRY POINT
# ============================================================
def main():
    client = create_client()
    client.on_message = on_sensor_message
    client.connect(MQTT_HOST, MQTT_PORT)
    client.subscribe(TOPIC_SENSORS)
    client.loop_start()

    try:
        global spawn_start
        spawn_start = time.monotonic()
        control_loop(client)
    except KeyboardInterrupt:
        pass
    finally:
        stop_robot(client)
        client.loop_stop()
        client.disconnect()

if __name__ == "__main__":
    main()
