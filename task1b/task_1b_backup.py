"""
# Team ID:          6709
# Author Name:      Ashwin Govindaraj,Pooja N Prashob,Saranga Prajin,Dharaneesh K C
# Theme:            PacBot
# Filename:         task_1b.py
# Description:      High-Speed Discrete Stop-and-Pivot with Dynamic Centering
"""

import json
import math
import time
from collections import deque

import paho.mqtt.client as mqtt


# ============================================================
# MQTT CONFIGURATION
# ============================================================

MQTT_HOST = "localhost"
MQTT_PORT = 1883

TOPIC_SENSORS = "pacbot/sensors"
TOPIC_WHEEL_VEL = "pacbot/wheel_vel"


# ============================================================
# FORWARD MOTION
# ============================================================

FORWARD_SPEED = 3.2


# ============================================================
# SENSOR CONFIGURATION
# ============================================================
#
# IMPORTANT SENSOR MAPPING
#
# FL = left-side sensor
# FR = right-side sensor
#
# SL = front-left sensor
# SR = front-right sensor
#
# This mapping is based on the simulator behavior established
# during testing.
# ============================================================


# ============================================================
# FRONT WALL DETECTION
# ============================================================

FRONT_CONFIRM_DISTANCE = 0.13

FRONT_EMERGENCY = 0.055

FRONT_CONFIRM_COUNT = 5


# ============================================================
# SIDE SENSOR CONFIGURATION
# ============================================================

SIDE_OPEN_DISTANCE = 0.30

SIDE_WALL_DISTANCE = 0.22

SIDE_FILTER_SIZE = 9


# ============================================================
# DYNAMIC CENTERING
# ============================================================

# Robot is considered centered when the normalized difference
# between FL and FR is below this value.

CENTER_DEADBAND = 0.025

# Smaller error region.
CENTER_SLOW_ERROR = 0.10

# Medium error region.
CENTER_MEDIUM_ERROR = 0.20

# Speed used while actively centering after a turn.
CENTER_SPEED = 1.25

# Maximum steering correction during normal motion.
CENTER_MAX_CORRECTION = 0.70

# Number of stable centered readings.
CENTER_STABLE_COUNT = 6


# ============================================================
# CENTER ERROR FILTER
# ============================================================

CENTER_ERROR_FILTER_SIZE = 5

center_error_history = deque(
    maxlen=CENTER_ERROR_FILTER_SIZE
)


# ============================================================
# DYNAMIC CORRIDOR INFORMATION
# ============================================================

corridor_width = None

corridor_half_width = None


# ============================================================
# TURN CONFIGURATION
# ============================================================

# This is NOT the desired exact turning angle.
#
# It is only a minimum safety window before accepting
# sensor-based alignment.

MIN_TURN_ANGLE = math.radians(72.0)

# Absolute safety limit.
MAX_TURN_ANGLE = math.radians(102.0)


# ============================================================
# NEW CORRIDOR DETECTION
# ============================================================

TURN_FORWARD_CLEARANCE = 0.20

TURN_ALIGNMENT_ERROR = 0.075

TURN_ALIGN_COUNT_REQUIRED = 6


# ============================================================
# TURN SPEED
# ============================================================

TURN_SPEED = 1.75

TURN_FINAL_SPEED = 0.50

TURN_SLOW_ZONE = math.radians(68.0)

TURN_TIMEOUT = 2.8


# ============================================================
# POST-TURN ALIGNMENT
# ============================================================

ALIGN_FRONT_CLEARANCE = 0.20

ALIGN_HEADING_ERROR = 0.035

ALIGN_SPEED = 0.32

ALIGN_TIMEOUT = 1.2


# ============================================================
# POST-TURN CENTERING
# ============================================================

POST_CENTER_STABLE_COUNT = 6

POST_CENTER_TIMEOUT = 2.0

POST_CENTER_SPEED = 1.25

POST_CENTER_MAX_CORRECTION = 0.70


# ============================================================
# LOOP
# ============================================================

LOOP_DELAY = 0.005


# ============================================================
# STATES
# ============================================================

STATE_FORWARD = 0
STATE_FRONT_STOPPED = 1
STATE_TURNING = 2
STATE_ALIGNING = 3
STATE_CENTERING = 4

state = STATE_FORWARD


# ============================================================
# SENSOR DATA
# ============================================================

latest_sensor = None


# ============================================================
# FRONT CONFIRMATION
# ============================================================

front_blocked_count = 0


# ============================================================
# TURN VARIABLES
# ============================================================

turn_direction = 0

turn_angle = 0.0

turn_start_time = 0.0

turn_align_count = 0


# ============================================================
# ALIGNMENT VARIABLES
# ============================================================

align_start_time = 0.0


# ============================================================
# CENTERING VARIABLES
# ============================================================

center_stable_count = 0

post_center_start_time = 0.0

previous_center_error = 0.0


# ============================================================
# SIDE FILTERS
# ============================================================

left_history = deque(
    maxlen=SIDE_FILTER_SIZE
)

right_history = deque(
    maxlen=SIDE_FILTER_SIZE
)


# ============================================================
# CREATE MQTT CLIENT
# ============================================================

def create_client():

    try:

        return mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2
        )

    except AttributeError:

        return mqtt.Client()


# ============================================================
# SEND WHEEL COMMAND
# ============================================================

def set_wheels(client, left, right):

    client.publish(
        TOPIC_WHEEL_VEL,
        json.dumps(
            {
                "left": float(left),
                "right": float(right),
            }
        ),
    )


# ============================================================
# STOP ROBOT
# ============================================================

def stop_robot(client):

    set_wheels(
        client,
        0.0,
        0.0,
    )


# ============================================================
# SENSOR CALLBACK
# ============================================================

def on_sensor_message(client, userdata, msg):

    global latest_sensor

    try:

        latest_sensor = json.loads(
            msg.payload.decode()
        )

    except Exception:

        pass


# ============================================================
# SENSOR GETTERS
# ============================================================

def get_fl():

    if latest_sensor is None:

        return None

    return float(
        latest_sensor["fl"]
    )


def get_fr():

    if latest_sensor is None:

        return None

    return float(
        latest_sensor["fr"]
    )


def get_sl():

    if latest_sensor is None:

        return None

    return float(
        latest_sensor["sl"]
    )


def get_sr():

    if latest_sensor is None:

        return None

    return float(
        latest_sensor["sr"]
    )


def get_yaw_rate():

    if latest_sensor is None:

        return 0.0

    return float(
        latest_sensor["gyro"][2]
    )


def get_dt():

    if latest_sensor is None:

        return LOOP_DELAY

    dt = float(
        latest_sensor.get(
            "dt",
            LOOP_DELAY,
        )
    )

    if dt <= 0.0:

        return LOOP_DELAY

    return min(
        dt,
        0.02,
    )


# ============================================================
# MEDIAN
# ============================================================

def median_value(values):

    if not values:

        return None

    data = sorted(values)

    n = len(data)

    if n % 2 == 1:

        return data[n // 2]

    return (
        data[n // 2 - 1]
        +
        data[n // 2]
    ) / 2.0


# ============================================================
# UPDATE SIDE FILTER
# ============================================================

def update_side_filter():

    fl = get_fl()

    fr = get_fr()

    if fl is not None:

        left_history.append(fl)

    if fr is not None:

        right_history.append(fr)


# ============================================================
# FILTERED LEFT
# ============================================================

def filtered_left():

    return median_value(
        list(left_history)
    )


# ============================================================
# FILTERED RIGHT
# ============================================================

def filtered_right():

    return median_value(
        list(right_history)
    )


# ============================================================
# RESET SIDE FILTERS
# ============================================================

def reset_side_filters():

    left_history.clear()

    right_history.clear()

    center_error_history.clear()

    fl = get_fl()

    fr = get_fr()

    if fl is not None:

        left_history.append(fl)

    if fr is not None:

        right_history.append(fr)


# ============================================================
# FRESH SIDE SENSOR READINGS
# ============================================================

def refresh_side_sensors():

    left_history.clear()

    right_history.clear()

    center_error_history.clear()

    start = time.monotonic()

    while (
        time.monotonic()
        -
        start
        <
        0.10
    ):

        update_side_filter()

        time.sleep(0.006)


# ============================================================
# FRONT WALL DETECTION
# ============================================================

def both_front_sensors_close():

    sl = get_sl()

    sr = get_sr()

    if sl is None or sr is None:

        return False

    return (
        sl <= FRONT_CONFIRM_DISTANCE
        and
        sr <= FRONT_CONFIRM_DISTANCE
    )


# ============================================================
# EMERGENCY FRONT
# ============================================================

def emergency_front():

    sl = get_sl()

    sr = get_sr()

    if sl is None or sr is None:

        return False

    return (
        sl <= FRONT_EMERGENCY
        or
        sr <= FRONT_EMERGENCY
    )


# ============================================================
# CHECK TWO SIDE WALLS
# ============================================================

def corridor_has_two_walls():

    left = filtered_left()

    right = filtered_right()

    if left is None or right is None:

        return False

    return (
        left < SIDE_OPEN_DISTANCE
        and
        right < SIDE_OPEN_DISTANCE
    )


# ============================================================
# ESTIMATE CURRENT CORRIDOR
# ============================================================

def estimate_corridor_center():

    global corridor_width
    global corridor_half_width

    left = filtered_left()

    right = filtered_right()

    if left is None or right is None:

        return False

    if (
        left >= SIDE_OPEN_DISTANCE
        or
        right >= SIDE_OPEN_DISTANCE
    ):

        return False

    # Actual corridor width around robot.
    corridor_width = (
        left + right
    )

    # Actual geometric midpoint.
    corridor_half_width = (
        corridor_width / 2.0
    )

    return True


# ============================================================
# CALCULATE DYNAMIC CENTER ERROR
# ============================================================

def calculate_center_error():

    left = filtered_left()

    right = filtered_right()

    if left is None or right is None:

        return None

    if (
        left >= SIDE_OPEN_DISTANCE
        or
        right >= SIDE_OPEN_DISTANCE
    ):

        return None

    width = (
        left + right
    )

    if width <= 0.05:

        return None

    # --------------------------------------------------------
    # This is the important calculation.
    #
    # left == right
    #       -> centered
    #
    # left > right
    #       -> closer to right wall
    #       -> steer left
    #
    # right > left
    #       -> closer to left wall
    #       -> steer right
    # --------------------------------------------------------

    error = (
        left - right
    ) / width

    return error


# ============================================================
# DYNAMIC CORRIDOR CENTERING WHILE MOVING
# ============================================================

def center_in_corridor(client):

    global previous_center_error
    global center_stable_count

    update_side_filter()

    left = filtered_left()

    right = filtered_right()

    # ========================================================
    # NO RELIABLE SIDE DATA
    # ========================================================

    if left is None or right is None:

        center_stable_count = 0

        set_wheels(
            client,
            FORWARD_SPEED,
            FORWARD_SPEED,
        )

        return False

    # ========================================================
    # BOTH SIDE WALLS
    # ========================================================

    if (
        left < SIDE_OPEN_DISTANCE
        and
        right < SIDE_OPEN_DISTANCE
    ):

        # Recalculate corridor geometry.
        estimate_corridor_center()

        error = calculate_center_error()

        if error is None:

            center_stable_count = 0

            set_wheels(
                client,
                FORWARD_SPEED,
                FORWARD_SPEED,
            )

            return False

        # ----------------------------------------------------
        # Error filtering.
        # ----------------------------------------------------

        center_error_history.append(
            error
        )

        filtered_error = median_value(
            list(center_error_history)
        )

        if filtered_error is None:

            filtered_error = error

        # ----------------------------------------------------
        # Rate of change.
        # ----------------------------------------------------

        error_change = (
            filtered_error
            -
            previous_center_error
        )

        previous_center_error = (
            filtered_error
        )

        # ====================================================
        # CENTERED
        # ====================================================

        if abs(filtered_error) <= CENTER_DEADBAND:

            center_stable_count += 1

            # Once stable, use normal speed.
            if (
                center_stable_count
                >=
                CENTER_STABLE_COUNT
            ):

                set_wheels(
                    client,
                    FORWARD_SPEED,
                    FORWARD_SPEED,
                )

                return True

            set_wheels(
                client,
                FORWARD_SPEED,
                FORWARD_SPEED,
            )

            return False

        # Not centered.
        center_stable_count = 0

        # ====================================================
        # ADAPTIVE CORRECTION
        # ====================================================

        magnitude = abs(
            filtered_error
        )

        if magnitude < CENTER_SLOW_ERROR:

            gain = 2.0

        elif magnitude < CENTER_MEDIUM_ERROR:

            gain = 3.5

        else:

            gain = 5.0

        correction = (
            magnitude
            *
            gain
            *
            CENTER_SPEED
        )

        # Damping.
        correction += (
            abs(error_change)
            *
            0.20
        )

        correction = max(
            0.10,
            correction,
        )

        correction = min(
            CENTER_MAX_CORRECTION,
            correction,
        )

        # ====================================================
        # TOO CLOSE TO RIGHT WALL
        # ====================================================

        if filtered_error > 0:

            left_speed = (
                CENTER_SPEED
                -
                correction
            )

            right_speed = (
                CENTER_SPEED
                +
                correction
            )

        # ====================================================
        # TOO CLOSE TO LEFT WALL
        # ====================================================

        else:

            left_speed = (
                CENTER_SPEED
                +
                correction
            )

            right_speed = (
                CENTER_SPEED
                -
                correction
            )

        # Keep both wheels moving forward.
        left_speed = max(
            0.30,
            left_speed,
        )

        right_speed = max(
            0.30,
            right_speed,
        )

        set_wheels(
            client,
            left_speed,
            right_speed,
        )

        return False

    # ========================================================
    # ONE OR BOTH SIDES OPEN
    # ========================================================

    center_stable_count = 0

    center_error_history.clear()

    previous_center_error = 0.0

    # There is no reliable midpoint here.
    # Do not aggressively steer toward an opening.
    set_wheels(
        client,
        FORWARD_SPEED,
        FORWARD_SPEED,
    )

    return False


# ============================================================
# CHOOSE TURN DIRECTION
# ============================================================

def choose_turn():

    refresh_side_sensors()

    left = filtered_left()

    right = filtered_right()

    if left is None or right is None:

        return 1

    # --------------------------------------------------------
    # LEFT OPEN
    # --------------------------------------------------------

    if (
        left > SIDE_OPEN_DISTANCE
        and
        right <= SIDE_WALL_DISTANCE
    ):

        return 1

    # --------------------------------------------------------
    # RIGHT OPEN
    # --------------------------------------------------------

    if (
        right > SIDE_OPEN_DISTANCE
        and
        left <= SIDE_WALL_DISTANCE
    ):

        return -1

    # --------------------------------------------------------
    # BOTH OPEN
    # --------------------------------------------------------

    if (
        left > SIDE_OPEN_DISTANCE
        and
        right > SIDE_OPEN_DISTANCE
    ):

        if left >= right:

            return 1

        return -1

    # --------------------------------------------------------
    # AMBIGUOUS
    # --------------------------------------------------------

    if left >= right:

        return 1

    return -1


# ============================================================
# START TURN
# ============================================================

def start_turn(
    direction,
    client,
):

    global state

    global turn_direction
    global turn_angle
    global turn_start_time
    global turn_align_count

    stop_robot(client)

    time.sleep(0.10)

    turn_direction = direction

    turn_angle = 0.0

    turn_start_time = (
        time.monotonic()
    )

    turn_align_count = 0

    state = STATE_TURNING


# ============================================================
# CHECK NEW CORRIDOR
# ============================================================

def new_corridor_aligned():

    sl = get_sl()

    sr = get_sr()

    if sl is None or sr is None:

        return False

    # Both front sensors need useful forward clearance.
    if (
        sl < TURN_FORWARD_CLEARANCE
        or
        sr < TURN_FORWARD_CLEARANCE
    ):

        return False

    # New corridor should appear approximately balanced.
    if (
        abs(sl - sr)
        >
        TURN_ALIGNMENT_ERROR
    ):

        return False

    return True


# ============================================================
# ENTER ALIGNMENT STATE
# ============================================================

def enter_alignment_state(client):

    global state
    global align_start_time

    stop_robot(client)

    time.sleep(0.10)

    reset_side_filters()

    align_start_time = (
        time.monotonic()
    )

    state = STATE_ALIGNING


# ============================================================
# EXECUTE TURN
# ============================================================

def execute_turn(client):

    global turn_angle
    global turn_align_count

    yaw_rate = get_yaw_rate()

    dt = get_dt()

    turn_angle += (
        abs(yaw_rate)
        *
        dt
    )

    elapsed = (
        time.monotonic()
        -
        turn_start_time
    )

    # ========================================================
    # SENSOR-BASED TURN COMPLETION
    # ========================================================

    if (
        turn_angle
        >=
        MIN_TURN_ANGLE
    ):

        if new_corridor_aligned():

            turn_align_count += 1

        else:

            turn_align_count = 0

        if (
            turn_align_count
            >=
            TURN_ALIGN_COUNT_REQUIRED
        ):

            enter_alignment_state(
                client
            )

            return

    # ========================================================
    # MAXIMUM ANGLE SAFETY
    # ========================================================

    if (
        turn_angle
        >=
        MAX_TURN_ANGLE
    ):

        enter_alignment_state(
            client
        )

        return

    # ========================================================
    # TIMEOUT SAFETY
    # ========================================================

    if elapsed >= TURN_TIMEOUT:

        enter_alignment_state(
            client
        )

        return

    # ========================================================
    # TURN SPEED
    # ========================================================

    if (
        turn_angle
        <
        TURN_SLOW_ZONE
    ):

        speed = TURN_SPEED

    else:

        remaining = (
            MAX_TURN_ANGLE
            -
            turn_angle
        )

        ratio = max(
            0.0,
            min(
                1.0,
                remaining
                /
                math.radians(34.0),
            ),
        )

        speed = (
            TURN_FINAL_SPEED
            +
            (
                TURN_SPEED
                -
                TURN_FINAL_SPEED
            )
            *
            ratio
        )

    # ========================================================
    # IN-PLACE TURN
    # ========================================================

    if turn_direction == 1:

        # LEFT TURN
        set_wheels(
            client,
            -speed,
            speed,
        )

    else:

        # RIGHT TURN
        set_wheels(
            client,
            speed,
            -speed,
        )


# ============================================================
# ALIGN ROBOT WITH NEW CORRIDOR
# ============================================================

def align_to_new_corridor(client):

    global state
    global center_stable_count
    global previous_center_error

    sl = get_sl()

    sr = get_sr()

    if sl is None or sr is None:

        stop_robot(client)

        return

    elapsed = (
        time.monotonic()
        -
        align_start_time
    )

    # ========================================================
    # FRONT CLEARANCE
    # ========================================================

    if (
        sl < ALIGN_FRONT_CLEARANCE
        or
        sr < ALIGN_FRONT_CLEARANCE
    ):

        # Do not move forward.
        stop_robot(client)

        # Continue a tiny rotation in the current direction.
        correction = ALIGN_SPEED

        if turn_direction == 1:

            set_wheels(
                client,
                -correction,
                correction,
            )

        else:

            set_wheels(
                client,
                correction,
                -correction,
            )

        if elapsed >= ALIGN_TIMEOUT:

            stop_robot(client)

            time.sleep(0.08)

            reset_side_filters()

            center_stable_count = 0

            previous_center_error = 0.0

            state = STATE_CENTERING

        return

    # ========================================================
    # FRONT SENSOR BALANCE
    # ========================================================

    heading_error = (
        sl - sr
    )

    # ========================================================
    # ROBOT IS ALIGNED
    # ========================================================

    if (
        abs(heading_error)
        <=
        ALIGN_HEADING_ERROR
    ):

        stop_robot(client)

        time.sleep(0.10)

        # Fresh side readings from the NEW corridor.
        refresh_side_sensors()

        estimate_corridor_center()

        center_error_history.clear()

        center_stable_count = 0

        previous_center_error = 0.0

        state = STATE_CENTERING

        return

    # ========================================================
    # SMALL HEADING CORRECTION
    # ========================================================

    correction = max(
        0.10,
        min(
            ALIGN_SPEED,
            abs(heading_error) * 1.5,
        ),
    )

    # ========================================================
    # CORRECT HEADING
    # ========================================================

    if heading_error > 0:

        # Rotate LEFT.
        set_wheels(
            client,
            -correction,
            correction,
        )

    else:

        # Rotate RIGHT.
        set_wheels(
            client,
            correction,
            -correction,
        )

    # ========================================================
    # ALIGNMENT TIMEOUT
    # ========================================================

    if elapsed >= ALIGN_TIMEOUT:

        stop_robot(client)

        time.sleep(0.08)

        reset_side_filters()

        center_stable_count = 0

        previous_center_error = 0.0

        state = STATE_CENTERING


# ============================================================
# POST-TURN CENTERING
# ============================================================

def center_after_turn(client):

    global state

    global center_stable_count

    global post_center_start_time

    global previous_center_error

    update_side_filter()

    left = filtered_left()

    right = filtered_right()

    if left is None or right is None:

        stop_robot(client)

        return

    # ========================================================
    # TWO WALL CORRIDOR
    # ========================================================

    if (
        left < SIDE_OPEN_DISTANCE
        and
        right < SIDE_OPEN_DISTANCE
    ):

        # Dynamically determine this corridor.
        estimate_corridor_center()

        error = calculate_center_error()

        if error is None:

            stop_robot(client)

            return

        center_error_history.append(
            error
        )

        error = median_value(
            list(center_error_history)
        )

        if error is None:

            error = 0.0

        # ====================================================
        # CENTERED
        # ====================================================

        if abs(error) <= CENTER_DEADBAND:

            center_stable_count += 1

        else:

            center_stable_count = 0

        # ====================================================
        # STABLE CENTER
        # ====================================================

        if (
            center_stable_count
            >=
            POST_CENTER_STABLE_COUNT
        ):

            stop_robot(client)

            time.sleep(0.08)

            reset_side_filters()

            previous_center_error = 0.0

            state = STATE_FORWARD

            return

        # ====================================================
        # ADAPTIVE CENTERING
        # ====================================================

        magnitude = abs(error)

        if magnitude < CENTER_SLOW_ERROR:

            gain = 2.0

        elif magnitude < CENTER_MEDIUM_ERROR:

            gain = 3.5

        else:

            gain = 5.0

        correction = (
            magnitude
            *
            gain
            *
            POST_CENTER_SPEED
        )

        correction = max(
            0.12,
            correction,
        )

        correction = min(
            POST_CENTER_MAX_CORRECTION,
            correction,
        )

        # ====================================================
        # TOO CLOSE TO RIGHT WALL
        # ====================================================

        if error > 0:

            left_speed = (
                POST_CENTER_SPEED
                -
                correction
            )

            right_speed = (
                POST_CENTER_SPEED
                +
                correction
            )

        # ====================================================
        # TOO CLOSE TO LEFT WALL
        # ====================================================

        else:

            left_speed = (
                POST_CENTER_SPEED
                +
                correction
            )

            right_speed = (
                POST_CENTER_SPEED
                -
                correction
            )

        left_speed = max(
            0.25,
            left_speed,
        )

        right_speed = max(
            0.25,
            right_speed,
        )

        set_wheels(
            client,
            left_speed,
            right_speed,
        )

        return

    # ========================================================
    # ONE OR BOTH SIDE WALLS OPEN
    # ========================================================

    elapsed = (
        time.monotonic()
        -
        post_center_start_time
    )

    if elapsed >= POST_CENTER_TIMEOUT:

        stop_robot(client)

        time.sleep(0.08)

        reset_side_filters()

        previous_center_error = 0.0

        state = STATE_FORWARD

        return

    # --------------------------------------------------------
    # Only left wall.
    # --------------------------------------------------------

    if (
        left < SIDE_OPEN_DISTANCE
        and
        right >= SIDE_OPEN_DISTANCE
    ):

        target = 0.11

        wall_error = (
            left
            -
            target
        )

        correction = max(
            0.08,
            min(
                0.30,
                abs(wall_error) * 1.8,
            ),
        )

        if wall_error > 0:

            # Too far from left wall.
            # Steer LEFT.
            set_wheels(
                client,
                POST_CENTER_SPEED - correction,
                POST_CENTER_SPEED + correction,
            )

        else:

            # Too close to left wall.
            # Steer RIGHT.
            set_wheels(
                client,
                POST_CENTER_SPEED + correction,
                POST_CENTER_SPEED - correction,
            )

        return

    # --------------------------------------------------------
    # Only right wall.
    # --------------------------------------------------------

    if (
        right < SIDE_OPEN_DISTANCE
        and
        left >= SIDE_OPEN_DISTANCE
    ):

        target = 0.11

        wall_error = (
            right
            -
            target
        )

        correction = max(
            0.08,
            min(
                0.30,
                abs(wall_error) * 1.8,
            ),
        )

        if wall_error > 0:

            # Too far from right wall.
            # Steer RIGHT.
            set_wheels(
                client,
                POST_CENTER_SPEED + correction,
                POST_CENTER_SPEED - correction,
            )

        else:

            # Too close to right wall.
            # Steer LEFT.
            set_wheels(
                client,
                POST_CENTER_SPEED - correction,
                POST_CENTER_SPEED + correction,
            )

        return

    # No reliable wall.
    stop_robot(client)


# ============================================================
# MAIN CONTROL LOOP
# ============================================================

def control_loop(client):

    global state

    global front_blocked_count

    while True:

        # ====================================================
        # STATE: FORWARD
        # ====================================================

        if state == STATE_FORWARD:

            # ------------------------------------------------
            # Emergency collision protection.
            # ------------------------------------------------

            if emergency_front():

                stop_robot(client)

                front_blocked_count = (
                    FRONT_CONFIRM_COUNT
                )

                state = STATE_FRONT_STOPPED

                continue

            # ------------------------------------------------
            # Genuine front wall confirmation.
            # ------------------------------------------------

            if both_front_sensors_close():

                front_blocked_count += 1

            else:

                front_blocked_count = 0

                # ------------------------------------------------
                # DYNAMIC CORRIDOR CENTERING
                # ------------------------------------------------

                center_in_corridor(
                    client
                )

            # ------------------------------------------------
            # Wall confirmed.
            # ------------------------------------------------

            if (
                front_blocked_count
                >=
                FRONT_CONFIRM_COUNT
            ):

                stop_robot(client)

                time.sleep(0.10)

                state = STATE_FRONT_STOPPED

                continue

        # ====================================================
        # STATE: FRONT STOPPED
        # ====================================================

        elif state == STATE_FRONT_STOPPED:

            time.sleep(0.04)

            # Fresh front confirmation.
            if not both_front_sensors_close():

                front_blocked_count = 0

                state = STATE_FORWARD

                continue

            # Fresh side readings.
            direction = choose_turn()

            start_turn(
                direction,
                client,
            )

        # ====================================================
        # STATE: TURNING
        # ====================================================

        elif state == STATE_TURNING:

            execute_turn(
                client
            )

        # ====================================================
        # STATE: ALIGNING
        # ====================================================

        elif state == STATE_ALIGNING:

            align_to_new_corridor(
                client
            )

        # ====================================================
        # STATE: CENTERING
        # ====================================================

        elif state == STATE_CENTERING:

            center_after_turn(
                client
            )

        time.sleep(
            LOOP_DELAY
        )


# ============================================================
# MAIN
# ============================================================

def main():

    client = create_client()

    client.on_message = (
        on_sensor_message
    )

    client.connect(
        MQTT_HOST,
        MQTT_PORT,
    )

    client.subscribe(
        TOPIC_SENSORS
    )

    client.loop_start()

    # --------------------------------------------------------
    # Make sure persistent wheel command is zero.
    # --------------------------------------------------------

    stop_robot(client)

    # --------------------------------------------------------
    # Wait for first sensor packet.
    # --------------------------------------------------------

    start_time = time.monotonic()

    while (
        latest_sensor is None
        and
        time.monotonic()
        -
        start_time
        <
        3.0
    ):

        time.sleep(0.01)

    try:

        control_loop(
            client
        )

    except KeyboardInterrupt:

        pass

    finally:

        stop_robot(client)

        time.sleep(0.10)

        client.loop_stop()

        client.disconnect()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
