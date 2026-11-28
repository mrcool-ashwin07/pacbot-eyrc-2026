"""
# ============================================================
# e-Yantra Robotics Competition (eYRC 2026-27)
# Theme:            PacBot (PB)
# Task Name:        Task 2A - Maze Traversal
# Team ID:          6709
# Author Name:      Ashwin Govindaraj
# Team Members:     Ashwin Govindaraj, Saranga Prajin, Dharaneesh K C, Pooja N Prashob
# Filename:         task_2a_boilerplate.py
# Description:      Turn-Penalized State-Space A* Path Planner fused with 
#                   Axle-Centered Point Turns, Active ToF Wall-Corridor Centering PID,
#                   and Forward ToF Cell-Distance Locking.
# ============================================================
"""
import heapq
import json
import math

import paho.mqtt.client as mqtt

# ------------------------------------------------------------------ MQTT
MQTT_HOST = "localhost"
MQTT_PORT = 1883
TOPIC_SENSORS = "pacbot/sensors"      # sim -> us, every physics step
TOPIC_POSES = "pacbot/poses"          # sim -> us, once, retained: robot spawn pose
TOPIC_PELLETS = "pacbot/pellets"      # sim -> us, once, retained: pellet pose
TOPIC_RESULT = "pacbot/result"        # sim -> us, once, when the run ends
TOPIC_WHEEL_VEL = "pacbot/wheel_vel"  # us -> sim

# ------------------------------------------------------------------ maze
N = 15            # cells per side
PITCH = 0.22      # m, cell centre to cell centre
WALL_HALF = 0.005  # m, half the wall thickness
EXIT = (N - 1, N - 1, 3)  # the only opening in the border: -y side of (14, 14)

STEP = ((0, 1), (-1, 0), (0, -1), (1, 0))

LAYOUT = (
    "+---+---+---+---+---+---+---+---+---+---+---+---+---+---+---+",
    "|                           |       |               |       |",
    "+---+---+   +---+   +   +   +   +   +---+   +---+   +---+   +",
    "|           |           |   |   |       |       |           |",
    "+   +   +   +   +---+---+---+   +---+   +   +   +---+---+   +",
    "|   |           |               |   |   |   |   |           |",
    "+   +---+---+---+   +---+   +---+   +   +---+   +   +   +---+",
    "|   |               |               |       |   |           |",
    "+   +   +---+---+---+   +   +---+   +---+   +   +---+   +   +",
    "|   |       |           |       |   |       |       |       |",
    "+   +---+   +   +   +---+---+   +   +   +---+---+   +---+   +",
    "|           |   |       |       |   |       |       |   |   |",
    "+   +   +   +   +---+   +   +---+   +---+   +   +---+   +   +",
    "|   |       |       |   |   |   |       |       |       |   |",
    "+   +   +   +---+---+   +   +   +   +   +   +---+   +   +   +",
    "|   |   |           |       |       |           |   |       |",
    "+   +   +---+---+   +   +---+---+   +---+---+   +   +---+---+",
    "|   |   |           |           |       |       |           |",
    "+   +   +   +---+---+---+---+   +   +   +   +---+---+---+   +",
    "|   |   |               |       |   |   |           |       |",
    "+   +---+---+   +---+   +   +---+   +   +---+   +   +   +---+",
    "|   |       |   |           |           |       |   |   |   |",
    "+   +   +   +   +   +---+   +---+---+   +   +---+   +   +   +",
    "|   |   |           |   |               |   |               |",
    "+   +   +---+---+---+   +---+---+---+   +   +---+   +---+   +",
    "|   |       |                   |       |       |       |   |",
    "+   +   +   +   +   +   +---+   +   +---+---+   +---+   +   +",
    "|   |   |       |   |           |   |       |   |       |   |",
    "+   +   +---+---+   +   +   +   +   +---+   +   +---+---+   +",
    "|               |           |               |               |",
    "+---+---+---+---+---+---+---+---+---+---+---+---+---+---+ E +",
)


def _wall_table():
    """{(row, col, d): True if side d of cell (row, col) is walled}."""
    walls = {}
    for row in range(N):
        for col in range(N):
            r, c = 2 * row + 1, 4 * col
            walls[row, col, 0] = LAYOUT[r][c + 4] == "|"                # +x: right
            walls[row, col, 1] = LAYOUT[r - 1][c + 1:c + 4] == "---"    # +y: above
            walls[row, col, 2] = LAYOUT[r][c] == "|"                    # -x: left
            walls[row, col, 3] = LAYOUT[r + 1][c + 1:c + 4] == "---"    # -y: below
    return walls


WALLS = _wall_table()


def cell_centre(cell):
    """World (x, y) of the centre of cell (row, col)."""
    return cell[1] * PITCH, (N - 1 - cell[0]) * PITCH


def inside(row, col):
    return 0 <= row < N and 0 <= col < N


def neighbours(cell):
    """Open neighbouring cells of `cell`, as (direction, cell) pairs."""
    row, col = cell
    out = []
    for d in range(4):
        n = (row + STEP[d][0], col + STEP[d][1])
        if not WALLS[row, col, d] and inside(*n):
            out.append((d, n))
    return out


# ----------------------------------------------------------------- robot
WHEEL_R = 0.017           # m, wheel radius
TRACK = 0.078             # m, wheel centre to wheel centre
TICKS_PER_REV = 360       # encoder ticks per wheel revolution
M_PER_TICK = 2 * math.pi * WHEEL_R / TICKS_PER_REV
WHEEL_MAX = 30.0          # rad/s, the simulator's clamp
AXLE_BACK = 0.033         # m, the wheel axle is this far behind the chassis centre
NO_HIT = 2.0              # m, what a ToF reads when nothing is within its 2 m range

SENSORS = (
    ("sl", (-0.005, 0.034), 0.0),
    ("sr", (-0.005, -0.034), 0.0),
    ("fl", (0.036, 0.005), math.pi / 2),
    ("fr", (0.036, -0.005), -math.pi / 2),
)


def wrap(a):
    """Fold an angle into (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def wheels(v, omega):
    """(left, right) wheel speeds in rad/s for a forward speed v (m/s) and
    a turn rate omega (rad/s, positive = counter-clockwise / left)."""
    left = (v - omega * TRACK / 2) / WHEEL_R
    right = (v + omega * TRACK / 2) / WHEEL_R
    return clamp(left, -WHEEL_MAX, WHEEL_MAX), clamp(right, -WHEEL_MAX, WHEEL_MAX)


# ============================================================== planning

def _turn_cost(d1, d2):
    diff = abs(d1 - d2) % 4
    if diff == 3:
        diff = 1
    return diff * 0.65


def _astar_state(start_cell, start_dir, goal_cell):
    """Turn-penalized State-Space A* on (row, col, dir)."""
    if start_cell == goal_cell:
        return [start_cell], start_dir

    def h(cell):
        return abs(cell[0] - goal_cell[0]) + abs(cell[1] - goal_cell[1])

    open_heap = [(h(start_cell), 0.0, start_cell, start_dir, [start_cell])]
    best_g = {}

    while open_heap:
        f, g, cell, curr_d, path = heapq.heappop(open_heap)
        if cell == goal_cell:
            return path, curr_d

        state = (cell, curr_d)
        if state in best_g and best_g[state] <= g:
            continue
        best_g[state] = g

        for next_d, nxt in neighbours(cell):
            ng = g + 1.0 + _turn_cost(curr_d, next_d)
            nstate = (nxt, next_d)
            if nstate not in best_g or ng < best_g[nstate]:
                heapq.heappush(open_heap, (ng + h(nxt), ng, nxt, next_d, path + [nxt]))

    return [], start_dir


def plan_route(start, heading, pellet):
    """Plan the route: from `start` facing `heading`, through `pellet`, out
    of the exit."""
    path1, h_mid = _astar_state(start, heading, pellet)
    path2, _ = _astar_state(pellet, h_mid, EXIT[:2])

    if not path1 or not path2:
        return []

    full_path = path1 + path2[1:]

    actions = []
    curr_h = heading
    run_len = 0

    for i in range(len(full_path) - 1):
        r1, c1 = full_path[i]
        r2, c2 = full_path[i + 1]
        dr, dc = r2 - r1, c2 - c1

        step_dir = 0
        for d in range(4):
            if STEP[d] == (dr, dc):
                step_dir = d
                break

        if step_dir == curr_h:
            run_len += 1
        else:
            if run_len > 0:
                actions.append(("run", run_len))
            actions.append(("turn", step_dir))
            curr_h = step_dir
            run_len = 1

    if run_len > 0:
        actions.append(("run", run_len))

    if curr_h != EXIT[2]:
        actions.append(("turn", EXIT[2]))
    actions.append(("run", 1))

    return actions


def _expected_front_tof_when_axle_centered(cell, heading):
    """Expected forward ToF (sl/sr) reading when the WHEEL AXLE is at `cell` centre.
    When the axle is at cell centre, the chassis centre is AXLE_BACK (0.033 m) ahead,
    and sl/sr sit 0.005 m behind the chassis centre (0.028 m ahead of cell centre).
    Wall face is (PITCH/2 - WALL_HALF) = 0.105 m ahead of the wall cell's centre.
    So distance from sl/sr to a wall k cells ahead is: k * PITCH + (0.105 - 0.028) = k * 0.22 + 0.077 m.
    """
    r, c = cell
    k = 0
    while inside(r, c):
        if WALLS.get((r, c, heading), False):
            return k * PITCH + 0.077
        r += STEP[heading][0]
        c += STEP[heading][1]
        k += 1
    return None  # Open out of the exit


# ================================================================ solver

# Tuned Task 1B-style wheel speeds (rad/s) for zero-collision precision
CRUISE_WHEEL_SPEED = 4.6
APPROACH_WHEEL_SPEED = 2.0
TURN_MAX_WHEEL_SPEED = 2.0
TURN_MIN_WHEEL_SPEED = 0.75

SIDE_WALL_THRESHOLD = 0.155   # Side wall in current cell reads ~0.100 m; open side is >= 0.320 m
TARGET_SIDE_DIST = 0.100      # Exact centre distance for fl and fr


class Solver:
    """One sensor frame in, wheel speeds out."""

    def __init__(self):
        self.t = 0.0
        self.spawn = None
        self.pellet = None
        self.actions = None
        self.prev_ticks = None
        self.done = False

        # State tracking
        self.initialized = False
        self.init_axle_done = False
        self.action_idx = 0
        self.curr_cell = (0, 0)
        self.curr_heading = 0
        self.yaw = 0.0
        self.run_dist = 0.0
        self.pause_timer = 0.0
        self.prev_lat_err = 0.0

    def log(self, text):
        print(f"[{self.t:7.2f}s] {text}", flush=True)

    def on_poses(self, msg):
        bot, d = msg.get("bot"), msg.get("dir")
        if isinstance(bot, list) and d is not None and self.actions is None:
            self.spawn = (d, tuple(bot))
            self.curr_cell = tuple(bot)
            self.curr_heading = d
            self.yaw = wrap(d * (math.pi / 2))
            self.log(f"spawn {self.spawn[1]} facing {self.spawn[0]}")

    def on_pellets(self, msg):
        pellet = msg.get("pellet")
        if pellet and self.actions is None:
            self.pellet = tuple(pellet)
            self.log(f"pellet {self.pellet}")

    def _drive_centered_wheels(self, base_wheel_speed, s, dt, turn_rate):
        """Task 1B active side-wall centering fused with gyro heading lock."""
        fl = NO_HIT if s["fl"] <= 0.0 else float(s["fl"])
        fr = NO_HIT if s["fr"] <= 0.0 else float(s["fr"])

        # 1. Measure lateral centering error from left & right walls
        lat_err = 0.0
        if fl < SIDE_WALL_THRESHOLD and fr < SIDE_WALL_THRESHOLD:
            lat_err = fl - fr
        elif fl < SIDE_WALL_THRESHOLD:
            lat_err = 2.0 * (fl - TARGET_SIDE_DIST)
        elif fr < SIDE_WALL_THRESHOLD:
            lat_err = 2.0 * (TARGET_SIDE_DIST - fr)

        d_lat = (lat_err - self.prev_lat_err) / dt
        self.prev_lat_err = lat_err

        # 2. Convert lateral offset into a bounded heading correction (max ~8 degrees)
        #    so the robot smoothly merges onto the centerline without overshooting
        lat_yaw_corr = clamp(2.2 * lat_err + 0.12 * d_lat, -0.14, 0.14)

        target_yaw = wrap(self.curr_heading * (math.pi / 2))
        err_yaw = wrap((target_yaw + lat_yaw_corr) - self.yaw)

        # 3. Differential wheel speed correction (positive = steer left / CCW)
        corr = clamp(4.5 * err_yaw - 0.25 * turn_rate, -1.8, 1.8)
        left_w = clamp(base_wheel_speed - corr, -WHEEL_MAX, WHEEL_MAX)
        right_w = clamp(base_wheel_speed + corr, -WHEEL_MAX, WHEEL_MAX)
        return left_w, right_w

    def step(self, s):
        dt = s["dt"]
        self.t += dt
        ticks = (s["ticks_l"], s["ticks_r"])
        if self.prev_ticks is None:
            self.prev_ticks = ticks

        d_left = (ticks[0] - self.prev_ticks[0]) * M_PER_TICK
        d_right = (ticks[1] - self.prev_ticks[1]) * M_PER_TICK
        self.prev_ticks = ticks
        ds = 0.5 * (d_left + d_right)

        turn_rate = s["gyro"][2]
        self.yaw = wrap(self.yaw + turn_rate * dt)

        if self.done or self.spawn is None or self.pellet is None:
            return 0.0, 0.0

        if self.actions is None:
            self.actions = plan_route(self.spawn[1], self.spawn[0], self.pellet)
            self.log(f"plan: {self.actions}")
            self.pause_timer = 0.15

        sl = NO_HIT if s["sl"] <= 0.0 else float(s["sl"])
        sr = NO_HIT if s["sr"] <= 0.0 else float(s["sr"])
        front = min(sl, sr)
        front_avg = 0.5 * (sl + sr)

        # ------------------------------------------------------------------
        # PAUSE WINDOW: Let chassis momentum settle completely between moves
        # ------------------------------------------------------------------
        if self.pause_timer > 0.0:
            self.pause_timer -= dt
            # While stationary facing a close perpendicular front wall, refine gyro yaw
            if (
                abs(turn_rate) < 0.02
                and sl < 0.14
                and sr < 0.14
                and abs(sl - sr) < 0.015
            ):
                cardinal_yaw = wrap(self.curr_heading * (math.pi / 2))
                # sl > sr means rotated slightly CCW (positive angle relative to wall)
                wall_yaw = wrap(cardinal_yaw + math.atan2(sl - sr, 0.068))
                if abs(wrap(wall_yaw - cardinal_yaw)) < 0.12:
                    self.yaw = wrap(0.8 * self.yaw + 0.2 * wall_yaw)
            return 0.0, 0.0

        # ------------------------------------------------------------------
        # INITIAL AXLE ALIGNMENT:
        # At spawn, the chassis centre is on cell_centre, so the wheel axle
        # is AXLE_BACK (0.033 m) behind cell_centre. Advance 0.033 m first
        # so the wheel axle sits directly on cell_centre(spawn_cell).
        # ------------------------------------------------------------------
        if not self.init_axle_done:
            self.run_dist += ds
            exp_tof = _expected_front_tof_when_axle_centered(self.curr_cell, self.curr_heading)
            tof_done = (
                exp_tof is not None
                and exp_tof < 1.60
                and abs(sl - sr) < 0.03
                and front_avg <= exp_tof + 0.002
            )
            if self.run_dist >= AXLE_BACK or tof_done or front <= 0.077:
                self.init_axle_done = True
                self.run_dist = 0.0
                self.prev_lat_err = 0.0
                # Only pause if the first action is a turn; if it's a run, keep rolling smoothly
                if self.actions and self.actions[0][0] == "turn":
                    self.pause_timer = 0.15
                    return 0.0, 0.0
            else:
                return self._drive_centered_wheels(APPROACH_WHEEL_SPEED, s, dt, turn_rate)

        if self.action_idx >= len(self.actions):
            return 0.0, 0.0

        action, val = self.actions[self.action_idx]

        # ------------------------------------------------------------------
        # ACTION: POINT TURN IN PLACE (Wheel Axle stays on Cell Centre)
        # ------------------------------------------------------------------
        if action == "turn":
            target_yaw = wrap(val * (math.pi / 2))
            err_yaw = wrap(target_yaw - self.yaw)

            if abs(err_yaw) < 0.012:
                self.curr_heading = val
                self.run_dist = 0.0
                self.prev_lat_err = 0.0
                self.action_idx += 1
                self.pause_timer = 0.15
                return 0.0, 0.0

            # Proportional point-turn speed with stiction floor and rate damping
            w_mag = clamp(2.8 * abs(err_yaw) - 0.15 * abs(turn_rate), TURN_MIN_WHEEL_SPEED, TURN_MAX_WHEEL_SPEED)
            if err_yaw > 0.0:
                # Turn Left (CCW): left wheel backward, right wheel forward
                return -w_mag, w_mag
            else:
                # Turn Right (CW): left wheel forward, right wheel backward
                return w_mag, -w_mag

        # ------------------------------------------------------------------
        # ACTION: RUN `val` CELLS STRAIGHT (Cell Centre to Cell Centre)
        # ------------------------------------------------------------------
        elif action == "run":
            self.run_dist += ds

            end_r = self.curr_cell[0] + STEP[self.curr_heading][0] * val
            end_c = self.curr_cell[1] + STEP[self.curr_heading][1] * val
            is_exit_run = not inside(end_r, end_c)

            target_dist = (val + 0.4) * PITCH if is_exit_run else (val * PITCH)
            enc_remaining = target_dist - self.run_dist

            # Expected forward ToF reading when the wheel axle reaches (end_r, end_c) centre
            exp_tof = (
                None
                if is_exit_run
                else _expected_front_tof_when_axle_centered((end_r, end_c), self.curr_heading)
            )

            # Use forward ToF sensors to lock exact stopping distance when wall is within range
            remaining = enc_remaining
            if (
                exp_tof is not None
                and exp_tof < 1.65
                and sl < 1.85
                and sr < 1.85
                and abs(sl - sr) < 0.035
            ):
                tof_remaining = front_avg - exp_tof
                # Sanity-check that the ToF reading matches the expected wall within half a cell
                if abs(tof_remaining - enc_remaining) < 0.09:
                    remaining = tof_remaining

            # Stop condition: reached target cell centre OR front wall safety threshold
            has_front_wall = (
                not is_exit_run
                and inside(end_r, end_c)
                and WALLS.get((end_r, end_c, self.curr_heading), False)
            )
            front_wall_stop = has_front_wall and enc_remaining < 0.10 and front <= 0.078

            if remaining <= 0.002 or front_wall_stop or (not is_exit_run and front <= 0.068):
                self.curr_cell = (end_r, end_c)
                self.run_dist = 0.0
                self.prev_lat_err = 0.0
                self.action_idx += 1
                self.pause_timer = 0.15
                return 0.0, 0.0

            # Smooth deceleration in the last 7 cm before stopping
            if remaining < 0.07 or (not is_exit_run and front < 0.15):
                base_w = APPROACH_WHEEL_SPEED
            else:
                base_w = CRUISE_WHEEL_SPEED

            return self._drive_centered_wheels(base_w, s, dt, turn_rate)

        return 0.0, 0.0


# ================================================================== main

def _client():
    try:
        return mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    except AttributeError:  # paho-mqtt < 2
        return mqtt.Client()


def main():
    solver = Solver()
    client = _client()

    def send(cli, left, right):
        # The simulator parses exactly this shape - keep json's defaults.
        cli.publish(TOPIC_WHEEL_VEL, json.dumps({"left": float(left), "right": float(right)}))

    def on_message(cli, _userdata, msg):
        if msg.topic == TOPIC_SENSORS:
            send(cli, *solver.step(json.loads(msg.payload)))
        elif msg.topic == TOPIC_POSES:
            if msg.payload:  # an empty retained message just clears the topic
                solver.on_poses(json.loads(msg.payload))
        elif msg.topic == TOPIC_PELLETS:
            if msg.payload:
                solver.on_pellets(json.loads(msg.payload))
        elif msg.topic == TOPIC_RESULT:
            solver.log(f"result: {msg.payload.decode()}")
            solver.done = True
            send(cli, 0.0, 0.0)
            cli.disconnect()

    client.on_message = on_message
    client.connect(MQTT_HOST, MQTT_PORT)
    for topic in (TOPIC_POSES, TOPIC_PELLETS, TOPIC_RESULT, TOPIC_SENSORS):
        client.subscribe(topic)
    print("connected, waiting for the simulator", flush=True)
    client.loop_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
