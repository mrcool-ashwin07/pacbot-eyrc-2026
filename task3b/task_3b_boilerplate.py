#!/usr/bin/env python3
"""
# ============================================================
# e-Yantra Robotics Competition (eYRC 2026-27)
# Theme:            PacBot (PB)
# Task Name:        Task 3B - Dual-Ghost Evasion & Multi-Loop Maze Navigation
# Team ID:          6709
# Author Name:      Ashwin Govindaraj
# Team Members:     Ashwin Govindaraj, Pooja, Prajin, Dharaneesh K C
# Filename:         task_3b_boilerplate.py
# Description:      High-Risk-Only Spatio-Temporal State-Space A* Planner,
#                   100 Hz Sub-Cell + Velocity Dual-Ghost Intercept Detector,
#                   100 Hz 3-State Extended Kalman Filter (EKF) Localizer, and
#                   Two-Stage 30 rad/s Continuous Differential Arc Controller.
# ============================================================
"""

from collections import deque
import heapq
import itertools
import json
import math
import socket

import paho.mqtt.client as mqtt

try:
    import maze_3b as maze_mod
    from maze_3b import Maze
except ImportError:
    import maze_3a as maze_mod
    from maze_3a import Maze


# ============================================================
# MQTT CONFIGURATION
# ============================================================

MQTT_HOST = "localhost"
MQTT_PORT = 1883

TOPIC_SENSORS = "pacbot/sensors"
TOPIC_PELLETS = "pacbot/pellets"
TOPIC_GHOST = "pacbot/ghost"
TOPIC_GHOST2 = "pacbot/ghost2"
TOPIC_RESULT = "pacbot/result"
TOPIC_WHEEL_VEL = "pacbot/wheel_vel"


# ============================================================
# ROBOT PHYSICAL PARAMETERS
# ============================================================

WHEEL_RADIUS = 0.017
HALF_TRACK = 0.039
TRACK = 2.0 * HALF_TRACK
WHEEL_LIMIT = 30.0

TICKS_PER_REV = 360
TICK_RAD = 2.0 * math.pi / TICKS_PER_REV

AXLE_BACK = 0.033
SPAWN_X = -0.150

NO_HIT = 2.0


# ============================================================
# 3-MODE HIGH-SPEED & ZERO-COLLISION CONTROL CONFIGURATION
# ============================================================

# Mode A: Straight-line acceleration & cruise (30 rad/s = 0.510 m/s)
FAST_CRUISE_SPEED = 30.0      # Maximum 30 rad/s on straightaways
CRUISE_SPEED = 30.0           # Single-cell straight speed
MAX_ACCEL_RATE = 600.0        # Instantaneous launch & corner exit acceleration
BRAKE_DECEL = 13.5            # Late, minimal corner-entry braking (m/s^2)

# Mode B: Two-Stage High-Speed Continuous Curved Cornering
CORNER_ENTRY_SPEED = 26.0     # High-speed corner entry
CORNER_EXIT_SPEED = 30.0      # Immediate 30 rad/s launch out of turns
ARC_BASE_SPEED = 18.5         # Fast continuous forward arc speed at 90-deg apex
TURN_MAX_SPEED = 28.0         # Differential angular speed (outer + / inner -)
TURN_MIN_SPEED = 6.8          # Crisp curve completion floor (zero tail stall)

EARLY_TURN_DIST = 0.076       # Start arc 7.6 cm before corner center
PELLET_TURN_DIST = 0.060      # Start arc 6.0 cm before corner center if pellet on corner

# Mode C: Emergency wall-safety thresholds (m)
FRONT_SLOW_DIST = 0.145
FRONT_APPROACH_DIST = 0.105
FRONT_EMERGENCY_DIST = 0.076
SIDE_DANGER_DIST = 0.046
SIDE_WALL_THRESHOLD = 0.150


# ============================================================
# EXIT CONFIGURATION
# ============================================================

TASK3B_EXITS = [
    ((7, 14), Maze.EAST, (7, 15), (7, 16)),
    ((0, 7), Maze.NORTH, (-1, 7), (-2, 7)),
]


# ============================================================
# GENERAL UTILITIES
# ============================================================

def _mqtt_client():
    try:
        return mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    except AttributeError:
        return mqtt.Client()


def wheels(forward, turn):
    """Differential drive mixer: +turn steers LEFT (CCW), -turn steers RIGHT (CW)."""
    return forward - turn, forward + turn


def wrap(a):
    """Fold angle in radians into (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def _cell_center_xy(maze, cell):
    """Metric (x, y) coordinates of `cell` center in the maze frame."""
    r, c = cell
    return c * maze.pitch, (maze.grid - 1 - r) * maze.pitch


def _has_wall(maze, cell, heading):
    if not maze.in_bounds(cell):
        return False
    if heading == Maze.EAST:
        return maze.wall_east_of(cell)
    if heading == Maze.NORTH:
        return maze.wall_north_of(cell)
    if heading == Maze.WEST:
        return maze.wall_west_of(cell)
    return maze.wall_south_of(cell)


def _expected_front_tof_when_axle_centered(maze, cell, heading):
    """Expected forward ToF (sl/sr) distance when the wheel axle is at `cell` centre."""
    r, c = cell
    k = 0
    while maze.in_bounds((r, c)):
        if _has_wall(maze, (r, c), heading):
            return k * maze.pitch + 0.077
        dr, dc = Maze.DELTA[heading]
        r += dr
        c += dc
        k += 1
    return None


# ============================================================
# DISTANCE PRECOMPUTATION
# ============================================================

def precompute_all_pairs_distances(maze):
    """Precompute exact walkable graph steps between all 225x225 cell pairs."""
    dist = {}
    for r in range(maze.grid):
        for c in range(maze.grid):
            start = (r, c)
            d_map = {start: 0}
            q = deque([start])
            while q:
                cur = q.popleft()
                cd = d_map[cur]
                for _, nb in maze.neighbours(cur):
                    if nb not in d_map:
                        d_map[nb] = cd + 1
                        q.append(nb)
            dist[start] = d_map
    return dist


# ============================================================
# TURN COST (OPTIMIZED FOR HIGH-SPEED CONTINUOUS ARCS)
# ============================================================

def _turn_cost(d1, d2):
    """Penalize 90-deg turns by 0.40 cell-equivalents and 180-deg reversals by
    1.50 cell-equivalents so A* strongly favors continuous forward arcs."""
    diff = abs(d1 - d2) % 4
    if diff == 3:
        diff = 1
    if diff == 2:
        return 1.50
    return diff * 0.40


# ============================================================
# HIGH-CONFIDENCE GHOST PREDICTOR & MINIMAL-DETOUR COST MAP
# ============================================================

def predict_ghost_next_cell(maze, ghost_cell, ghost_prev_cell, ghost_vel, ghost_xy=None):
    """Predict the immediate next cell a ghost is actively stepping into by
    combining its 100 Hz velocity vector (vx, vy) and sub-cell offset.
    Returns `None` if the ghost is stationary or has not committed to a direction."""
    if ghost_cell is None or not maze.in_bounds(ghost_cell):
        return None

    vx, vy = ghost_vel
    vel_mag = math.hypot(vx, vy)
    cx, cy = _cell_center_xy(maze, ghost_cell)
    if ghost_xy is not None:
        ox = ghost_xy[0] - cx
        oy = ghost_xy[1] - cy
    else:
        ox, oy = 0.0, 0.0

    intent_x = vx + 1.8 * ox
    intent_y = vy + 1.8 * oy

    best_nb = None
    best_score = -1e9
    for h_dir, nb in maze.neighbours(ghost_cell):
        if h_dir == Maze.EAST:
            ux, uy = 1.0, 0.0
        elif h_dir == Maze.NORTH:
            ux, uy = 0.0, 1.0
        elif h_dir == Maze.WEST:
            ux, uy = -1.0, 0.0
        else:
            ux, uy = 0.0, -1.0

        proj = intent_x * ux + intent_y * uy
        if nb == ghost_prev_cell:
            proj -= 0.15
        if proj > best_score:
            best_score = proj
            best_nb = nb

    # Require clear directional commitment before predicting a step
    if best_nb is not None and (best_score > 0.055 or vel_mag > 0.065):
        return best_nb

    if ghost_prev_cell is not None and vel_mag > 0.035:
        dr = ghost_cell[0] - ghost_prev_cell[0]
        dc = ghost_cell[1] - ghost_prev_cell[1]
        cand = (ghost_cell[0] + dr, ghost_cell[1] + dc)
        for _, nb in maze.neighbours(ghost_cell):
            if nb == cand:
                return cand
    return None


def build_spatiotemporal_ghost_map(maze, dist_matrix, bot_cell, ghosts):
    """High-Risk-Only Ghost Cost & Block Map:
    - Ignores ghosts that are > 3 steps away so the robot never takes early
      cautious detours.
    - When a ghost is within 3 steps (`bot_to_ghost <= 3`), hard-blocks ONLY
      `g_cell` and its immediate committed step `pred_1`, applying a tight local
      cost to 1-cell neighbours only on direct intercept paths."""
    cost_map = {}
    blocked = set()
    bot_dists = dist_matrix.get(bot_cell, {}) if bot_cell else {}

    for g_cell, g_prev, g_vel, g_xy in ghosts:
        if g_cell is None or not maze.in_bounds(g_cell):
            continue

        bot_to_ghost = bot_dists.get(g_cell, 99)
        pred_1 = predict_ghost_next_cell(maze, g_cell, g_prev, g_vel, g_xy)

        # Always avoid stepping directly onto the cell the ghost currently occupies
        blocked.add(g_cell)
        cost_map[g_cell] = cost_map.get(g_cell, 0.0) + 500.0

        # If the ghost is > 3 steps away, do NOT block or penalize surrounding
        # corridors — commit 100% to the shortest route!
        if bot_to_ghost > 3:
            if bot_to_ghost == 4 and pred_1 is not None:
                cost_map[pred_1] = cost_map.get(pred_1, 0.0) + 12.0
            continue

        # Ghost is close (<= 3 steps away): block its committed next step
        if pred_1 is not None:
            d_bot_pred = bot_dists.get(pred_1, 99)
            if d_bot_pred <= 2:
                blocked.add(pred_1)
            cost_map[pred_1] = cost_map.get(pred_1, 0.0) + 220.0

        # Only penalize immediate neighbours of `g_cell` if we are within 2 steps
        if bot_to_ghost <= 2:
            for _, nb in maze.neighbours(g_cell):
                if nb == pred_1:
                    blocked.add(nb)
                elif bot_dists.get(nb, 99) <= 1:
                    cost_map[nb] = cost_map.get(nb, 0.0) + 65.0
                else:
                    cost_map[nb] = cost_map.get(nb, 0.0) + 18.0

    return cost_map, blocked


# ============================================================
# 100 HZ EXTENDED KALMAN FILTER (EKF) LOCALIZER
# ============================================================

class EKFLocalizer:
    """Lightweight 100 Hz 3-State Extended Kalman Filter fusing:
    - Wheel Encoders (ds) & Z-Axis Gyroscope (yaw_rate) in the Prediction Step
    - Front ToF (sl, sr) longitudinal wall distance & wall angle in Update Step 1 & 2
    - Lateral ToF (fl, fr) corridor offset & rate in Update Step 3"""

    def __init__(self):
        self.s = 0.0          # Longitudinal distance from current cell center (m)
        self.y = 0.0          # Lateral offset from corridor centerline (m, +right / -left)
        self.yaw = 0.0        # Heading angle in world frame (rad)
        self.lat_rate = 0.0   # Filtered lateral velocity (m/s)

        # State covariance diagonal [p_s, p_y, p_yaw]
        self.p_s = 1e-4
        self.p_y = 1e-4
        self.p_yaw = 1e-4

    def reset_cell(self, new_s=0.0):
        self.s = float(new_s)
        self.y = 0.0
        self.lat_rate = 0.0
        self.p_s = 1e-4
        self.p_y = 1e-4

    def predict(self, ds, yaw_rate, dt, cardinal_yaw):
        """EKF Prediction Step using wheel encoder increment `ds` and gyro `yaw_rate`."""
        self.yaw = wrap(self.yaw + yaw_rate * dt)
        err_yaw = wrap(self.yaw - cardinal_yaw)
        self.s += ds * math.cos(err_yaw)

        self.p_s = min(0.010, self.p_s + 1.5e-4 * abs(ds) + 1e-5)
        self.p_y = min(0.010, self.p_y + 1.5e-4 * abs(ds) + 1e-5)
        self.p_yaw = min(0.015, self.p_yaw + 2.0e-4 * dt + 1e-5)

    def update_front_tof(self, exp_tof_curr, sl, sr, yaw_rate, cardinal_yaw):
        """EKF Measurement Update for longitudinal position `s` and heading `yaw`
        using the two forward ToF rays (`sl`, `sr`)."""
        front_avg = 0.5 * (sl + sr)

        if (
            exp_tof_curr is not None
            and exp_tof_curr < 1.75
            and sl < 1.85
            and sr < 1.85
            and abs(sl - sr) < 0.024
            and self.s >= 0.0
        ):
            s_meas = exp_tof_curr - front_avg
            innov_s = s_meas - self.s
            if abs(innov_s) < 0.068:
                r_s = 2.2e-4
                k_s = self.p_s / (self.p_s + r_s)
                self.s += k_s * innov_s
                self.p_s *= (1.0 - k_s)

        if sl < 0.36 and sr < 0.36 and abs(sl - sr) < 0.020 and abs(yaw_rate) < 0.20:
            yaw_meas = wrap(cardinal_yaw + math.atan2(sl - sr, 0.068))
            innov_yaw = wrap(yaw_meas - self.yaw)
            if abs(innov_yaw) < 0.11:
                r_yaw = 4.0e-4
                k_yaw = self.p_yaw / (self.p_yaw + r_yaw)
                self.yaw = wrap(self.yaw + k_yaw * innov_yaw)
                self.p_yaw *= (1.0 - k_yaw)

    def update_lateral_tof(self, raw_lat_err, valid_wall, dt):
        """EKF Measurement Update for lateral offset `y` and filtered rate `lat_rate`."""
        prev_y = self.y
        if valid_wall:
            r_y = 2.5e-4
            k_y = self.p_y / (self.p_y + r_y)
            self.y += k_y * (raw_lat_err - self.y)
            self.p_y *= (1.0 - k_y)
        else:
            self.y *= 0.85

        if dt > 0.0:
            raw_rate = (self.y - prev_y) / dt
            alpha = clamp(dt / (0.075 + dt), 0.0, 1.0)
            self.lat_rate += alpha * (raw_rate - self.lat_rate)


# ============================================================
# FAST PARENT-POINTER A* STATE-SPACE PATH PLANNER
# ============================================================

def _astar_state(
    maze, start_cell, start_dir, goal_cell, ghost_costs=None, blocked_cells=None
):
    if start_cell == goal_cell:
        return [start_cell], start_dir, 0.0

    def h(cell):
        return abs(cell[0] - goal_cell[0]) + abs(cell[1] - goal_cell[1])

    start_state = (start_cell, start_dir)
    best_g = {start_state: 0.0}
    parent = {}
    serial = itertools.count()
    open_heap = [(h(start_cell), 0.0, next(serial), start_cell, start_dir)]

    while open_heap:
        f_score, g_score, _, cell, curr_d = heapq.heappop(open_heap)
        state = (cell, curr_d)
        if g_score > best_g.get(state, float("inf")) + 1e-12:
            continue

        if cell == goal_cell:
            rev_path = [cell]
            walk = state
            while walk != start_state:
                walk = parent[walk]
                rev_path.append(walk[0])
            rev_path.reverse()
            return rev_path, curr_d, g_score

        for next_d, nxt in maze.neighbours(cell):
            if blocked_cells and nxt in blocked_cells and nxt != start_cell:
                continue
            extra = ghost_costs.get(nxt, 0.0) if ghost_costs else 0.0
            ng = g_score + 1.0 + _turn_cost(curr_d, next_d) + extra
            nstate = (nxt, next_d)
            if ng + 1e-12 < best_g.get(nstate, float("inf")):
                best_g[nstate] = ng
                parent[nstate] = state
                heapq.heappush(
                    open_heap,
                    (ng + h(nxt), ng, next(serial), nxt, next_d),
                )

    return [], start_dir, float("inf")


# ============================================================
# OPTIMAL PELLET ORDER + DUAL-EXIT PLANNING
# ============================================================

def plan_optimal_tsp_path(
    maze,
    dist_matrix,
    start_cell,
    start_heading,
    pellets,
    ghosts,
    extra_blocked=None,
):
    ghost_costs, ghost_blocked = build_spatiotemporal_ghost_map(
        maze, dist_matrix, start_cell, ghosts
    )
    hard_blocked = set(ghost_blocked)
    if extra_blocked:
        hard_blocked.update(extra_blocked)

    ghost_cells_only = {
        g_c for g_c, _, _, _ in ghosts if g_c is not None and maze.in_bounds(g_c)
    }

    best_cost = float("inf")
    best_path = None
    best_exit_info = TASK3B_EXITS[0]

    perms = list(itertools.permutations(pellets)) if pellets else [()]

    exit_infos = []
    if getattr(maze, "exits", None):
        for exit_def in maze.exits:
            exit_cell = maze.exit_cell(exit_def)
            dr, dc = Maze.DELTA[exit_def.side]
            out1 = (exit_cell[0] + dr, exit_cell[1] + dc)
            out2 = (out1[0] + dr, out1[1] + dc)
            exit_infos.append((exit_cell, exit_def.side, out1, out2))
    else:
        exit_infos = list(TASK3B_EXITS)

    for perm in perms:
        curr_c = start_cell
        curr_h = start_heading
        pellet_cost = 0.0
        pellet_path = [start_cell]
        valid = True

        for idx_p, p in enumerate(perm):
            leg_costs = ghost_costs if idx_p == 0 else None
            leg_blocked = hard_blocked if idx_p == 0 else ghost_cells_only

            seg, curr_h, cost = _astar_state(
                maze, curr_c, curr_h, p, ghost_costs=leg_costs, blocked_cells=leg_blocked
            )
            if not seg:
                seg, curr_h, cost = _astar_state(
                    maze,
                    curr_c,
                    curr_h,
                    p,
                    ghost_costs=leg_costs,
                    blocked_cells=ghost_cells_only,
                )
            if not seg:
                seg, curr_h, cost = _astar_state(
                    maze, curr_c, curr_h, p, ghost_costs=None, blocked_cells=None
                )
            if not seg:
                valid = False
                break

            # Only penalize a pellet if a ghost is literally sitting on it right now
            if idx_p == 0 and len(perm) > 1:
                min_g_to_p = min(
                    (dist_matrix.get(g_c, {}).get(p, 99) for g_c in ghost_cells_only),
                    default=99,
                )
                if min_g_to_p == 0:
                    cost += 45.0

            pellet_cost += cost
            pellet_path.extend(seg[1:])
            curr_c = p

        if not valid:
            continue

        exit_leg_costs = ghost_costs if len(perm) == 0 else None
        exit_leg_blocked = hard_blocked if len(perm) == 0 else ghost_cells_only

        for exit_info in exit_infos:
            exit_cell, exit_heading, out1, out2 = exit_info
            seg, end_h, e_cost = _astar_state(
                maze,
                curr_c,
                curr_h,
                exit_cell,
                ghost_costs=exit_leg_costs,
                blocked_cells=exit_leg_blocked,
            )
            if not seg:
                seg, end_h, e_cost = _astar_state(
                    maze,
                    curr_c,
                    curr_h,
                    exit_cell,
                    ghost_costs=exit_leg_costs,
                    blocked_cells=ghost_cells_only,
                )
            if not seg:
                seg, end_h, e_cost = _astar_state(
                    maze, curr_c, curr_h, exit_cell, ghost_costs=None, blocked_cells=None
                )
            if not seg:
                continue

            exit_guard_pen = 0.0
            if len(perm) == 0:
                min_g_to_exit = min(
                    (dist_matrix.get(g_c, {}).get(exit_cell, 99) for g_c in ghost_cells_only),
                    default=99,
                )
                if min_g_to_exit <= 1:
                    exit_guard_pen = 35.0

            total_cost = (
                pellet_cost + e_cost + _turn_cost(end_h, exit_heading) + exit_guard_pen
            )
            if total_cost < best_cost:
                best_cost = total_cost
                best_path = pellet_path + seg[1:]
                best_exit_info = exit_info

    if not best_path:
        return []

    _, _, out1, out2 = best_exit_info
    best_path.append(out1)
    best_path.append(out2)
    return best_path


# ============================================================
# MAIN 3-MODE ROBOT CONTROLLER (HIGH-RISK-ONLY REPLANNING)
# ============================================================

class Controller:

    def __init__(self, maze):
        self.maze = maze
        self.dist_matrix = precompute_all_pairs_distances(maze)
        self.ekf = EKFLocalizer()

        self.pellets = []
        self.have_pellets = False
        self.elapsed = 0.0
        self._ghost = None
        self._ghost2 = None
        self.prev_ticks = None

        # Live 100 Hz Ghost 1 state (starts at (7, 7))
        self.ghost_cell = (7, 7)
        self.ghost_prev_cell = None
        self.ghost_vel = (0.0, 0.0)
        self.ghost_last_xy = None

        # Live 100 Hz Ghost 2 state (starts at (2, 12))
        self.ghost2_cell = (2, 12)
        self.ghost2_prev_cell = None
        self.ghost2_vel = (0.0, 0.0)
        self.ghost2_last_xy = None

        # Wall centering calibration
        self.target_side_dist = 0.100
        self.side_calibrated = False

        # Navigation & Mode state
        self.planned = False
        self.path = []
        self.path_idx = 0
        self.init_axle_done = False
        self.curr_heading = Maze.EAST
        self.command_speed = 0.0

        # Mode B Continuous Cornering state
        self.cornering = False
        self.turn_target_h = Maze.EAST
        self.turn_dir = 0
        self.is_u_turn = False
        self.prev_turn_err = None

        # Replanning & Reverse-to-center state
        self.pellet_update_pending = False
        self.on_kite_route = False
        self.reversing_to_center = False
        self.last_verified_path_idx = -1
        self.last_replan_key = None

    @property
    def yaw(self):
        return self.ekf.yaw

    @yaw.setter
    def yaw(self, val):
        self.ekf.yaw = float(val)

    @property
    def run_dist(self):
        return self.ekf.s

    @run_dist.setter
    def run_dist(self, val):
        self.ekf.s = float(val)

    @property
    def ghost(self):
        return self._ghost

    @ghost.setter
    def ghost(self, payload):
        self._ghost = payload
        if payload is not None:
            self._record_ghost1(payload)

    @property
    def ghost2(self):
        return self._ghost2

    @ghost2.setter
    def ghost2(self, payload):
        self._ghost2 = payload
        if payload is not None:
            self._record_ghost2(payload)

    def _record_ghost1(self, g):
        cell = (int(g["row"]), int(g["col"]))
        gx = float(g["x"])
        gy = float(g["y"])
        if self.ghost_last_xy is not None:
            raw_vx = (gx - self.ghost_last_xy[0]) / 0.010
            raw_vy = (gy - self.ghost_last_xy[1]) / 0.010
            self.ghost_vel = (
                0.60 * self.ghost_vel[0] + 0.40 * raw_vx,
                0.60 * self.ghost_vel[1] + 0.40 * raw_vy,
            )
        self.ghost_last_xy = (gx, gy)
        if cell != self.ghost_cell:
            self.ghost_prev_cell = self.ghost_cell
            self.ghost_cell = cell

    def _record_ghost2(self, g):
        cell = (int(g["row"]), int(g["col"]))
        gx = float(g["x"])
        gy = float(g["y"])
        if self.ghost2_last_xy is not None:
            raw_vx = (gx - self.ghost2_last_xy[0]) / 0.010
            raw_vy = (gy - self.ghost2_last_xy[1]) / 0.010
            self.ghost2_vel = (
                0.60 * self.ghost2_vel[0] + 0.40 * raw_vx,
                0.60 * self.ghost2_vel[1] + 0.40 * raw_vy,
            )
        self.ghost2_last_xy = (gx, gy)
        if cell != self.ghost2_cell:
            self.ghost2_prev_cell = self.ghost2_cell
            self.ghost2_cell = cell

    def _get_ghosts(self):
        """Return list of (cell, prev_cell, vel, xy) for all active ghosts."""
        ghosts = [
            (self.ghost_cell, self.ghost_prev_cell, self.ghost_vel, self.ghost_last_xy)
        ]
        if self._ghost2 is not None or hasattr(maze_mod, "GHOST2_START"):
            ghosts.append(
                (self.ghost2_cell, self.ghost2_prev_cell, self.ghost2_vel, self.ghost2_last_xy)
            )
        return ghosts

    def maze_dist(self, c1, c2):
        if c1 is None or c2 is None:
            return 99
        return self.dist_matrix.get(c1, {}).get(c2, 99)

    def min_ghost_dist(self, cell):
        """Minimum walkable distance from `cell` to any active ghost."""
        if cell is None or not self.maze.in_bounds(cell):
            return 99
        return min(
            (self.maze_dist(cell, g_c) for g_c, _, _, _ in self._get_ghosts() if g_c is not None),
            default=99,
        )

    def _heading_between(self, c1, c2):
        dr = c2[0] - c1[0]
        dc = c2[1] - c1[1]
        for d in range(4):
            if Maze.DELTA[d] == (dr, dc):
                return d
        return self.curr_heading

    def _cell_is_lethal(self, cell):
        """Returns True ONLY if `cell` has a very high risk of immediate capture:
        - A ghost is currently in `cell`, OR
        - A ghost is adjacent (`d == 1`) AND actively stepping into `cell`."""
        if cell is None or not self.maze.in_bounds(cell):
            return False
        for g_c, g_p, g_v, g_xy in self._get_ghosts():
            if g_c is None or not self.maze.in_bounds(g_c):
                continue
            if cell == g_c:
                return True
            if self.maze_dist(cell, g_c) == 1:
                pred = predict_ghost_next_cell(self.maze, g_c, g_p, g_v, g_xy)
                if pred == cell:
                    return True
        return False

    def _upcoming_path_is_compromised(self):
        """VERY-HIGH-RISK-ONLY Replan Check:
        Ignores ghosts > 3 steps away and only triggers a replan if our immediate
        next 1-2 cells (`next_cell` or `after_cell`) face an imminent head-on
        collision or direct step-in by a ghost."""
        if not self.path or self.path_idx >= len(self.path) - 1:
            return False

        curr_cell = self.path[self.path_idx]
        # Never replan if the closest ghost is more than 3 steps away!
        if self.min_ghost_dist(curr_cell) > 3:
            return False

        next_cell = self.path[self.path_idx + 1]
        after_cell = (
            self.path[self.path_idx + 2]
            if self.path_idx + 2 < len(self.path)
            else None
        )

        for g_c, g_p, g_v, g_xy in self._get_ghosts():
            if g_c is None or not self.maze.in_bounds(g_c):
                continue
            d_curr_g = self.maze_dist(curr_cell, g_c)
            if d_curr_g > 3:
                continue

            pred = predict_ghost_next_cell(self.maze, g_c, g_p, g_v, g_xy)

            # 1. Immediate next cell (`step_bot == 1`) check:
            if self.maze.in_bounds(next_cell):
                if next_cell == g_c:
                    return True
                if self.maze_dist(next_cell, g_c) == 1 and (
                    pred == next_cell or pred == curr_cell
                ):
                    return True

            # 2. Second cell ahead (`step_bot == 2`) check:
            # Only replan if the ghost is in `after_cell` and walking head-on
            # into `next_cell`!
            if after_cell is not None and self.maze.in_bounds(after_cell):
                if after_cell == g_c and pred == next_cell:
                    return True

        return False

    def _plan_kiting_escape_route(self, curr_cell, heading):
        """Mode C Dual-Ghost Active Kiting when all direct paths are blocked."""
        ghosts = self._get_ghosts()
        ghost_costs, ghost_blocked = build_spatiotemporal_ghost_map(
            self.maze, self.dist_matrix, curr_cell, ghosts
        )
        preds = [
            predict_ghost_next_cell(self.maze, g_c, g_p, g_v, g_xy) or g_c
            for g_c, g_p, g_v, g_xy in ghosts
        ]

        target_ref = self.pellets[0] if self.pellets else (7, 14)
        best_wp = None
        best_score = -1e9
        spawn_pocket = {(14, 0), (14, 1), (13, 0)}

        for r in range(self.maze.grid):
            for c in range(self.maze.grid):
                cand = (r, c)
                if cand == curr_cell or cand in ghost_blocked or cand in spawn_pocket:
                    continue
                deg = len(self.maze.neighbours(cand))
                if deg < 2:
                    continue

                min_dg = self.min_ghost_dist(cand)
                min_dp = min(
                    (self.maze_dist(cand, pr) for pr in preds if pr is not None),
                    default=99,
                )
                dr_bot = self.maze_dist(curr_cell, cand)

                if min_dg < 3 or min_dp < 2 or dr_bot < 2 or dr_bot > 5:
                    continue
                if dr_bot >= min(min_dg, min_dp):
                    continue

                d_obj = self.maze_dist(cand, target_ref)
                score = (
                    3.6 * min(min_dg, min_dp)
                    - 1.2 * dr_bot
                    - 0.50 * d_obj
                    + 0.75 * (deg - 2)
                )
                if score > best_score:
                    best_score = score
                    best_wp = cand

        if best_wp is not None:
            seg, end_h, _ = _astar_state(
                self.maze,
                curr_cell,
                heading,
                best_wp,
                ghost_costs=ghost_costs,
                blocked_cells=ghost_blocked,
            )
            if seg and len(seg) >= 2:
                tail = plan_optimal_tsp_path(
                    self.maze,
                    self.dist_matrix,
                    best_wp,
                    end_h,
                    self.pellets,
                    ghosts,
                )
                if tail and len(tail) >= 2:
                    return seg + tail[1:]
                return seg

        best_nb = None
        best_nb_score = -1e9
        for h_dir, nb in self.maze.neighbours(curr_cell):
            if self._cell_is_lethal(nb):
                continue
            min_dg = self.min_ghost_dist(nb)
            min_dp = min(
                (self.maze_dist(nb, pr) for pr in preds if pr is not None),
                default=99,
            )
            deg_nb = len(self.maze.neighbours(nb))
            pocket_pen = 5.0 if nb in spawn_pocket else 0.0
            turn_pen = _turn_cost(heading, h_dir) * 1.8
            sc = 4.2 * min(min_dg, min_dp) + 1.5 * min_dg + 0.8 * deg_nb - turn_pen - pocket_pen
            if sc > best_nb_score:
                best_nb_score = sc
                best_nb = nb
        if best_nb is not None:
            return [curr_cell, best_nb]
        return []

    def _replan_from_cell(self, cell, heading, extra_blocked=None, reason="update"):
        """Rebuild route from `cell` while preserving forward momentum and EKF
        longitudinal state."""
        if not self.maze.in_bounds(cell):
            return False

        ghosts = self._get_ghosts()
        route = plan_optimal_tsp_path(
            self.maze,
            self.dist_matrix,
            cell,
            heading,
            self.pellets,
            ghosts,
            extra_blocked=extra_blocked,
        )

        route_unsafe = False
        if not route or len(route) < 2:
            route_unsafe = True
        else:
            if self.maze.in_bounds(route[1]) and self._cell_is_lethal(route[1]):
                route_unsafe = True

        used_kite = False
        if route_unsafe:
            kite_route = self._plan_kiting_escape_route(cell, heading)
            if kite_route and len(kite_route) >= 2:
                route = kite_route
                used_kite = True
                reason = f"{reason}->kite"

        if not route or len(route) < 2:
            return False

        new_first_h = self._heading_between(route[0], route[1])
        diff_h = (new_first_h - heading) % 4
        old_s = self.ekf.s

        self.path = route
        self.path_idx = 0
        self.curr_heading = heading
        self.cornering = False
        self.prev_turn_err = None
        self.on_kite_route = used_kite
        self.reversing_to_center = False

        if diff_h == 0:
            pass
        elif diff_h == 2:
            self.ekf.reset_cell(-clamp(old_s, 0.0, 0.085))
            self.command_speed = 0.0
        else:
            self.ekf.reset_cell(0.0)
            self.command_speed = min(self.command_speed, CORNER_ENTRY_SPEED)

        self.pellet_update_pending = False
        self.last_verified_path_idx = 0
        self.last_replan_key = (
            cell,
            self.ghost_cell,
            self.ghost2_cell,
            len(self.pellets),
        )
        print(
            f"[{self.elapsed:6.2f}s] Replanned at {cell} h={heading} "
            f"({reason}): {len(route)} cells, next={route[1]}"
        )
        return True

    def _count_straight_run_ahead(self):
        """Count how many cells ahead from `self.path_idx` continue straight
        along `self.curr_heading` before a turn."""
        count = 0
        idx = self.path_idx
        while idx < len(self.path) - 1:
            next_h = self._heading_between(self.path[idx], self.path[idx + 1])
            if next_h != self.curr_heading:
                break
            count += 1
            idx += 1
            if idx < len(self.path) - 1:
                after_h = self._heading_between(self.path[idx], self.path[idx + 1])
                if after_h != self.curr_heading:
                    break
        return count

    def on_pellets(self, msg):
        new_pellets = [tuple(c) for c in msg.get("pellets", [])]
        changed = new_pellets != self.pellets
        self.pellets = new_pellets
        self.have_pellets = True
        if changed and self.planned and self.init_axle_done:
            self.pellet_update_pending = True
        print(f"pellets remaining: {self.pellets}")

    def _verify_front_at_cell(self, cell, next_cell, heading, sl, sr):
        """Mode C ToF map verification: reject a route if a physical wall blocks it."""
        if not self.maze.in_bounds(cell) or not self.maze.in_bounds(next_cell):
            return True
        if sl >= 1.85 or sr >= 1.85 or abs(sl - sr) > 0.06:
            return True
        expected = _expected_front_tof_when_axle_centered(self.maze, cell, heading)
        measured = 0.5 * (sl + sr)
        unexpected_close = (
            measured < 0.165 if expected is None else measured < expected - 0.14
        )
        if not unexpected_close:
            return True
        print(
            f"[{self.elapsed:6.2f}s] Sensor/map mismatch at {cell}: "
            f"front={measured:.3f}m, expected={expected}"
        )
        self._replan_from_cell(cell, heading, extra_blocked={next_cell}, reason="front-ToF")
        return False

    # ========================================================
    # MODE A: EKF-FUSED STRAIGHT-LINE CORRIDOR CENTERING
    # ========================================================

    def _compute_centering_turn(self, cell, left_dist, right_dist, dt, yaw_rate):
        """Map-aware EKF lateral corridor centering fused with gyro heading lock."""
        fl = NO_HIT if left_dist <= 0.0 else float(left_dist)
        fr = NO_HIT if right_dist <= 0.0 else float(right_dist)

        target_yaw = wrap(self.curr_heading * (math.pi / 2))
        err_yaw = wrap(target_yaw - self.ekf.yaw)

        sensor_advance = max(0.0, self.ekf.s) + 0.069
        if not self.init_axle_done:
            has_left_wall = fl < SIDE_WALL_THRESHOLD
            has_right_wall = fr < SIDE_WALL_THRESHOLD
            in_doorway_seam = False
        elif not self.maze.in_bounds(cell):
            has_left_wall = False
            has_right_wall = False
            in_doorway_seam = True
        else:
            cells_ahead = int(math.floor((sensor_advance + 0.11) / self.maze.pitch))
            dr, dc = Maze.DELTA[self.curr_heading]
            s_cell = (cell[0] + dr * cells_ahead, cell[1] + dc * cells_ahead)
            pos_in_cell = (sensor_advance + 0.11) - (cells_ahead * self.maze.pitch)
            in_doorway_seam = (pos_in_cell < 0.028) or (pos_in_cell > (self.maze.pitch - 0.028))

            left_h = (self.curr_heading + 1) % 4
            right_h = (self.curr_heading + 3) % 4
            has_left_wall = _has_wall(self.maze, s_cell, left_h)
            has_right_wall = _has_wall(self.maze, s_cell, right_h)

        raw_lat_err = 0.0
        valid_wall = False
        if not in_doorway_seam and abs(err_yaw) < 0.22:
            if has_left_wall and has_right_wall and fl < SIDE_WALL_THRESHOLD and fr < SIDE_WALL_THRESHOLD:
                raw_lat_err = fl - fr
                valid_wall = True
                if abs(err_yaw) < 0.06:
                    meas_half = 0.5 * (fl + fr) * math.cos(err_yaw)
                    if 0.065 <= meas_half <= 0.115:
                        self.target_side_dist = 0.90 * self.target_side_dist + 0.10 * meas_half
            elif has_left_wall and fl < SIDE_WALL_THRESHOLD:
                raw_lat_err = 1.9 * (fl * math.cos(err_yaw) - self.target_side_dist)
                valid_wall = True
            elif has_right_wall and fr < SIDE_WALL_THRESHOLD:
                raw_lat_err = 1.9 * (self.target_side_dist - fr * math.cos(err_yaw))
                valid_wall = True

        if fl < 0.056 and fl < fr:
            raw_lat_err = min(raw_lat_err, -2.5 * (0.072 - fl))
            valid_wall = True
        elif fr < 0.056 and fr < fl:
            raw_lat_err = max(raw_lat_err, 2.5 * (0.072 - fr))
            valid_wall = True

        self.ekf.update_lateral_tof(raw_lat_err, valid_wall, dt)

        lat_yaw_corr = clamp(
            4.3 * self.ekf.y + 0.095 * self.ekf.lat_rate, -0.22, 0.22
        )
        total_yaw_err = wrap((target_yaw + lat_yaw_corr) - self.ekf.yaw)

        return clamp(7.8 * total_yaw_err - 0.60 * yaw_rate, -4.2, 4.2)

    # ========================================================
    # MODE B: TWO-STAGE HIGH-SPEED CONTINUOUS CORNERING
    # ========================================================

    def _start_continuous_corner(self, target_h, fl, fr):
        """Enter Mode B (Continuous Cornering) toward `target_h`."""
        self.cornering = True
        self.turn_target_h = target_h
        self.prev_turn_err = None
        diff = (target_h - self.curr_heading) % 4
        if diff == 1:
            self.turn_dir = 1    # 90-deg Left curve (CCW)
            self.is_u_turn = False
        elif diff == 3:
            self.turn_dir = -1   # 90-deg Right curve (CW)
            self.is_u_turn = False
        else:
            self.turn_dir = 1 if fl >= fr else -1
            self.is_u_turn = True

    def _execute_continuous_corner(
        self, curr_cell, next_cell, fl, fr, sl, sr, front_dist, yaw_rate, ds, dt
    ):
        """Mode B Two-Stage High-Speed Continuous Cornering:
        - Stage 1 (abs_err > 0.42 rad): Tight differential apex rotation with
          active front/side ToF clearance scaling (zero wall collisions).
        - Stage 2 (abs_err <= 0.42 rad): Early apex exit acceleration toward
          30.0 rad/s while finishing the final 24 degrees of alignment."""
        replan_key = (
            curr_cell,
            self.ghost_cell,
            self.ghost2_cell,
            len(self.pellets),
        )
        if (
            self.maze.in_bounds(next_cell)
            and self._cell_is_lethal(next_cell)
            and replan_key != self.last_replan_key
        ):
            self._replan_from_cell(
                curr_cell,
                self.curr_heading,
                extra_blocked={next_cell},
                reason="mid-curve-high-risk-evade",
            )
            curr_cell = self.path[self.path_idx]
            next_cell = self.path[self.path_idx + 1]
            desired_h = self._heading_between(curr_cell, next_cell)
            if desired_h != self.curr_heading:
                self._start_continuous_corner(desired_h, fl, fr)
            else:
                self.cornering = False

        target_yaw = wrap(self.turn_target_h * (math.pi / 2))
        err_yaw = wrap(target_yaw - self.ekf.yaw)
        abs_err = abs(err_yaw)

        crossed_zero = (
            self.prev_turn_err is not None
            and abs(self.prev_turn_err) < 0.35
            and (self.prev_turn_err * err_yaw <= 0.0)
        )
        self.prev_turn_err = err_yaw

        if not self.is_u_turn and ds > 0.0:
            proj = math.cos(abs_err)
            if proj > 0.15:
                self.ekf.s = clamp(self.ekf.s + ds * proj, 0.0, 0.100)

        # Seamless exit from Mode B -> Mode A once aligned within ~7.5 degrees (0.132 rad)
        exit_tol = 0.025 if self.is_u_turn else 0.132
        if abs_err <= exit_tol or crossed_zero:
            self.cornering = False
            self.curr_heading = self.turn_target_h
            self.prev_turn_err = None
            self.ekf.y = 0.0
            self.ekf.lat_rate = 0.0
            self.last_verified_path_idx = -1

            if sl < 0.18 and sr < 0.18 and abs(sl - sr) < 0.018:
                wall_yaw = wrap(target_yaw + math.atan2(sl - sr, 0.068))
                diff_w = wrap(wall_yaw - self.ekf.yaw)
                if abs(diff_w) < 0.12:
                    self.ekf.yaw = wrap(self.ekf.yaw + 0.45 * diff_w)

            exit_spd = self._sensor_speed_cap(CORNER_EXIT_SPEED, front_dist, fl, fr)
            self.command_speed = exit_spd
            turn_cmd = self._compute_centering_turn(curr_cell, fl, fr, dt, yaw_rate)
            return wheels(exit_spd, turn_cmd)

        if self.is_u_turn:
            w_mag = clamp(
                32.0 * abs_err - 0.60 * abs(yaw_rate),
                TURN_MIN_SPEED,
                TURN_MAX_SPEED,
            )
            turn_cmd = (w_mag if err_yaw > 0.0 else -w_mag) if abs_err < 0.55 else (self.turn_dir * w_mag)
            fwd_arc = 0.0
        else:
            if abs_err > 0.42:
                w_mag = clamp(
                    33.0 * abs_err - 0.60 * abs(yaw_rate),
                    TURN_MIN_SPEED,
                    TURN_MAX_SPEED,
                )
                align_factor = max(0.35, math.cos(min(abs_err, 1.32)))
                fwd_arc = ARC_BASE_SPEED + (CORNER_ENTRY_SPEED - ARC_BASE_SPEED) * align_factor
            else:
                w_mag = clamp(
                    24.0 * abs_err - 0.55 * abs(yaw_rate),
                    TURN_MIN_SPEED,
                    18.0,
                )
                surge_blend = (0.42 - abs_err) / 0.42
                fwd_arc = CORNER_ENTRY_SPEED + (CORNER_EXIT_SPEED - CORNER_ENTRY_SPEED) * surge_blend

            turn_cmd = (w_mag if err_yaw > 0.0 else -w_mag) if abs_err < 0.55 else (self.turn_dir * w_mag)

            if front_dist < 0.148:
                front_scale = clamp((front_dist - 0.058) / 0.090, 0.18, 1.0)
                fwd_arc *= front_scale

            outer_side = fr if turn_cmd > 0.0 else fl
            if outer_side < 0.060:
                side_scale = clamp((outer_side - 0.030) / 0.030, 0.18, 1.0)
                fwd_arc *= side_scale

            if front_dist < 0.050 or outer_side < 0.027:
                fwd_arc = 0.0

        self.command_speed = max(fwd_arc, 9.5 if not self.is_u_turn else 0.0)
        return wheels(fwd_arc, turn_cmd)

    # ========================================================
    # MODE A & C: SPEED RAMPING & SENSOR CAPS
    # ========================================================

    def _ramp_speed(self, target_speed, dt):
        target_speed = max(0.0, min(float(target_speed), WHEEL_LIMIT))
        if target_speed <= 0.0:
            self.command_speed = 0.0
        elif target_speed < self.command_speed:
            self.command_speed = target_speed
        else:
            step = MAX_ACCEL_RATE * max(0.0, dt)
            self.command_speed = min(target_speed, self.command_speed + step)
        return self.command_speed

    def _sensor_speed_cap(self, requested_speed, front_dist, left_dist, right_dist):
        """Mode C ToF speed limit: keeps 30 rad/s on open straights and caps speed near walls."""
        speed = min(float(requested_speed), WHEEL_LIMIT)
        if front_dist < FRONT_SLOW_DIST:
            speed = min(speed, CRUISE_SPEED)
        if front_dist < FRONT_APPROACH_DIST:
            speed = min(speed, CORNER_ENTRY_SPEED)
        if front_dist < FRONT_EMERGENCY_DIST:
            speed = min(speed, 9.0)
        valid_sides = [d for d in (left_dist, right_dist) if 0.015 < d < NO_HIT]
        if valid_sides and min(valid_sides) < SIDE_DANGER_DIST:
            speed = min(speed, CORNER_ENTRY_SPEED)
        return max(0.0, speed)

    def _braking_speed(self, requested_speed, remaining_distance):
        """Kinematic deceleration toward CORNER_ENTRY_SPEED before a 90-deg turn."""
        remaining = max(0.0, float(remaining_distance))
        v_entry = CORNER_ENTRY_SPEED * WHEEL_RADIUS
        max_linear_speed = math.sqrt(v_entry * v_entry + 2.0 * BRAKE_DECEL * remaining)
        max_wheel_speed = max_linear_speed / WHEEL_RADIUS
        return max(CORNER_ENTRY_SPEED * 0.85, min(float(requested_speed), max_wheel_speed))

    # ========================================================
    # MAIN 100 HZ DECISION LOOP
    # ========================================================

    def decide(self, s):
        dt = s["dt"]
        self.elapsed += dt

        left_dist = s["fl"]
        right_dist = s["fr"]
        fl = NO_HIT if left_dist <= 0.0 else float(left_dist)
        fr = NO_HIT if right_dist <= 0.0 else float(right_dist)
        sl = NO_HIT if s["sl"] <= 0.0 else float(s["sl"])
        sr = NO_HIT if s["sr"] <= 0.0 else float(s["sr"])
        front_dist = min(sl, sr)
        front_avg = 0.5 * (sl + sr)
        yaw_rate = s["gyro"][2]

        tl = s["ticks_l"]
        tr = s["ticks_r"]
        if self.prev_ticks is None or dt <= 0:
            ds = 0.0
        else:
            dl = tl - self.prev_ticks[0]
            dr = tr - self.prev_ticks[1]
            ds = WHEEL_RADIUS * ((dl + dr) / 2.0) * TICK_RAD
        self.prev_ticks = (tl, tr)

        # Side sensor auto-calibration at spawn
        if (
            not self.side_calibrated
            and 0.025 < fl < 0.14
            and 0.025 < fr < 0.14
        ):
            self.target_side_dist = clamp(0.5 * (fl + fr), 0.065, 0.115)
            self.side_calibrated = True

        if not self.have_pellets:
            return 0.0, 0.0

        # ----------------------------------------------------
        # PHASE 1: INSTANT PRE-MOVE ROUTE PLANNING (0.00s Clock Cost)
        # ----------------------------------------------------
        if not self.planned:
            self.ekf.yaw = 0.0
            self.ekf.reset_cell(0.0)
            spawn_cell = getattr(self.maze, "spawn_cell", (14, 0))
            self.path = plan_optimal_tsp_path(
                self.maze,
                self.dist_matrix,
                spawn_cell,
                Maze.EAST,
                self.pellets,
                self._get_ghosts(),
            )
            self.path_idx = 0
            self.last_verified_path_idx = -1
            if len(self.path) < 2:
                return 0.0, 0.0
            self.planned = True
            self.command_speed = FAST_CRUISE_SPEED
            print(
                f"[0.00s] Initial shortest route planned ({len(self.path)} cells), "
                f"exit target={self.path[-1]}"
            )

        cardinal_yaw = wrap(self.curr_heading * (math.pi / 2))

        # ----------------------------------------------------
        # PHASE 2: NON-STOP SPAWN CHUTE SPRINT INTO (14, 0)
        # ----------------------------------------------------
        if not self.init_axle_done:
            self.ekf.predict(ds, yaw_rate, dt, cardinal_yaw)
            init_target = abs(SPAWN_X) + AXLE_BACK  # 0.183 m
            spawn_cell = getattr(self.maze, "spawn_cell", (14, 0))

            exp_tof = _expected_front_tof_when_axle_centered(
                self.maze, spawn_cell, Maze.EAST
            )
            rem = init_target - self.ekf.s
            if exp_tof is not None and sl < 0.60 and sr < 0.60 and abs(sl - sr) < 0.025:
                tof_rem = front_avg - exp_tof
                if abs(tof_rem - rem) < 0.06:
                    rem = tof_rem

            first_step_h = (
                self._heading_between(self.path[0], self.path[1])
                if len(self.path) >= 2
                else Maze.EAST
            )
            first_step_east = (first_step_h == Maze.EAST)

            trigger_rem = 0.006 if first_step_east else EARLY_TURN_DIST
            if rem <= trigger_rem or front_dist <= 0.078:
                self.init_axle_done = True
                self.ekf.reset_cell(max(0.0, -rem) if first_step_east else 0.0)
                if not first_step_east:
                    self._start_continuous_corner(first_step_h, fl, fr)
                    return self._execute_continuous_corner(
                        self.path[0],
                        self.path[1],
                        fl,
                        fr,
                        sl,
                        sr,
                        front_dist,
                        yaw_rate,
                        0.0,
                        dt,
                    )
            else:
                target_spd = FAST_CRUISE_SPEED if (first_step_east or rem > 0.04) else CORNER_ENTRY_SPEED
                target_spd = self._sensor_speed_cap(target_spd, front_dist, fl, fr)
                spd = self._ramp_speed(target_spd, dt)
                turn = self._compute_centering_turn(
                    spawn_cell, left_dist, right_dist, dt, yaw_rate
                )
                return wheels(spd, turn)

        if not self.path or self.path_idx >= len(self.path) - 1:
            if self.path and self.maze.in_bounds(self.path[-1]):
                self._replan_from_cell(
                    self.path[-1], self.curr_heading, reason="path-end-continue"
                )
            if not self.path or self.path_idx >= len(self.path) - 1:
                return 0.0, 0.0

        curr_cell = self.path[self.path_idx]
        next_cell = self.path[self.path_idx + 1]
        is_exit_segment = not self.maze.in_bounds(next_cell)

        # ----------------------------------------------------
        # ACTIVE REVERSE-TO-CENTER RECOVERY (IF CORRIDOR BECOMES LETHAL)
        # ----------------------------------------------------
        if self.reversing_to_center:
            self.ekf.predict(ds, yaw_rate, dt, cardinal_yaw)
            if self.ekf.s <= 0.026:
                self.ekf.reset_cell(max(0.0, self.ekf.s))
                self.reversing_to_center = False
                blk = {next_cell} if self.maze.in_bounds(next_cell) else None
                self._replan_from_cell(
                    curr_cell,
                    self.curr_heading,
                    extra_blocked=blk,
                    reason="reversed-to-center-evade",
                )
                curr_cell = self.path[self.path_idx]
                next_cell = self.path[self.path_idx + 1]
                is_exit_segment = not self.maze.in_bounds(next_cell)
            else:
                err_y = wrap(cardinal_yaw - self.ekf.yaw)
                rev_turn = clamp(4.5 * err_y - 0.35 * yaw_rate, -2.5, 2.5)
                return wheels(-CORNER_ENTRY_SPEED, rev_turn)

        # ----------------------------------------------------
        # CELL-CENTER REPLANNING (ONLY ON PELLET OR VERY HIGH CAPTURE RISK)
        # ----------------------------------------------------
        replan_key = (
            curr_cell,
            self.ghost_cell,
            self.ghost2_cell,
            len(self.pellets),
        )
        if not self.cornering and abs(self.ekf.s) <= 0.045 and self.maze.in_bounds(curr_cell):
            if self.pellet_update_pending:
                self._replan_from_cell(curr_cell, self.curr_heading, reason="pellet-collected")
                curr_cell = self.path[self.path_idx]
                next_cell = self.path[self.path_idx + 1]
                is_exit_segment = not self.maze.in_bounds(next_cell)
            elif replan_key != self.last_replan_key and (
                self._upcoming_path_is_compromised() or self.on_kite_route
            ):
                blk = (
                    {next_cell}
                    if (self.maze.in_bounds(next_cell) and self._cell_is_lethal(next_cell))
                    else None
                )
                self._replan_from_cell(
                    curr_cell,
                    self.curr_heading,
                    extra_blocked=blk,
                    reason="high-risk-intercept" if not self.on_kite_route else "kite-recover",
                )
                curr_cell = self.path[self.path_idx]
                next_cell = self.path[self.path_idx + 1]
                is_exit_segment = not self.maze.in_bounds(next_cell)

            if self.last_verified_path_idx != self.path_idx:
                self.last_verified_path_idx = self.path_idx
                if not self._verify_front_at_cell(
                    curr_cell, next_cell, self.curr_heading, sl, sr
                ):
                    curr_cell = self.path[self.path_idx]
                    next_cell = self.path[self.path_idx + 1]
                    is_exit_segment = not self.maze.in_bounds(next_cell)

        desired_h = self._heading_between(curr_cell, next_cell)

        # ----------------------------------------------------
        # MODE B: ACTIVE CONTINUOUS CORNERING EXECUTION
        # ----------------------------------------------------
        if self.cornering:
            self.ekf.yaw = wrap(self.ekf.yaw + yaw_rate * dt)
            return self._execute_continuous_corner(
                curr_cell, next_cell, fl, fr, sl, sr, front_dist, yaw_rate, ds, dt
            )

        if desired_h != self.curr_heading:
            self.ekf.yaw = wrap(self.ekf.yaw + yaw_rate * dt)
            self._start_continuous_corner(desired_h, fl, fr)
            return self._execute_continuous_corner(
                curr_cell, next_cell, fl, fr, sl, sr, front_dist, yaw_rate, 0.0, dt
            )

        # ----------------------------------------------------
        # MODE C: MID-CORRIDOR EMERGENCY EVASION (IMMINENT COLLISION ONLY)
        # ----------------------------------------------------
        if self.maze.in_bounds(next_cell) and self._cell_is_lethal(next_cell):
            if self.ekf.s <= 0.045:
                self._replan_from_cell(
                    curr_cell,
                    self.curr_heading,
                    extra_blocked={next_cell},
                    reason="corridor-entry-abort",
                )
                curr_cell = self.path[self.path_idx]
                next_cell = self.path[self.path_idx + 1]
                desired_h = self._heading_between(curr_cell, next_cell)
                if desired_h != self.curr_heading:
                    self._start_continuous_corner(desired_h, fl, fr)
                    return self._execute_continuous_corner(
                        curr_cell, next_cell, fl, fr, sl, sr, front_dist, yaw_rate, 0.0, dt
                    )
            else:
                self.reversing_to_center = True
                self.ekf.predict(ds, yaw_rate, dt, cardinal_yaw)
                err_y = wrap(cardinal_yaw - self.ekf.yaw)
                rev_turn = clamp(4.5 * err_y - 0.35 * yaw_rate, -2.5, 2.5)
                return wheels(-CORNER_ENTRY_SPEED, rev_turn)

        # Ensure all 3 pellets are collected before exiting the maze
        if is_exit_segment and len(self.pellets) > 0:
            self._replan_from_cell(curr_cell, self.curr_heading, reason="pellet-recovery")
            curr_cell = self.path[self.path_idx]
            next_cell = self.path[self.path_idx + 1]
            is_exit_segment = not self.maze.in_bounds(next_cell)

        # ----------------------------------------------------
        # MODE A: EKF PREDICTION, SENSOR UPDATE & STRAIGHT-LINE SPRINT
        # ----------------------------------------------------
        self.ekf.predict(ds, yaw_rate, dt, cardinal_yaw)
        straight_cells_ahead = self._count_straight_run_ahead()

        exp_tof_curr = (
            None
            if is_exit_segment
            else _expected_front_tof_when_axle_centered(
                self.maze, curr_cell, self.curr_heading
            )
        )
        self.ekf.update_front_tof(exp_tof_curr, sl, sr, yaw_rate, cardinal_yaw)

        # SUB-MODE A1: Multi-cell straightaway or exit sprint (Full 30.0 rad/s!)
        if straight_cells_ahead > 1 or is_exit_segment:
            if self.ekf.s >= self.maze.pitch and not is_exit_segment:
                self.ekf.s -= self.maze.pitch
                self.path_idx += 1
                curr_cell = self.path[self.path_idx]
                if self.maze.in_bounds(curr_cell):
                    if self.pellet_update_pending:
                        self._replan_from_cell(
                            curr_cell, self.curr_heading, reason="handoff-pellet"
                        )
                        curr_cell = self.path[self.path_idx]
                    elif self._upcoming_path_is_compromised() or self.on_kite_route:
                        nxt_c = (
                            self.path[self.path_idx + 1]
                            if self.path_idx + 1 < len(self.path)
                            else None
                        )
                        blk_nxt = (
                            {nxt_c}
                            if (nxt_c and self.maze.in_bounds(nxt_c) and self._cell_is_lethal(nxt_c))
                            else None
                        )
                        self._replan_from_cell(
                            curr_cell,
                            self.curr_heading,
                            extra_blocked=blk_nxt,
                            reason="handoff-high-risk-evade",
                        )
                        curr_cell = self.path[self.path_idx]
                        if self.path_idx + 1 < len(self.path):
                            new_h = self._heading_between(
                                self.path[self.path_idx], self.path[self.path_idx + 1]
                            )
                            if new_h != self.curr_heading:
                                self._start_continuous_corner(new_h, fl, fr)
                                return self._execute_continuous_corner(
                                    self.path[self.path_idx],
                                    self.path[self.path_idx + 1],
                                    fl,
                                    fr,
                                    sl,
                                    sr,
                                    front_dist,
                                    yaw_rate,
                                    0.0,
                                    dt,
                                )

            target_spd = FAST_CRUISE_SPEED
            if not is_exit_segment:
                target_spd = self._sensor_speed_cap(target_spd, front_dist, fl, fr)
            spd = self._ramp_speed(target_spd, dt)
            turn = self._compute_centering_turn(
                curr_cell, left_dist, right_dist, dt, yaw_rate
            )
            return wheels(spd, turn)

        # SUB-MODE A2 -> MODE B HANDOFF: Final cell before a 90-degree corner turn
        rem_to_corner = self.maze.pitch - self.ekf.s
        has_front_wall = _has_wall(self.maze, next_cell, self.curr_heading)

        if has_front_wall and sl < 0.35 and sr < 0.35 and abs(sl - sr) < 0.025:
            tof_rem = front_avg - 0.077
            if abs(tof_rem - rem_to_corner) < 0.065:
                rem_to_corner = 0.25 * rem_to_corner + 0.75 * tof_rem

        has_upcoming_turn = False
        upcoming_h = self.curr_heading
        if self.path_idx + 2 < len(self.path):
            after_cell = self.path[self.path_idx + 2]
            upcoming_h = self._heading_between(next_cell, after_cell)
            has_upcoming_turn = (upcoming_h != self.curr_heading)

        early_turn_dist = (
            (PELLET_TURN_DIST if next_cell in self.pellets else EARLY_TURN_DIST)
            if has_upcoming_turn
            else 0.006
        )
        front_wall_trigger = (
            has_front_wall
            and self.ekf.s >= 0.125
            and front_dist <= (0.077 + early_turn_dist if has_upcoming_turn else 0.082)
        )

        if (
            rem_to_corner <= early_turn_dist
            or front_wall_trigger
            or (self.ekf.s >= 0.145 and front_dist <= 0.082)
        ):
            self.path_idx += 1
            self.ekf.reset_cell(0.0)

            if self.maze.in_bounds(next_cell) and (
                self.pellet_update_pending
                or self._upcoming_path_is_compromised()
                or self.on_kite_route
            ):
                nxt_after = (
                    self.path[self.path_idx + 1]
                    if self.path_idx + 1 < len(self.path)
                    else None
                )
                blk_after = (
                    {nxt_after}
                    if (nxt_after and self.maze.in_bounds(nxt_after) and self._cell_is_lethal(nxt_after))
                    else None
                )
                self._replan_from_cell(
                    next_cell,
                    self.curr_heading,
                    extra_blocked=blk_after,
                    reason="corner-high-risk-replan",
                )
                if len(self.path) >= 2:
                    new_h = self._heading_between(self.path[0], self.path[1])
                    if new_h != self.curr_heading:
                        self._start_continuous_corner(new_h, fl, fr)
                        return self._execute_continuous_corner(
                            self.path[0],
                            self.path[1],
                            fl,
                            fr,
                            sl,
                            sr,
                            front_dist,
                            yaw_rate,
                            0.0,
                            dt,
                        )
                    spd = self._ramp_speed(FAST_CRUISE_SPEED, dt)
                    turn = self._compute_centering_turn(
                        self.path[0], left_dist, right_dist, dt, yaw_rate
                    )
                    return wheels(spd, turn)

            if has_upcoming_turn and self.path_idx + 1 < len(self.path):
                self._start_continuous_corner(upcoming_h, fl, fr)
                return self._execute_continuous_corner(
                    next_cell,
                    self.path[self.path_idx + 1],
                    fl,
                    fr,
                    sl,
                    sr,
                    front_dist,
                    yaw_rate,
                    0.0,
                    dt,
                )

            spd = self._ramp_speed(FAST_CRUISE_SPEED, dt)
            turn = self._compute_centering_turn(
                next_cell, left_dist, right_dist, dt, yaw_rate
            )
            return wheels(spd, turn)

        # Smooth approach speed toward the early turn-in point
        rem_to_turn_in = max(0.0, rem_to_corner - early_turn_dist)
        target_spd = self._braking_speed(CRUISE_SPEED, rem_to_turn_in)
        target_spd = self._sensor_speed_cap(target_spd, front_dist, fl, fr)
        spd = self._ramp_speed(target_spd, dt)
        turn = self._compute_centering_turn(
            curr_cell, left_dist, right_dist, dt, yaw_rate
        )
        return wheels(spd, turn)


# ============================================================
# MQTT MAIN FUNCTION
# ============================================================

def main():
    maze = Maze.official()
    maze_id = getattr(maze_mod, "MAZE_ID", "official")
    spawn_row = getattr(maze, "spawn_row", 14)

    print(
        f"official maze {maze_id}: {maze.grid}x{maze.grid}, "
        f"spawn row {spawn_row}, exits={getattr(maze, 'exits', None)}",
        flush=True,
    )

    controller = Controller(maze)
    client = _mqtt_client()

    def on_message(cli, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode())

            if msg.topic == TOPIC_PELLETS:
                controller.on_pellets(payload)
                return

            if msg.topic == TOPIC_GHOST:
                controller.ghost = payload
                return

            if msg.topic == TOPIC_GHOST2:
                controller.ghost2 = payload
                return

            if msg.topic == TOPIC_RESULT:
                print(
                    f"run over: solved={payload.get('solved')}, "
                    f"collisions={payload.get('collisions')}",
                    flush=True,
                )
                cli.publish(
                    TOPIC_WHEEL_VEL,
                    json.dumps({"left": 0.0, "right": 0.0}),
                )
                return

            left, right = controller.decide(payload)
            left = float(left)
            right = float(right)

            peak = max(abs(left), abs(right))
            if peak > WHEEL_LIMIT:
                scale = WHEEL_LIMIT / peak
                left *= scale
                right *= scale

            # Key order MUST be "left" then "right" per Task 3B specification
            cli.publish(
                TOPIC_WHEEL_VEL,
                json.dumps({"left": left, "right": right}),
            )

        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            print(f"MQTT message error on {msg.topic}: {exc}", flush=True)

    client.on_message = on_message
    client.connect(MQTT_HOST, MQTT_PORT, keepalive=30)

    try:
        sock = client.socket()
        if sock is not None:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except Exception:
        pass

    client.subscribe(TOPIC_PELLETS)
    client.subscribe(TOPIC_GHOST)
    client.subscribe(TOPIC_GHOST2)
    client.subscribe(TOPIC_RESULT)
    client.subscribe(TOPIC_SENSORS)

    print("connected; waiting for the simulator", flush=True)
    client.loop_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
