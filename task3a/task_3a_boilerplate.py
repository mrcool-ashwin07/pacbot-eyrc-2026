#!/usr/bin/env python3
"""
# ============================================================
# e-Yantra Robotics Competition (eYRC 2026-27)
# Theme:            PacBot (PB)
# Task Name:        Task 3A - Pellet Collection & Curved Trajectory Navigation
# Team ID:          6709
# Author Name:      Ashwin Govindaraj
# Team Members:     Ashwin Govindaraj, Gautham A M, Gurucharan M, Dharaneesh K C
# Filename:         task_3a_boilerplate.py
# Description:      Minimum-Turn Dual-Exit State-Space A* Planner, 3-Mode
#                   Controller (Mode A: 30 rad/s Straight Sprint, Mode B:
#                   Continuous Differential Arc Cornering, Mode C: ToF &
#                   100 Hz Predictive Ghost Safety Override).
# ============================================================
"""

from collections import deque
import heapq
import itertools
import json
import math
import socket

import paho.mqtt.client as mqtt

import maze_3a
from maze_3a import Maze


# ============================================================
# MQTT CONFIGURATION
# ============================================================

MQTT_HOST = "localhost"
MQTT_PORT = 1883

TOPIC_SENSORS = "pacbot/sensors"
TOPIC_PELLETS = "pacbot/pellets"
TOPIC_GHOST = "pacbot/ghost"
TOPIC_RESULT = "pacbot/result"
TOPIC_WHEEL_VEL = "pacbot/wheel_vel"


# ============================================================
# ROBOT PARAMETERS
# ============================================================

WHEEL_RADIUS = 0.017
HALF_TRACK = 0.039

WHEEL_LIMIT = 30.0

TICKS_PER_REV = 360
TICK_RAD = 2.0 * math.pi / TICKS_PER_REV

AXLE_BACK = 0.033
SPAWN_X = -0.150

NO_HIT = 2.0


# ============================================================
# 3-MODE SPEED & CONTROL CONFIGURATION (rad/s)
# ============================================================

# Mode A: Straight-line acceleration & cruise
FAST_CRUISE_SPEED = 30.0   # Maximum 30 rad/s on straightaways
CRUISE_SPEED = 30.0        # Single-cell straight speed
MAX_ACCEL_RATE = 300.0     # Reach cruise quickly without a stop-and-go launch
BRAKE_DECEL = 8.0          # Late corner entry braking (m/s^2)

# Mode B: Continuous curved cornering
CORNER_ENTRY_SPEED = 21.0  # Continuous, bounded corner-entry speed
ARC_BASE_SPEED = 14.5      # Forward arc speed at the 90-deg corner apex
TURN_MAX_SPEED = 24.5      # Differential angular speed (outer wheel + / inner wheel -)
TURN_MIN_SPEED = 4.8       # Crisp curve exit speed (zero tail stall)
EARLY_TURN_DIST = 0.075    # Start the arc 7.5 cm before the junction center

# Mode C: Emergency safety thresholds (m)
FRONT_SLOW_DIST = 0.165
FRONT_APPROACH_DIST = 0.120
FRONT_EMERGENCY_DIST = 0.082
SIDE_DANGER_DIST = 0.048
SIDE_WALL_THRESHOLD = 0.150


# ============================================================
# EXIT CONFIGURATION
# ============================================================

TASK3A_EXITS = [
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
# TURN COST (MINIMIZES TURNS FOR MAXIMUM 30 RAD/S STRAIGHTS)
# ============================================================

def _turn_cost(d1, d2):
    """Penalize turns by 0.65 cell-equivalents so A* chooses routes with
    fewer turns and longer 30 rad/s straightaways."""
    diff = abs(d1 - d2) % 4
    if diff == 3:
        diff = 1
    return diff * 0.65


# ============================================================
# GHOST PREDICTION & COST MAP
# ============================================================

def predict_ghost_next_cell(maze, ghost_cell, ghost_prev_cell, ghost_vel):
    if ghost_cell is None or not maze.in_bounds(ghost_cell):
        return None
    vx, vy = ghost_vel
    pred_dr = -1 if vy > 0.035 else (1 if vy < -0.035 else 0)
    pred_dc = 1 if vx > 0.035 else (-1 if vx < -0.035 else 0)
    if pred_dr != 0 or pred_dc != 0:
        cand = (ghost_cell[0] + pred_dr, ghost_cell[1] + pred_dc)
        for _, nb in maze.neighbours(ghost_cell):
            if nb == cand:
                return cand
    if ghost_prev_cell is not None:
        dr = ghost_cell[0] - ghost_prev_cell[0]
        dc = ghost_cell[1] - ghost_prev_cell[1]
        cand = (ghost_cell[0] + dr, ghost_cell[1] + dc)
        for _, nb in maze.neighbours(ghost_cell):
            if nb == cand:
                return cand
    return None


def build_ghost_cost_map(
    maze, dist_matrix, bot_cell, ghost_cell, ghost_prev_cell=None, ghost_vel=(0.0, 0.0)
):
    cost_map = {}
    blocked = set()
    if ghost_cell is None or not maze.in_bounds(ghost_cell):
        return cost_map, blocked

    bot_to_ghost = dist_matrix.get(bot_cell, {}).get(ghost_cell, 99) if bot_cell else 99
    pred_next = predict_ghost_next_cell(maze, ghost_cell, ghost_prev_cell, ghost_vel)

    blocked.add(ghost_cell)
    cost_map[ghost_cell] = 500.0

    # When the ghost is far (> 7 walkable steps), keep aura light so A* takes shortest path
    if bot_to_ghost > 7:
        if pred_next is not None:
            cost_map[pred_next] = 8.0
        for _, nb in maze.neighbours(ghost_cell):
            cost_map[nb] = max(cost_map.get(nb, 0.0), 3.0)
        return cost_map, blocked

    if pred_next is not None:
        blocked.add(pred_next)
        cost_map[pred_next] = 220.0
        for _, nb2 in maze.neighbours(pred_next):
            if nb2 != ghost_cell:
                cost_map[nb2] = max(cost_map.get(nb2, 0.0), 22.0)

    # A close ghost is a moving obstacle, not merely an expensive cell. Hard
    # block its one-cell aura so a fast route cannot enter the capture zone
    # between two 100 Hz updates.
    if bot_to_ghost <= 5:
        for _, nb in maze.neighbours(ghost_cell):
            blocked.add(nb)
        if pred_next is not None:
            for _, nb in maze.neighbours(pred_next):
                blocked.add(nb)

    g_dists = dist_matrix.get(ghost_cell, {})
    for cell, d in g_dists.items():
        if d == 1:
            cost_map[cell] = max(cost_map.get(cell, 0.0), 38.0)
        elif d == 2:
            cost_map[cell] = max(cost_map.get(cell, 0.0), 7.0)

    return cost_map, blocked


# ============================================================
# A* STATE-SPACE PATH PLANNER
# ============================================================

def _astar_state(
    maze, start_cell, start_dir, goal_cell, ghost_costs=None, blocked_cells=None
):
    if start_cell == goal_cell:
        return [start_cell], start_dir, 0.0

    def h(cell):
        return abs(cell[0] - goal_cell[0]) + abs(cell[1] - goal_cell[1])

    open_heap = [(h(start_cell), 0.0, start_cell, start_dir, [start_cell])]
    best_g = {}

    while open_heap:
        f, g, cell, curr_d, path = heapq.heappop(open_heap)
        if cell == goal_cell:
            return path, curr_d, g

        state = (cell, curr_d)
        if state in best_g and best_g[state] <= g:
            continue
        best_g[state] = g

        for next_d, nxt in maze.neighbours(cell):
            if blocked_cells and nxt in blocked_cells and nxt != start_cell:
                continue
            extra = ghost_costs.get(nxt, 0.0) if ghost_costs else 0.0
            ng = g + 1.0 + _turn_cost(curr_d, next_d) + extra
            nstate = (nxt, next_d)
            if nstate not in best_g or ng < best_g[nstate]:
                heapq.heappush(open_heap, (ng + h(nxt), ng, nxt, next_d, path + [nxt]))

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
    ghost_cell=None,
    ghost_prev_cell=None,
    ghost_vel=(0.0, 0.0),
    extra_blocked=None,
):
    ghost_costs, ghost_blocked = build_ghost_cost_map(
        maze, dist_matrix, start_cell, ghost_cell, ghost_prev_cell, ghost_vel
    )
    hard_blocked = set(ghost_blocked)
    if extra_blocked:
        hard_blocked.update(extra_blocked)

    g_dists = dist_matrix.get(ghost_cell, {}) if ghost_cell is not None else {}
    ghost_close = (
        ghost_cell is not None
        and start_cell is not None
        and dist_matrix.get(start_cell, {}).get(ghost_cell, 99) <= 5
    )

    best_cost = float("inf")
    best_path = None
    best_exit_info = TASK3A_EXITS[0]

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
        exit_infos = list(TASK3A_EXITS)

    for perm in perms:
        curr_c = start_cell
        curr_h = start_heading
        pellet_cost = 0.0
        pellet_path = [start_cell]
        valid = True

        for idx_p, p in enumerate(perm):
            leg_costs = ghost_costs if idx_p == 0 else None
            leg_blocked = (
                hard_blocked if idx_p == 0 else ({ghost_cell} if ghost_cell else None)
            )

            seg, curr_h, cost = _astar_state(
                maze, curr_c, curr_h, p, ghost_costs=leg_costs, blocked_cells=leg_blocked
            )
            if not seg and not ghost_close:
                only_g = {ghost_cell} if ghost_cell is not None else None
                seg, curr_h, cost = _astar_state(
                    maze, curr_c, curr_h, p, ghost_costs=leg_costs, blocked_cells=only_g
                )
            if not seg and not ghost_close:
                seg, curr_h, cost = _astar_state(
                    maze, curr_c, curr_h, p, ghost_costs=None, blocked_cells=None
                )
            if not seg:
                valid = False
                break

            if idx_p == 0 and len(perm) > 1 and g_dists.get(p, 99) <= 2:
                cost += 25.0

            pellet_cost += cost
            pellet_path.extend(seg[1:])
            curr_c = p

        if not valid:
            continue

        exit_leg_costs = ghost_costs if len(perm) == 0 else None
        exit_leg_blocked = (
            hard_blocked if len(perm) == 0 else ({ghost_cell} if ghost_cell else None)
        )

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
            if not seg and not ghost_close:
                only_g = {ghost_cell} if ghost_cell is not None else None
                seg, end_h, e_cost = _astar_state(
                    maze,
                    curr_c,
                    curr_h,
                    exit_cell,
                    ghost_costs=exit_leg_costs,
                    blocked_cells=only_g,
                )
            if not seg and not ghost_close:
                seg, end_h, e_cost = _astar_state(
                    maze, curr_c, curr_h, exit_cell, ghost_costs=None, blocked_cells=None
                )
            if not seg:
                continue

            total_cost = pellet_cost + e_cost + _turn_cost(end_h, exit_heading)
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
# MAIN 3-MODE ROBOT CONTROLLER
# ============================================================

class Controller:

    def __init__(self, maze):
        self.maze = maze
        self.dist_matrix = precompute_all_pairs_distances(maze)
        self.pellets = []
        self.have_pellets = False
        self.elapsed = 0.0
        self._ghost = None
        self.prev_ticks = None

        # Live 100 Hz Ghost state
        self.ghost_cell = getattr(maze, "ghost_home", (7, 7))
        self.ghost_prev_cell = None
        self.ghost_vel = (0.0, 0.0)
        self.ghost_last_xy = None

        # Wall centering state
        self.target_side_dist = 0.100
        self.side_calibrated = False
        self.prev_lat_err = 0.0
        self.filtered_lat_rate = 0.0

        # Navigation & Mode state
        self.planned = False
        self.path = []
        self.path_idx = 0
        self.init_axle_done = False
        self.curr_heading = Maze.EAST
        self.yaw = 0.0
        self.run_dist = 0.0
        self.command_speed = 0.0

        # Mode B Continuous Cornering state
        self.cornering = False
        self.turn_target_h = Maze.EAST
        self.turn_dir = 0
        self.is_u_turn = False
        self.prev_turn_err = None

        # Replanning guards
        self.pellet_update_pending = False
        self.last_verified_path_idx = -1
        self.last_replan_key = None

    @property
    def ghost(self):
        return self._ghost

    @ghost.setter
    def ghost(self, payload):
        self._ghost = payload
        if payload is not None:
            self._record_ghost(payload)

    def _record_ghost(self, g):
        cell = (int(g["row"]), int(g["col"]))
        gx = float(g["x"])
        gy = float(g["y"])
        if self.ghost_last_xy is not None:
            raw_vx = (gx - self.ghost_last_xy[0]) / 0.010
            raw_vy = (gy - self.ghost_last_xy[1]) / 0.010
            self.ghost_vel = (
                0.65 * self.ghost_vel[0] + 0.35 * raw_vx,
                0.65 * self.ghost_vel[1] + 0.35 * raw_vy,
            )
        self.ghost_last_xy = (gx, gy)
        if cell != self.ghost_cell:
            self.ghost_prev_cell = self.ghost_cell
            self.ghost_cell = cell

    def maze_dist(self, c1, c2):
        if c1 is None or c2 is None:
            return 99
        return self.dist_matrix.get(c1, {}).get(c2, 99)

    def _heading_between(self, c1, c2):
        dr = c2[0] - c1[0]
        dc = c2[1] - c1[1]
        for d in range(4):
            if Maze.DELTA[d] == (dr, dc):
                return d
        return self.curr_heading

    def _upcoming_path_is_compromised(self):
        """Mode C check: returns True if the ghost is on or about to step into
        the next 2 cells of our planned route."""
        if self._ghost is None or not self.path or self.path_idx >= len(self.path) - 1:
            return False

        curr_cell = self.path[self.path_idx]
        # Give the ghost one reaction window plus one cell of margin. This
        # prevents committing to a shortest route that becomes unsafe before
        # the next pellet or junction update arrives.
        if self.maze_dist(curr_cell, self.ghost_cell) > 5:
            return False

        pred_next = predict_ghost_next_cell(
            self.maze, self.ghost_cell, self.ghost_prev_cell, self.ghost_vel
        )
        lethal_cells = {self.ghost_cell}
        if pred_next is not None:
            lethal_cells.add(pred_next)

        end_chk = min(len(self.path), self.path_idx + 5)
        for idx in range(self.path_idx + 1, end_chk):
            c = self.path[idx]
            if self.maze.in_bounds(c):
                if c in lethal_cells or self.maze_dist(c, self.ghost_cell) <= 1:
                    return True
        return False

    def _plan_kiting_escape_route(self, curr_cell, heading):
        """Mode C active kiting: when the ghost blocks direct access to the target,
        pick an open loop waypoint 3-4 cells away (preferring our current heading
        so we keep full momentum!)."""
        pred_next = predict_ghost_next_cell(
            self.maze, self.ghost_cell, self.ghost_prev_cell, self.ghost_vel
        )
        ghost_costs, ghost_blocked = build_ghost_cost_map(
            self.maze,
            self.dist_matrix,
            curr_cell,
            self.ghost_cell,
            self.ghost_prev_cell,
            self.ghost_vel,
        )

        target_ref = self.pellets[0] if self.pellets else (7, 14)
        best_wp = None
        best_score = -1e9

        for r in range(self.maze.grid):
            for c in range(self.maze.grid):
                cand = (r, c)
                if cand == curr_cell or cand in ghost_blocked:
                    continue
                dg = self.maze_dist(cand, self.ghost_cell)
                dp = self.maze_dist(cand, pred_next) if pred_next else dg
                dr_bot = self.maze_dist(curr_cell, cand)
                if dg < 3 or dp < 2 or dr_bot < 2 or dr_bot > 4:
                    continue
                d_obj = self.maze_dist(cand, target_ref)
                score = 3.2 * min(dg, dp) - 1.2 * dr_bot - 0.6 * d_obj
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
                    ghost_cell=self.ghost_cell,
                    ghost_prev_cell=self.ghost_prev_cell,
                    ghost_vel=self.ghost_vel,
                )
                if tail and len(tail) >= 2:
                    return seg + tail[1:]
                return seg

        best_nb = None
        best_nb_score = -1e9
        for h_dir, nb in self.maze.neighbours(curr_cell):
            if nb == self.ghost_cell:
                continue
            dg = self.maze_dist(nb, self.ghost_cell)
            dp = self.maze_dist(nb, pred_next) if pred_next else dg
            turn_pen = _turn_cost(heading, h_dir) * 2.0
            sc = 4.0 * min(dg, dp) + 1.5 * dg - turn_pen
            if sc > best_nb_score:
                best_nb_score = sc
                best_nb = nb
        if best_nb is not None:
            return [curr_cell, best_nb]
        return []

    def _replan_from_cell(self, cell, heading, extra_blocked=None, reason="update"):
        """Rebuild route from `cell` while preserving forward momentum whenever
        the new path continues along the current heading."""
        if not self.maze.in_bounds(cell):
            return False

        route = plan_optimal_tsp_path(
            self.maze,
            self.dist_matrix,
            cell,
            heading,
            self.pellets,
            ghost_cell=self.ghost_cell,
            ghost_prev_cell=self.ghost_prev_cell,
            ghost_vel=self.ghost_vel,
            extra_blocked=extra_blocked,
        )

        route_unsafe = False
        if not route or len(route) < 2:
            route_unsafe = True
        else:
            for chk_c in route[1:min(len(route), 3)]:
                if self.maze.in_bounds(chk_c) and self.maze_dist(chk_c, self.ghost_cell) <= 1:
                    route_unsafe = True
                    break

        if route_unsafe:
            kite_route = self._plan_kiting_escape_route(cell, heading)
            if kite_route and len(kite_route) >= 2:
                route = kite_route
                reason = f"{reason}->kite"

        if not route or len(route) < 2:
            return False

        new_first_h = self._heading_between(route[0], route[1])
        same_direction = (new_first_h == heading)

        self.path = route
        self.path_idx = 0
        self.curr_heading = heading
        self.cornering = False
        self.prev_turn_err = None
        if not same_direction:
            self.run_dist = 0.0
            self.command_speed = min(self.command_speed, CORNER_ENTRY_SPEED)
        self.prev_lat_err = 0.0
        self.filtered_lat_rate = 0.0
        self.pellet_update_pending = False
        self.last_verified_path_idx = 0
        self.last_replan_key = (cell, self.ghost_cell, len(self.pellets))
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
    # MODE A: STRAIGHT-LINE CORRIDOR CENTERING
    # ========================================================

    def _compute_centering_turn(self, cell, left_dist, right_dist, dt, yaw_rate):
        """Map-aware PD corridor centering fused with gyro cardinal heading lock."""
        fl = NO_HIT if left_dist <= 0.0 else float(left_dist)
        fr = NO_HIT if right_dist <= 0.0 else float(right_dist)

        target_yaw = wrap(self.curr_heading * (math.pi / 2))
        err_yaw = wrap(target_yaw - self.yaw)

        sensor_advance = self.run_dist + 0.069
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

        lat_err = 0.0
        if not in_doorway_seam and abs(err_yaw) < 0.22:
            if has_left_wall and has_right_wall and fl < SIDE_WALL_THRESHOLD and fr < SIDE_WALL_THRESHOLD:
                lat_err = fl - fr
                if abs(err_yaw) < 0.06:
                    meas_half = 0.5 * (fl + fr) * math.cos(err_yaw)
                    if 0.065 <= meas_half <= 0.115:
                        self.target_side_dist = 0.90 * self.target_side_dist + 0.10 * meas_half
            elif has_left_wall and fl < SIDE_WALL_THRESHOLD:
                lat_err = 1.9 * (fl * math.cos(err_yaw) - self.target_side_dist)
            elif has_right_wall and fr < SIDE_WALL_THRESHOLD:
                lat_err = 1.9 * (self.target_side_dist - fr * math.cos(err_yaw))

        # Mode C close-wall safety push if the chassis ever drifts near a single wall
        if fl < 0.056 and fl < fr:
            lat_err = min(lat_err, -2.4 * (0.072 - fl))
        elif fr < 0.056 and fr < fl:
            lat_err = max(lat_err, 2.4 * (0.072 - fr))

        d_lat = (lat_err - self.prev_lat_err) / dt if dt > 0 else 0.0
        alpha = clamp(dt / (0.08 + dt), 0.0, 1.0) if dt > 0 else 0.0
        self.filtered_lat_rate += alpha * (d_lat - self.filtered_lat_rate)
        self.prev_lat_err = lat_err

        lat_yaw_corr = clamp(
            4.2 * lat_err + 0.095 * self.filtered_lat_rate, -0.22, 0.22
        )
        total_yaw_err = wrap((target_yaw + lat_yaw_corr) - self.yaw)

        return clamp(7.6 * total_yaw_err - 0.58 * yaw_rate, -4.0, 4.0)

    # ========================================================
    # MODE B: CONTINUOUS CORNERING INITIALIZATION & EXECUTION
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
        """Mode B Continuous Cornering:
        - Keeps both wheels moving along a tight circular arc for 90-deg turns
          by boosting the outer wheel and slowing the inner wheel.
        - Respects front wall clearance (`front_dist`) so it NEVER hits a wall.
        - Smoothly blends back into Mode A straight-line acceleration with 0 pause."""
        # Mode C mid-turn ghost check: if the ghost steps adjacent to our exit cell, redirect!
        if (
            self.maze.in_bounds(next_cell)
            and self.maze_dist(next_cell, self.ghost_cell) <= 1
            and (curr_cell, self.ghost_cell, len(self.pellets)) != self.last_replan_key
        ):
            self._replan_from_cell(
                curr_cell,
                self.curr_heading,
                extra_blocked={next_cell},
                reason="mid-curve-evade",
            )
            curr_cell = self.path[self.path_idx]
            next_cell = self.path[self.path_idx + 1]
            desired_h = self._heading_between(curr_cell, next_cell)
            if desired_h != self.curr_heading:
                self._start_continuous_corner(desired_h, fl, fr)

        target_yaw = wrap(self.turn_target_h * (math.pi / 2))
        err_yaw = wrap(target_yaw - self.yaw)
        abs_err = abs(err_yaw)

        crossed_zero = (
            self.prev_turn_err is not None
            and abs(self.prev_turn_err) < 0.35
            and (self.prev_turn_err * err_yaw <= 0.0)
        )
        self.prev_turn_err = err_yaw

        # Accumulate forward progress made along the new corridor heading during the curve
        if not self.is_u_turn and ds > 0.0:
            proj = math.cos(abs_err)
            if proj > 0.15:
                self.run_dist = clamp(self.run_dist + ds * proj, 0.0, 0.095)

        # Seamless exit from Mode B -> Mode A once aligned within ~6.5 degrees (0.115 rad)
        # (or ~1.2 degrees for a 180-deg U-turn)
        exit_tol = 0.022 if self.is_u_turn else 0.115
        if abs_err <= exit_tol or crossed_zero:
            self.cornering = False
            self.curr_heading = self.turn_target_h
            self.prev_turn_err = None
            self.prev_lat_err = 0.0
            self.filtered_lat_rate = 0.0
            self.last_verified_path_idx = -1

            # Quick wall-perpendicular yaw polish if a flat wall is right in front
            if sl < 0.18 and sr < 0.18 and abs(sl - sr) < 0.018:
                wall_yaw = wrap(target_yaw + math.atan2(sl - sr, 0.068))
                diff_w = wrap(wall_yaw - self.yaw)
                if abs(diff_w) < 0.12:
                    self.yaw = wrap(self.yaw + 0.45 * diff_w)

            # Immediately return a Mode A forward command (0.00s pause after turn!)
            exit_spd = self._sensor_speed_cap(
                 max(self.command_speed, CORNER_ENTRY_SPEED), front_dist, fl, fr
            )
            self.command_speed = exit_spd
            turn_cmd = self._compute_centering_turn(curr_cell, fl, fr, dt, yaw_rate)
            return wheels(exit_spd, turn_cmd)

        # Compute angular turn command (increases outer wheel, reduces inner wheel)
        w_mag = clamp(
            28.0 * abs_err - 0.65 * abs(yaw_rate),
            TURN_MIN_SPEED,
            TURN_MAX_SPEED,
        )
        turn_cmd = (w_mag if err_yaw > 0.0 else -w_mag) if abs_err < 0.55 else (self.turn_dir * w_mag)

        # Compute a continuous forward arc. A front ToF reading near a planned
        # corner wall is expected: the robot is supposed to turn around it,
        # not stop in front of it. Only critical clearance removes forward
        # motion, preserving the zero-collision emergency override.
        if self.is_u_turn:
            fwd_arc = 0.0
        else:
            align_factor = max(0.32, math.cos(min(abs_err, 1.35)))
            fwd_arc = ARC_BASE_SPEED + (CORNER_ENTRY_SPEED - ARC_BASE_SPEED) * align_factor

            if front_dist < 0.150:
                front_scale = clamp((front_dist - 0.060) / 0.090, 0.18, 1.0)
                fwd_arc *= front_scale

            outer_side = fr if turn_cmd > 0.0 else fl
            if outer_side < 0.060:
                side_scale = clamp((outer_side - 0.030) / 0.030, 0.20, 1.0)
                fwd_arc *= side_scale

            if front_dist < 0.050 or outer_side < 0.026:
                fwd_arc = 0.0

        self.command_speed = max(fwd_arc, 7.0 if not self.is_u_turn else 0.0)
        return wheels(fwd_arc, turn_cmd)

    # ========================================================
    # MODE A & C: SPEED RAMPING & SENSOR CAPS
    # ========================================================

    def _ramp_speed(self, target_speed, dt):
        target_speed = max(0.0, min(float(target_speed), WHEEL_LIMIT))
        if target_speed <= 0.0:
            self.command_speed = 0.0
        elif target_speed < self.command_speed:
            # Instant braking response when approaching corners or hazards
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
            speed = min(speed, 8.0)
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
        return max(CORNER_ENTRY_SPEED * 0.70, min(float(requested_speed), max_wheel_speed))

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
            self.yaw = 0.0
            spawn_cell = getattr(self.maze, "spawn_cell", (14, 0))
            self.path = plan_optimal_tsp_path(
                self.maze,
                self.dist_matrix,
                spawn_cell,
                Maze.EAST,
                self.pellets,
                ghost_cell=self.ghost_cell,
                ghost_prev_cell=self.ghost_prev_cell,
                ghost_vel=self.ghost_vel,
            )
            self.path_idx = 0
            self.last_verified_path_idx = -1
            if len(self.path) < 2:
                return 0.0, 0.0
            self.planned = True
            print(
                f"[0.00s] Initial Task 3A route planned ({len(self.path)} cells), "
                f"exit target={self.path[-1]}"
            )

        self.yaw = wrap(self.yaw + yaw_rate * dt)

        # ----------------------------------------------------
        # PHASE 2: NON-STOP SPAWN CHUTE SPRINT INTO (14, 0)
        # ----------------------------------------------------
        if not self.init_axle_done:
            self.run_dist += ds
            init_target = abs(SPAWN_X) + AXLE_BACK  # 0.183 m
            spawn_cell = getattr(self.maze, "spawn_cell", (14, 0))

            exp_tof = _expected_front_tof_when_axle_centered(
                self.maze, spawn_cell, Maze.EAST
            )
            rem = init_target - self.run_dist
            if exp_tof is not None and sl < 0.60 and sr < 0.60 and abs(sl - sr) < 0.025:
                tof_rem = front_avg - exp_tof
                if abs(tof_rem - rem) < 0.06:
                    rem = tof_rem

            first_step_east = (
                len(self.path) >= 2
                and self._heading_between(self.path[0], self.path[1]) == Maze.EAST
            )

            # Seamless handoff into cell (14, 0) without stopping if first step is East!
            if rem <= 0.006 or front_dist <= 0.078:
                self.init_axle_done = True
                self.run_dist = max(0.0, -rem) if first_step_east else 0.0
                self.prev_lat_err = 0.0
                self.filtered_lat_rate = 0.0
                if not first_step_east:
                    return 0.0, 0.0
            else:
                target_spd = FAST_CRUISE_SPEED if (first_step_east or rem > 0.04) else CORNER_ENTRY_SPEED
                target_spd = self._sensor_speed_cap(target_spd, front_dist, fl, fr)
                spd = self._ramp_speed(target_spd, dt)
                turn = self._compute_centering_turn(
                    spawn_cell, left_dist, right_dist, dt, yaw_rate
                )
                return wheels(spd, turn)

        if not self.path or self.path_idx >= len(self.path) - 1:
            return 0.0, 0.0

        curr_cell = self.path[self.path_idx]
        next_cell = self.path[self.path_idx + 1]
        is_exit_segment = not self.maze.in_bounds(next_cell)

        # ----------------------------------------------------
        # CELL-CENTER REPLANNING (Pellet Update or Ghost Threat)
        # ----------------------------------------------------
        if not self.cornering and self.run_dist < 0.032 and self.maze.in_bounds(curr_cell):
            replan_key = (curr_cell, self.ghost_cell, len(self.pellets))
            if self.pellet_update_pending:
                self._replan_from_cell(curr_cell, self.curr_heading, reason="pellet-collected")
                curr_cell = self.path[self.path_idx]
                next_cell = self.path[self.path_idx + 1]
                is_exit_segment = not self.maze.in_bounds(next_cell)
            elif replan_key != self.last_replan_key and self._upcoming_path_is_compromised():
                self._replan_from_cell(
                    curr_cell,
                    self.curr_heading,
                    extra_blocked={next_cell} if self.maze.in_bounds(next_cell) else None,
                    reason="ghost-intercept",
                )
                curr_cell = self.path[self.path_idx]
                next_cell = self.path[self.path_idx + 1]
                is_exit_segment = not self.maze.in_bounds(next_cell)

            if self.last_verified_path_idx != self.path_idx:
                self.last_verified_path_idx = self.path_idx
                if not self._verify_front_at_cell(
                    curr_cell, next_cell, self.curr_heading, sl, sr
                ):
                    return 0.0, 0.0
                curr_cell = self.path[self.path_idx]
                next_cell = self.path[self.path_idx + 1]
                is_exit_segment = not self.maze.in_bounds(next_cell)

        desired_h = self._heading_between(curr_cell, next_cell)

        # Ghost override has priority over normal cornering. The previous
        # order allowed a robot already in Mode B to keep arcing for one or
        # more frames after the next corridor became unsafe.
        ghost_replan_key = (curr_cell, self.ghost_cell, len(self.pellets))
        if (
            self._ghost is not None
            and ghost_replan_key != self.last_replan_key
            and self._upcoming_path_is_compromised()
        ):
            self.cornering = False
            self.prev_turn_err = None
            blocked_next = {next_cell} if self.maze.in_bounds(next_cell) else None
            if self._replan_from_cell(
                curr_cell,
                self.curr_heading,
                extra_blocked=blocked_next,
                reason="pre-corner-ghost-override",
            ):
                curr_cell = self.path[self.path_idx]
                next_cell = self.path[self.path_idx + 1]
                desired_h = self._heading_between(curr_cell, next_cell)
                is_exit_segment = not self.maze.in_bounds(next_cell)
            else:
                self.command_speed = 0.0
                return 0.0, 0.0

        # ----------------------------------------------------
        # MODE B: ACTIVE CONTINUOUS CORNERING EXECUTION
        # ----------------------------------------------------
        if self.cornering:
            return self._execute_continuous_corner(
                curr_cell, next_cell, fl, fr, sl, sr, front_dist, yaw_rate, ds, dt
            )

        if desired_h != self.curr_heading:
            self._start_continuous_corner(desired_h, fl, fr)
            return self._execute_continuous_corner(
                curr_cell, next_cell, fl, fr, sl, sr, front_dist, yaw_rate, 0.0, dt
            )

        # ----------------------------------------------------
        # MODE C: MID-CORRIDOR EMERGENCY GHOST EVASION
        # ----------------------------------------------------
        if self._ghost is not None and self.maze.in_bounds(next_cell):
            pred_next = predict_ghost_next_cell(
                self.maze, self.ghost_cell, self.ghost_prev_cell, self.ghost_vel
            )
            next_is_lethal = (
                next_cell == self.ghost_cell
                or next_cell == pred_next
                or self.maze_dist(next_cell, self.ghost_cell) <= 1
            )
            if next_is_lethal:
                if self.run_dist <= 0.090:
                    self.run_dist = 0.0
                    self._replan_from_cell(
                        curr_cell,
                        self.curr_heading,
                        extra_blocked={next_cell},
                        reason="corridor-abort",
                    )
                    return 0.0, 0.0
                else:
                    self.run_dist = max(0.0, self.run_dist + ds)
                    err_y = wrap(wrap(self.curr_heading * (math.pi / 2)) - self.yaw)
                    rev_turn = clamp(4.0 * err_y - 0.30 * yaw_rate, -2.0, 2.0)
                    return wheels(-CORNER_ENTRY_SPEED, rev_turn)

        # Ensure all 3 pellets are collected before exiting the maze
        if is_exit_segment and len(self.pellets) > 0:
            self._replan_from_cell(curr_cell, self.curr_heading, reason="pellet-recovery")
            return 0.0, 0.0

        # ----------------------------------------------------
        # MODE A: STRAIGHT-LINE ACCELERATION & LOOKAHEAD
        # ----------------------------------------------------
        self.run_dist += ds
        straight_cells_ahead = self._count_straight_run_ahead()

        # Forward ToF longitudinal grid-locking against known corridor end wall
        exp_tof_curr = (
            None
            if is_exit_segment
            else _expected_front_tof_when_axle_centered(
                self.maze, curr_cell, self.curr_heading
            )
        )
        if (
            exp_tof_curr is not None
            and exp_tof_curr < 1.75
            and sl < 1.85
            and sr < 1.85
            and abs(sl - sr) < 0.025
        ):
            tof_dist_from_curr = exp_tof_curr - front_avg
            if abs(tof_dist_from_curr - self.run_dist) < 0.065:
                self.run_dist = 0.50 * self.run_dist + 0.50 * tof_dist_from_curr

        # Real-time yaw refinement against flat perpendicular front walls
        if sl < 0.35 and sr < 0.35 and abs(sl - sr) < 0.020 and abs(yaw_rate) < 0.15:
            cardinal_yaw = wrap(self.curr_heading * (math.pi / 2))
            wall_yaw = wrap(cardinal_yaw + math.atan2(sl - sr, 0.068))
            diff_w = wrap(wall_yaw - self.yaw)
            if abs(diff_w) < 0.10:
                self.yaw = wrap(self.yaw + 0.15 * diff_w)

        # SUB-MODE A1: Multi-cell straightaway or exit sprint (Full 30.0 rad/s!)
        if straight_cells_ahead > 1 or is_exit_segment:
            if self.run_dist >= self.maze.pitch and not is_exit_segment:
                self.run_dist -= self.maze.pitch
                self.path_idx += 1
                curr_cell = self.path[self.path_idx]
                if self.maze.in_bounds(curr_cell):
                    if self.pellet_update_pending:
                        self._replan_from_cell(
                            curr_cell, self.curr_heading, reason="handoff-pellet"
                        )
                        curr_cell = self.path[self.path_idx]
                    elif self._upcoming_path_is_compromised():
                        nxt_c = (
                            self.path[self.path_idx + 1]
                            if self.path_idx + 1 < len(self.path)
                            else None
                        )
                        self._replan_from_cell(
                            curr_cell,
                            self.curr_heading,
                            extra_blocked={nxt_c} if (nxt_c and self.maze.in_bounds(nxt_c)) else None,
                            reason="handoff-ghost-evade",
                        )
                        curr_cell = self.path[self.path_idx]

            target_spd = FAST_CRUISE_SPEED
            if not is_exit_segment:
                target_spd = self._sensor_speed_cap(target_spd, front_dist, fl, fr)
            spd = self._ramp_speed(target_spd, dt)
            turn = self._compute_centering_turn(
                curr_cell, left_dist, right_dist, dt, yaw_rate
            )
            return wheels(spd, turn)

        # SUB-MODE A2 -> MODE B HANDOFF: Final cell before a 90-degree corner turn
        rem_to_corner = self.maze.pitch - self.run_dist
        has_front_wall = _has_wall(self.maze, next_cell, self.curr_heading)

        if has_front_wall and sl < 0.35 and sr < 0.35 and abs(sl - sr) < 0.025:
            tof_rem = front_avg - 0.077
            if abs(tof_rem - rem_to_corner) < 0.065:
                rem_to_corner = 0.25 * rem_to_corner + 0.75 * tof_rem

        # Check if there is an upcoming turn out of `next_cell`
        has_upcoming_turn = False
        upcoming_h = self.curr_heading
        if self.path_idx + 2 < len(self.path):
            after_cell = self.path[self.path_idx + 2]
            upcoming_h = self._heading_between(next_cell, after_cell)
            has_upcoming_turn = (upcoming_h != self.curr_heading)

        # Early turn-in trigger: start continuous cornering 5.0 cm before the corner
        # center (or when front_dist <= 0.128 m on a front-walled corner) so the bot
        # carves a smooth continuous curve without ever stopping!
        early_turn_dist = EARLY_TURN_DIST if has_upcoming_turn else 0.006
        front_wall_trigger = (
            has_front_wall
            and self.run_dist >= 0.12
            and front_dist <= (0.128 if has_upcoming_turn else 0.082)
        )

        if (
            rem_to_corner <= early_turn_dist
            or front_wall_trigger
            or (self.run_dist >= 0.14 and front_dist <= 0.082)
        ):
            self.path_idx += 1
            self.run_dist = 0.0
            self.prev_lat_err = 0.0
            self.filtered_lat_rate = 0.0
            if has_upcoming_turn:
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
            return 0.0, 0.0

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
    maze_id = getattr(maze_3a, "MAZE_ID", "official")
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
    client.subscribe(TOPIC_RESULT)
    client.subscribe(TOPIC_SENSORS)

    print("connected; waiting for the simulator", flush=True)
    client.loop_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass

