"""
# ============================================================
# e-Yantra Robotics Competition (eYRC 2026-27)
# Theme:            PacBot (PB)
# Task Name:        Task 2B - Pellet Collection
# Team ID:          6709
# Author Name:      Ashwin Govindaraj
# Team Members:     Ashwin Govindaraj, Saranga Prajin, Dharaneesh K C, Pooja N Prashob
# Filename:         task_2b_boilerplate.py
# Description:      Turn-aware A* pellet ordering with sensor-confirmed cell checks,
#                   dynamic replanning, corridor centering, ToF safety checks,
#                   and ghost-trajectory-aware route gating.
# ============================================================
"""
import heapq
import itertools
import json
import math

import paho.mqtt.client as mqtt

import maze_2b
from maze_2b import Maze

MQTT_HOST = "localhost"
MQTT_PORT = 1883
TOPIC_SENSORS = "pacbot/sensors"      # simulator publishes, this file subscribes
TOPIC_PELLETS = "pacbot/pellets"      # simulator publishes, this file subscribes
TOPIC_GHOST = "pacbot/ghost"          # simulator publishes, this file subscribes
TOPIC_RESULT = "pacbot/result"        # simulator publishes, this file subscribes
TOPIC_WHEEL_VEL = "pacbot/wheel_vel"  # this file publishes, simulator subscribes

WHEEL_RADIUS = 0.017  # m
HALF_TRACK = 0.039    # m, wheel centre to centreline
WHEEL_LIMIT = 30.0    # rad/s, the simulator clamps to this
TICKS_PER_REV = 360   # encoder counts per wheel revolution
TICK_RAD = 2.0 * math.pi / TICKS_PER_REV   # radians of wheel turn per tick

AXLE_BACK = 0.033     # m, wheel axle behind chassis centre
SPAWN_X = -0.150      # m, initial chassis centre x outside west border of (14, 0)
NO_HIT = 2.0          # m, max ToF range

# Use the simulator maximum for nominal straight and point-turn motion. The
# existing braking and ToF safety caps may command lower speeds near cell
# centers, walls, or hazards.
STRAIGHT_WHEEL_SPEED = WHEEL_LIMIT
TURN_WHEEL_SPEED = WHEEL_LIMIT
FAST_CRUISE_SPEED = STRAIGHT_WHEEL_SPEED
CRUISE_SPEED = STRAIGHT_WHEEL_SPEED
APPROACH_SPEED = 22.0
CREEP_SPEED = 14.0
TURN_MAX_SPEED = TURN_WHEEL_SPEED
TURN_MIN_SPEED = 2.5
BRAKE_DECEL = 6.5          # m/s^2 stop-profile assumption, time-trial tuning
FRONT_SLOW_DIST = 0.30
FRONT_APPROACH_DIST = 0.20
FRONT_EMERGENCY_DIST = 0.135
SIDE_DANGER_DIST = 0.067

SIDE_WALL_THRESHOLD = 0.150


def _mqtt_client():
    try:
        return mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    except AttributeError:
        return mqtt.Client()


def wheels(forward, turn):
    """Differential drive mixer: +turn steers LEFT (counter-clockwise)."""
    return forward - turn, forward + turn


def wrap(a):
    """Fold an angle into (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


# ============================================================== maze & planning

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
    return None  # Open out of the exit


def _turn_cost(d1, d2):
    """Estimate a point-turn in equivalent straight-cell travel time."""
    diff = abs(d1 - d2) % 4
    if diff == 3:
        diff = 1
    if diff == 0:
        return 0.0

    # A quarter point turn rotates the chassis through pi/2 at an angular
    # rate of wheel_radius * wheel_speed / half_track. Express that time in
    # units of one straight cell so A* minimizes driving time, not just cells.
    straight_speed = WHEEL_RADIUS * min(FAST_CRUISE_SPEED, WHEEL_LIMIT)
    turn_speed = min(TURN_MAX_SPEED, WHEEL_LIMIT)
    if straight_speed <= 0.0 or turn_speed <= 0.0:
        return float(diff)
    straight_cell_time = 0.22 / straight_speed
    quarter_turn_time = (math.pi * HALF_TRACK) / (2.0 * WHEEL_RADIUS * turn_speed)
    return diff * (quarter_turn_time / straight_cell_time)


def _astar_state(maze, start_cell, start_dir, goal_cell, avoid_cells=None, blocked_cells=None):
    """Shortest-cell State-Space A*: turns and hazards are secondary costs."""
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
            if blocked_cells and nxt in blocked_cells:
                continue
            # Ghost risk remains a route cost, but should not force a large
            # static detour; live sensor-frame checks remain the hard safeguard.
            extra = 0.001 if (avoid_cells and nxt in avoid_cells and nxt != goal_cell) else 0.0
            ng = g + 1.0 + _turn_cost(curr_d, next_d) + extra
            nstate = (nxt, next_d)
            if nstate not in best_g or ng < best_g[nstate]:
                heapq.heappush(open_heap, (ng + h(nxt), ng, nxt, next_d, path + [nxt]))

    return [], start_dir, float("inf")


def plan_optimal_tsp_path(
    maze, start_cell, start_heading, pellets, ghost_cells, guarded_pellet, blocked_cells=None
):
    """Evaluate all 6 pellet orders and return the optimal cell-by-cell path."""
    exit_cell = maze.exit_cell
    best_cost = float("inf")
    best_path = None

    danger_zone = set(ghost_cells)
    for gc in list(ghost_cells):
        for _, nb in maze.neighbours(gc):
            danger_zone.add(nb)

    perms = list(itertools.permutations(pellets)) if pellets else [()]
    for perm in perms:
        curr_c = start_cell
        curr_h = start_heading
        total_cost = 0.0
        combined = [start_cell]
        valid = True

        for idx_p, p in enumerate(perm):
            # Ghost risk is a secondary route cost for every leg, not just
            # approach to one designated pellet. The hard shortest-cell cost
            # remains primary unless a live ghost conflict requires detouring.
            avoid = danger_zone
            seg, curr_h, cost = _astar_state(
                maze, curr_c, curr_h, p, avoid_cells=avoid, blocked_cells=blocked_cells
            )
            if not seg:
                seg, curr_h, cost = _astar_state(
                    maze, curr_c, curr_h, p, avoid_cells=None, blocked_cells=blocked_cells
                )
            if not seg:
                valid = False
                break

            total_cost += cost
            combined.extend(seg[1:])
            curr_c = p

        if not valid:
            continue

        seg, curr_h, cost = _astar_state(
            maze, curr_c, curr_h, exit_cell, avoid_cells=danger_zone, blocked_cells=blocked_cells
        )
        if not seg:
            seg, curr_h, cost = _astar_state(
                maze, curr_c, curr_h, exit_cell, avoid_cells=None, blocked_cells=blocked_cells
            )
        if not seg:
            continue

        total_cost += cost + _turn_cost(curr_h, Maze.EAST)
        combined.extend(seg[1:])

        if total_cost < best_cost:
            best_cost = total_cost
            best_path = combined

    if not best_path:
        return []

    er, ec = exit_cell
    best_path.append((er, ec + 1))
    best_path.append((er, ec + 2))
    return best_path


# ================================================================ controller

class Controller:
    def __init__(self, maze):
        self.maze = maze
        self.pellets = []
        self.have_pellets = False
        self.elapsed = 0.0
        self._ghost = None
        self.prev_ticks = None

        # Ghost loop & velocity profiling
        self.observe_done = False
        self.ghost_cells = set()
        self.ghost_cycle = []
        self.ghost_transitions = []
        self.ghost_last_cell = None
        self.ghost_prev_cell = None
        self.ghost_vel = (0.0, 0.0)
        self.ghost_last_xy = None
        self.ghost_cell_dt = 0.75
        self.guarded_pellet = None
        self.last_ghost_replan_signature = None

        # Auto-calibrated single-wall center distance
        self.target_side_dist = 0.100

        # Cell-stream navigation state
        self.path = []
        self.path_idx = 0
        self.init_axle_done = False
        self.curr_heading = Maze.EAST
        self.yaw = 0.0
        self.run_dist = 0.0
        self.pause_timer = 0.0
        self.wait_timer = 0.0
        self.prev_lat_err = 0.0
        self.filtered_lat_rate = 0.0
        self.pellet_update_pending = False
        self.last_verified_path_idx = -1

        # Active turn state (locked direction prevents +/- pi oscillation)
        self.turning = False
        self.turn_target_h = Maze.EAST
        self.turn_dir = 0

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
        gx, gy = float(g["x"]), float(g["y"])
        if cell != self.ghost_last_cell:
            self.last_ghost_replan_signature = None
        if self.ghost_last_xy is not None:
            self.ghost_vel = (gx - self.ghost_last_xy[0], gy - self.ghost_last_xy[1])
        self.ghost_last_xy = (gx, gy)

        self.ghost_cells.add(cell)
        if cell != self.ghost_last_cell:
            if self.ghost_last_cell is not None:
                self.ghost_prev_cell = self.ghost_last_cell
                self.ghost_transitions.append((self.ghost_prev_cell, cell, self.elapsed))

                if len(self.ghost_transitions) >= 2:
                    t0 = self.ghost_transitions[0][2]
                    t1 = self.ghost_transitions[-1][2]
                    steps = len(self.ghost_transitions) - 1
                    if steps > 0 and t1 > t0:
                        self.ghost_cell_dt = clamp((t1 - t0) / steps, 0.30, 2.0)

                if not self.ghost_cycle and len(self.ghost_transitions) >= 4:
                    target_edge = (self.ghost_prev_cell, cell)
                    for idx in range(len(self.ghost_transitions) - 2):
                        e_prev, e_curr, _ = self.ghost_transitions[idx]
                        if (e_prev, e_curr) == target_edge:
                            self.ghost_cycle = [
                                tr[1] for tr in self.ghost_transitions[idx:-1]
                            ]
                            break
            self.ghost_last_cell = cell

    def _identify_guarded_pellet(self):
        if not self.pellets:
            return None
        reference_cells = (
            set(self.ghost_cycle)
            if self.ghost_cycle
            else self._active_ghost_cells(lookahead=4)
        )
        if not reference_cells:
            reference_cells = set(self.ghost_cells)
        if not reference_cells:
            return None
        best_p = None
        best_d = float("inf")
        for p in self.pellets:
            d = min(abs(p[0] - gc[0]) + abs(p[1] - gc[1]) for gc in reference_cells)
            if d < best_d:
                best_d = d
                best_p = p
        return best_p

    def _heading_between(self, c1, c2):
        dr, dc = c2[0] - c1[0], c2[1] - c1[1]
        for d in range(4):
            if Maze.DELTA[d] == (dr, dc):
                return d
        return self.curr_heading

    def _active_ghost_cells(self, lookahead=2):
        """Return the ghost's live cell and a few near-future cycle cells."""
        if self._ghost is None:
            return set()
        cell = (int(self._ghost["row"]), int(self._ghost["col"]))
        active = {cell}
        if self.ghost_cycle and cell in self.ghost_cycle:
            idx = self.ghost_cycle.index(cell)
            if self.ghost_prev_cell is not None:
                for k in range(len(self.ghost_cycle)):
                    if (
                        self.ghost_cycle[k] == cell
                        and self.ghost_cycle[(k - 1) % len(self.ghost_cycle)] == self.ghost_prev_cell
                    ):
                        idx = k
                        break
            for step in range(1, min(lookahead, len(self.ghost_cycle) - 1) + 1):
                active.add(self.ghost_cycle[(idx + step) % len(self.ghost_cycle)])
        else:
            # Until a repeatable patrol cycle is observed, the ghost may turn
            # at the next junction. Treat each connected adjacent cell as a
            # possible next position.
            active.update(nb for _, nb in self.maze.neighbours(cell))
        return active

    def _ghost_buffer_cells(self, lookahead=2):
        """Return live/predicted ghost cells that must not be entered."""
        active = self._active_ghost_cells(lookahead)
        # Avoid an extra neighbor dilation: it caused PacBot to wait at safe
        # corridor entrances even when the ghost could not occupy next_cell.
        return active

    def _reroute_around_live_ghost(self, cell, heading, blocked_next=None):
        """Try one shortest safe detour for the current ghost position."""
        if self._ghost is None:
            return False
        active = self._active_ghost_cells(lookahead=1)
        buffer_signature = self._ghost_buffer_cells(lookahead=1)
        g_cell = (int(self._ghost["row"]), int(self._ghost["col"]))
        # Hard-block the currently occupied cell and the immediate step that
        # triggered this replan. Predicted future cells and the adjacent buffer
        # remain high-cost hazards; blocking an entire patrol loop can make the
        # exit unreachable and trap PacBot.
        path_blocked = {g_cell}
        if blocked_next is not None and self.maze.in_bounds(blocked_next):
            path_blocked.add(blocked_next)
        signature = (g_cell, tuple(sorted(buffer_signature)))
        if signature == self.last_ghost_replan_signature:
            return False
        self.last_ghost_replan_signature = signature
        route = plan_optimal_tsp_path(
            self.maze,
            cell,
            heading,
            self.pellets,
            self._active_ghost_cells(lookahead=1),
            self.guarded_pellet,
            blocked_cells=path_blocked,
        )
        if not route or len(route) < 2 or route[1] == blocked_next:
            return False
        self.path = route
        self.path_idx = 0
        self.curr_heading = heading
        self.run_dist = 0.0
        self.prev_lat_err = 0.0
        self.filtered_lat_rate = 0.0
        self.last_verified_path_idx = -1
        self.wait_timer = 0.0
        self.pause_timer = 0.05
        print(
            f"[{self.elapsed:6.2f}s] Ghost at {g_cell}; rerouted from {cell} "
            f"around live danger zone ({len(route)} cells)"
        )
        return True

    def _needs_gatekeeper_wait(self, idx):
        if self._ghost is None or idx + 1 >= len(self.path):
            return False
        curr_c = self.path[idx]
        next_c = self.path[idx + 1]
        danger_buffer = self._ghost_buffer_cells(lookahead=1)
        return curr_c not in danger_buffer and next_c in danger_buffer

    def _get_danger_segment(self, idx):
        seg = []
        j = idx + 1
        active = self._active_ghost_cells(lookahead=1)
        while j < len(self.path) and self.maze.in_bounds(self.path[j]):
            c = self.path[j]
            near_ghost = (c in active) or any(
                abs(c[0] - gc[0]) + abs(c[1] - gc[1]) <= 1 for gc in active
            )
            if near_ghost:
                seg.append(c)
                j += 1
            else:
                break
        return seg

    def _is_safe_to_enter_ghost_zone(self, danger_segment):
        """Spatio-temporal trajectory check before dashing into the ghost zone."""
        if self._ghost is None or not danger_segment:
            return True

        g_cell = (int(self._ghost["row"]), int(self._ghost["col"]))
        entry_cell = danger_segment[0]
        dist_to_entry = abs(g_cell[0] - entry_cell[0]) + abs(g_cell[1] - entry_cell[1])

        if dist_to_entry <= 1:
            return False

        ex, ey = self.maze.cell_center(entry_cell)
        gx, gy = float(self._ghost["x"]), float(self._ghost["y"])
        vx, vy = self.ghost_vel
        moving_away_from_entry = ((gx - ex) * vx + (gy - ey) * vy) > 0.0001

        if self.ghost_cycle and g_cell in self.ghost_cycle:
            L = len(self.ghost_cycle)
            g_idx = self.ghost_cycle.index(g_cell)
            if self.ghost_prev_cell is not None:
                for k in range(L):
                    if (
                        self.ghost_cycle[k] == g_cell
                        and self.ghost_cycle[(k - 1) % L] == self.ghost_prev_cell
                    ):
                        g_idx = k
                        break

            t_cum = 0.0
            prev_h = self.curr_heading
            prev_c = self.path[self.path_idx]
            robot_cell_time = self.maze.pitch / max(0.05, WHEEL_RADIUS * FAST_CRUISE_SPEED)
            robot_quarter_turn = (math.pi * HALF_TRACK) / (
                2.0 * WHEEL_RADIUS * TURN_MAX_SPEED
            )
            for r_cell in danger_segment:
                step_h = self._heading_between(prev_c, r_cell)
                if step_h != prev_h:
                    turn_steps = abs(step_h - prev_h) % 4
                    if turn_steps == 3:
                        turn_steps = 1
                    t_cum += turn_steps * robot_quarter_turn
                t_cum += robot_cell_time
                prev_h = step_h
                prev_c = r_cell

                for dt_off in (-0.30, 0.0, 0.30):
                    t_chk = max(0.0, t_cum + dt_off)
                    g_steps = int(round(t_chk / max(0.35, self.ghost_cell_dt)))
                    pred_g = self.ghost_cycle[(g_idx + g_steps) % L]
                    if abs(pred_g[0] - r_cell[0]) + abs(pred_g[1] - r_cell[1]) <= 1:
                        return False
            return True

        if g_cell not in set(danger_segment):
            return moving_away_from_entry or dist_to_entry >= 3

        return dist_to_entry >= 2 and moving_away_from_entry

    def _count_straight_run_ahead(self):
        """Count how many cells ahead from `self.path_idx` continue straight
        along `self.curr_heading` before requiring a turn or a ghost gatekeeper stop."""
        count = 0
        idx = self.path_idx
        while idx < len(self.path) - 1:
            next_h = self._heading_between(self.path[idx], self.path[idx + 1])
            if next_h != self.curr_heading:
                break
            count += 1
            idx += 1
            if self._needs_gatekeeper_wait(idx):
                break
            if idx < len(self.path) - 1:
                after_h = self._heading_between(self.path[idx], self.path[idx + 1])
                if after_h != self.curr_heading:
                    break
        return count

    def on_pellets(self, msg):
        """Called whenever the remaining-pellet list arrives or changes."""
        new_pellets = [tuple(c) for c in msg.get("pellets", [])]
        changed = new_pellets != self.pellets
        self.pellets = new_pellets
        self.have_pellets = True
        if changed and self.observe_done and self.init_axle_done:
            # Re-optimize at the next cell center, not midway through an edge.
            self.pellet_update_pending = True
        print(f"pellets remaining: {self.pellets}")

    def _replan_from_cell(self, cell, heading, blocked_cells=None, reason="update"):
        """Rebuild the remaining-pellet route from a sensor-confirmed cell."""
        self.guarded_pellet = self._identify_guarded_pellet()
        route = plan_optimal_tsp_path(
            self.maze,
            cell,
            heading,
            self.pellets,
            self._active_ghost_cells(lookahead=1),
            self.guarded_pellet,
            blocked_cells=blocked_cells,
        )
        self.pellet_update_pending = False
        self.turning = False
        self.wait_timer = 0.0
        self.run_dist = 0.0
        self.path_idx = 0
        self.last_verified_path_idx = 0
        self.prev_lat_err = 0.0
        self.filtered_lat_rate = 0.0
        if not route:
            self.path = []
            print(f"[{self.elapsed:6.2f}s] Replan failed from {cell}; holding position")
            return False
        self.path = route
        self.curr_heading = heading
        self.pause_timer = 0.08
        print(
            f"[{self.elapsed:6.2f}s] Replanned from {cell}, heading={heading}, "
            f"reason={reason}, remaining={len(self.pellets)}, route={len(route)} cells"
        )
        return True

    def _verify_front_at_cell(self, cell, next_cell, heading, sl, sr):
        """Use paired forward ToF readings to reject a route blocked by an obstacle."""
        # Do not classify a single noisy/oblique ToF return as an obstacle.
        if sl >= 1.85 or sr >= 1.85 or abs(sl - sr) > 0.06:
            return True
        expected = _expected_front_tof_when_axle_centered(self.maze, cell, heading)
        measured = 0.5 * (sl + sr)
        unexpected_close = (
            measured < 0.18 if expected is None else measured < expected - 0.14
        )
        if not unexpected_close:
            return True
        blocked = {next_cell} if self.maze.in_bounds(next_cell) else None
        print(
            f"[{self.elapsed:6.2f}s] Sensor/map mismatch at {cell}: "
            f"front={measured:.3f}m, map={expected}, blocking={next_cell}"
        )
        self._replan_from_cell(cell, heading, blocked_cells=blocked, reason="front-ToF")
        return False

    def _compute_centering_turn(self, cell, left_dist, right_dist, dt, yaw_rate):
        """Map-aware corridor centering fused with circular gyro heading lock."""
        fl = NO_HIT if left_dist <= 0.0 else float(left_dist)
        fr = NO_HIT if right_dist <= 0.0 else float(right_dist)

        target_yaw = wrap(self.curr_heading * (math.pi / 2))
        err_yaw = wrap(target_yaw - self.yaw)

        sensor_advance = self.run_dist + 0.069
        if not self.init_axle_done:
            has_left_wall = fl < SIDE_WALL_THRESHOLD
            has_right_wall = fr < SIDE_WALL_THRESHOLD
            in_doorway_seam = False
        else:
            cells_ahead = int(math.floor((sensor_advance + 0.11) / self.maze.pitch))
            dr, dc = Maze.DELTA[self.curr_heading]
            s_cell = (cell[0] + dr * cells_ahead, cell[1] + dc * cells_ahead)
            pos_in_cell = (sensor_advance + 0.11) - (cells_ahead * self.maze.pitch)
            in_doorway_seam = (pos_in_cell < 0.035) or (pos_in_cell > (self.maze.pitch - 0.035))

            left_h = (self.curr_heading + 1) % 4
            right_h = (self.curr_heading + 3) % 4
            has_left_wall = _has_wall(self.maze, s_cell, left_h)
            has_right_wall = _has_wall(self.maze, s_cell, right_h)

        lat_err = 0.0
        if not in_doorway_seam and abs(err_yaw) < 0.18:
            if has_left_wall and has_right_wall and fl < SIDE_WALL_THRESHOLD and fr < SIDE_WALL_THRESHOLD:
                lat_err = fl - fr
                if abs(err_yaw) < 0.05:
                    meas_half = 0.5 * (fl + fr) * math.cos(err_yaw)
                    if 0.065 <= meas_half <= 0.115:
                        self.target_side_dist = 0.90 * self.target_side_dist + 0.10 * meas_half
            elif has_left_wall and fl < SIDE_WALL_THRESHOLD:
                lat_err = 1.8 * (fl * math.cos(err_yaw) - self.target_side_dist)
            elif has_right_wall and fr < SIDE_WALL_THRESHOLD:
                lat_err = 1.8 * (self.target_side_dist - fr * math.cos(err_yaw))

        d_lat = (lat_err - self.prev_lat_err) / dt if dt > 0 else 0.0
        alpha = clamp(dt / (0.08 + dt), 0.0, 1.0) if dt > 0 else 0.0
        self.filtered_lat_rate += alpha * (d_lat - self.filtered_lat_rate)
        self.prev_lat_err = lat_err

        # Stronger lateral correction counters drift at the high straight speed;
        # the filtered derivative damps oscillation from noisy ToF readings.
        lat_yaw_corr = clamp(
            4.5 * lat_err + 0.060 * self.filtered_lat_rate, -0.24, 0.24
        )
        total_yaw_err = wrap((target_yaw + lat_yaw_corr) - self.yaw)

        turn_cmd = clamp(7.5 * total_yaw_err - 0.42 * yaw_rate, -3.8, 3.8)
        return turn_cmd

    def _sensor_speed_cap(self, requested_speed, front_dist, left_dist, right_dist):
        """Cap forward wheel speed from the current front and side ToF values."""
        speed = min(float(requested_speed), WHEEL_LIMIT)
        if front_dist < FRONT_SLOW_DIST:
            speed = min(speed, CRUISE_SPEED)
        if front_dist < FRONT_APPROACH_DIST:
            speed = min(speed, APPROACH_SPEED + 2.0)
        if front_dist < FRONT_EMERGENCY_DIST:
            speed = min(speed, CREEP_SPEED)
        valid_sides = [d for d in (left_dist, right_dist) if 0.015 < d < NO_HIT]
        if valid_sides and min(valid_sides) < SIDE_DANGER_DIST:
            speed = min(speed, CREEP_SPEED)
        return max(0.0, speed)

    def _braking_speed(self, requested_speed, remaining_distance):
        """Decelerate according to stopping distance before a cell-center turn."""
        remaining = max(0.0, float(remaining_distance))
        max_linear_speed = math.sqrt(2.0 * BRAKE_DECEL * remaining)
        max_wheel_speed = max_linear_speed / WHEEL_RADIUS
        return max(0.0, min(float(requested_speed), max_wheel_speed))

    def _start_turn(self, target_h, fl, fr):
        """Initialize a point turn and lock its rotation direction."""
        self.turning = True
        self.turn_target_h = target_h
        diff = (target_h - self.curr_heading) % 4
        if diff == 1:
            self.turn_dir = 1   # 90 deg Left (CCW)
        elif diff == 3:
            self.turn_dir = -1  # 90 deg Right (CW)
        else:
            self.turn_dir = 1 if fl >= fr else -1

    def decide(self, s):
        """One sensor frame in, one wheel command out."""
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

        tl, tr = s["ticks_l"], s["ticks_r"]
        if self.prev_ticks is None or dt <= 0:
            ds = 0.0
        else:
            dl, dr = tl - self.prev_ticks[0], tr - self.prev_ticks[1]
            ds = WHEEL_RADIUS * ((dl + dr) / 2.0) * TICK_RAD
        self.prev_ticks = (tl, tr)

        if not self.observe_done and fl < 0.14 and fr < 0.14:
            self.target_side_dist = 0.5 * (fl + fr)

        if not self.have_pellets:
            return 0.0, 0.0

        # ------------------------------------------------------------------
        # PHASE 1: PRE-MOVE GHOST LOOP PROFILING & TSP PLANNING (0.0s Clock Cost)
        # ------------------------------------------------------------------
        if not self.observe_done:
            has_loop = len(self.ghost_cycle) >= 2
            enough_cells = len(self.ghost_cells) >= 3 and self.elapsed >= 2.0
            ghost_stationary = self.elapsed >= 1.0 and len(self.ghost_cells) <= 1
            timeout = self.elapsed >= 1.5

            if not (has_loop or enough_cells or ghost_stationary or timeout):
                return 0.0, 0.0

            self.observe_done = True
            self.yaw = 0.0
            self.guarded_pellet = self._identify_guarded_pellet()
            self.path = plan_optimal_tsp_path(
                self.maze,
                self.maze.spawn_cell,
                Maze.EAST,
                self.pellets,
                self._active_ghost_cells(lookahead=1),
                self.guarded_pellet,
            )
            self.path_idx = 0
            self.last_verified_path_idx = -1
            print(
                f"[{self.elapsed:6.2f}s] Ghost cells={len(self.ghost_cells)}, "
                f"cycle={len(self.ghost_cycle)}, guarded={self.guarded_pellet}, "
                f"side_cal={self.target_side_dist:.3f}m"
            )
            print(f"[{self.elapsed:6.2f}s] Planned {len(self.path)} cells")
            return 0.0, 0.0

        self.yaw = wrap(self.yaw + yaw_rate * dt)

        # ------------------------------------------------------------------
        # BRIEF SETTLE PAUSE (With Circular-Safe Wall Yaw Refinement)
        # ------------------------------------------------------------------
        if self.pause_timer > 0.0:
            self.pause_timer -= dt
            if (
                abs(yaw_rate) < 0.03
                and sl < 0.16
                and sr < 0.16
                and abs(sl - sr) < 0.018
            ):
                cardinal_yaw = wrap(self.curr_heading * (math.pi / 2))
                wall_yaw = wrap(cardinal_yaw + math.atan2(sl - sr, 0.068))
                diff_wall = wrap(wall_yaw - self.yaw)
                if abs(wrap(wall_yaw - cardinal_yaw)) < 0.12 and abs(diff_wall) < 0.15:
                    self.yaw = wrap(self.yaw + 0.30 * diff_wall)
            return 0.0, 0.0

        # ------------------------------------------------------------------
        # PHASE 2: SPAWN CHUTE ENTRY INTO CELL (14, 0)
        # ------------------------------------------------------------------
        if not self.init_axle_done:
            self.run_dist += ds
            init_target = abs(SPAWN_X) + AXLE_BACK  # 0.183 m

            exp_tof = _expected_front_tof_when_axle_centered(
                self.maze, self.maze.spawn_cell, Maze.EAST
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

            if rem <= 0.004 or front_dist <= 0.077:
                self.init_axle_done = True
                self.run_dist = 0.0
                self.prev_lat_err = 0.0
                self.filtered_lat_rate = 0.0
                if not first_step_east:
                    self.pause_timer = 0.02
                    return 0.0, 0.0
            else:
                spd = CRUISE_SPEED if (first_step_east or rem > 0.05) else APPROACH_SPEED
                spd = self._sensor_speed_cap(spd, front_dist, fl, fr)
                turn = self._compute_centering_turn(
                    self.maze.spawn_cell, left_dist, right_dist, dt, yaw_rate
                )
                return wheels(spd, turn)

        if not self.path or self.path_idx >= len(self.path) - 1:
            return 0.0, 0.0

        curr_cell = self.path[self.path_idx]
        next_cell = self.path[self.path_idx + 1]

        # Re-optimize after a pellet event only when the robot is at a cell
        # center; the route is a guide, while forward ToF validates the next edge.
        if self.pellet_update_pending and self.run_dist < 0.025:
            self._replan_from_cell(curr_cell, self.curr_heading, reason="pellet-update")
            return 0.0, 0.0

        if self.run_dist < 0.025 and self.last_verified_path_idx != self.path_idx:
            self.last_verified_path_idx = self.path_idx
            if not self._verify_front_at_cell(
                curr_cell, next_cell, self.curr_heading, sl, sr
            ):
                return 0.0, 0.0

        desired_h = self._heading_between(curr_cell, next_cell)

        # Do not rotate in place toward a route segment that is currently in
        # the ghost safety envelope. The old check ran only after turning,
        # which could leave PacBot exposed while stationary at a junction.
        if self._ghost is not None and self.maze.in_bounds(next_cell):
            ghost_zone = self._ghost_buffer_cells(lookahead=1)
            if next_cell in ghost_zone:
                danger_seg = self._get_danger_segment(self.path_idx)
                if not self._is_safe_to_enter_ghost_zone(danger_seg):
                    self._reroute_around_live_ghost(
                        curr_cell, self.curr_heading, blocked_next=next_cell
                    )
                    return 0.0, 0.0

        # ------------------------------------------------------------------
        # ACTIVE POINT TURN IN PLACE (Locked Direction + Fast Finish)
        # ------------------------------------------------------------------
        if self.turning:
            target_yaw = wrap(self.turn_target_h * (math.pi / 2))
            err_yaw = wrap(target_yaw - self.yaw)

            if abs(err_yaw) < 0.45:
                if abs(err_yaw) < 0.016:
                    self.turning = False
                    self.curr_heading = self.turn_target_h
                    self.run_dist = 0.0
                    self.prev_lat_err = 0.0
                    self.filtered_lat_rate = 0.0
                    self.last_verified_path_idx = -1
                    self.pause_timer = 0.02
                    return 0.0, 0.0
                w_mag = clamp(
                    20.0 * abs(err_yaw) - 0.65 * abs(yaw_rate),
                    TURN_MIN_SPEED,
                    TURN_MAX_SPEED,
                )
                turn = w_mag if err_yaw > 0.0 else -w_mag
                return wheels(0.0, turn)
            else:
                w_mag = clamp(20.0 * abs(err_yaw), TURN_MIN_SPEED, TURN_MAX_SPEED)
                return wheels(0.0, self.turn_dir * w_mag)

        if desired_h != self.curr_heading:
            self._start_turn(desired_h, fl, fr)
            return 0.0, 0.0

        # ------------------------------------------------------------------
        # GHOST GATEKEEPER WAIT (Already Aligned Facing the Loop Entrance)
        # ------------------------------------------------------------------
        if self.run_dist < 0.02 and self._needs_gatekeeper_wait(self.path_idx):
            danger_seg = self._get_danger_segment(self.path_idx)
            if not self._is_safe_to_enter_ghost_zone(danger_seg):
                # Do not repeatedly reset an expired wait and trap the bot at
                # the same boundary. Replan once per ghost position; if no safe
                # detour exists, hold here until the live ghost moves.
                self._reroute_around_live_ghost(
                    curr_cell, self.curr_heading, blocked_next=next_cell
                )
                self.wait_timer += dt
                return 0.0, 0.0
            self.wait_timer = 0.0

        # ------------------------------------------------------------------
        # DYNAMIC GHOST COLLISION AVOIDANCE
        # ------------------------------------------------------------------
        if self._ghost is not None and self.maze.in_bounds(next_cell):
            active_ghost = self._ghost_buffer_cells(lookahead=1)
            def ghost_will_occupy(cell):
                return cell is not None and cell in active_ghost

            if ghost_will_occupy(next_cell):
                if self.run_dist > 0.025:
                    # Retreat along the already-traversed edge to a known cell
                    # center before replanning; do not stop midway in the zone.
                    self.run_dist = max(0.0, self.run_dist + ds)
                    if self.run_dist > 0.025:
                        return wheels(-APPROACH_SPEED, 0.0)
                    self.run_dist = 0.0
                if self._reroute_around_live_ghost(
                    curr_cell, self.curr_heading, blocked_next=next_cell
                ):
                    return 0.0, 0.0
                return 0.0, 0.0

        # ------------------------------------------------------------------
        # RECOVERY CHECK BEFORE EXITING: Ensure all 3 pellets were collected
        # ------------------------------------------------------------------
        if not self.maze.in_bounds(next_cell) and len(self.pellets) > 0:
            self._replan_from_cell(curr_cell, self.curr_heading, reason="pellet-recovery")
            return 0.0, 0.0

        # ------------------------------------------------------------------
        # LOOKAHEAD CELL-STREAM STRAIGHT DRIVING (Proven 0-Collision Engine)
        # ------------------------------------------------------------------
        self.run_dist += ds
        straight_cells_ahead = self._count_straight_run_ahead()
        is_exit_segment = not self.maze.in_bounds(next_cell)

        # Continuous Forward ToF longitudinal grid-locking against the known corridor end wall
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
                self.run_dist = 0.65 * self.run_dist + 0.35 * tof_dist_from_curr

        # Refine yaw while cruising straight toward a flat perpendicular wall
        if sl < 0.35 and sr < 0.35 and abs(sl - sr) < 0.020 and abs(yaw_rate) < 0.15:
            cardinal_yaw = wrap(self.curr_heading * (math.pi / 2))
            wall_yaw = wrap(cardinal_yaw + math.atan2(sl - sr, 0.068))
            diff_w = wrap(wall_yaw - self.yaw)
            if abs(diff_w) < 0.10:
                self.yaw = wrap(self.yaw + 0.08 * diff_w)

        # CASE A: More straight cells follow `next_cell` -> Cruise smoothly through `next_cell`
        if straight_cells_ahead > 1 or is_exit_segment:
            # Fail closed on an obstacle that appears between cell-center checks.
            # A mapped long straight must not have a wall this close in front.
            if front_dist <= 0.090:
                return 0.0, 0.0
            if self.run_dist >= self.maze.pitch:
                self.run_dist -= self.maze.pitch
                self.path_idx += 1
            total_rem = straight_cells_ahead * self.maze.pitch - self.run_dist
            spd = FAST_CRUISE_SPEED if total_rem > 0.30 else CRUISE_SPEED
            spd = self._sensor_speed_cap(spd, front_dist, fl, fr)
            turn = self._compute_centering_turn(
                curr_cell, left_dist, right_dist, dt, yaw_rate
            )
            return wheels(spd, turn)

        # CASE B: `next_cell` is the end of this straight segment (turn or gatekeeper stop)
        rem_to_stop = self.maze.pitch - self.run_dist
        has_front_wall = _has_wall(self.maze, next_cell, self.curr_heading)
        front_wall_stop = has_front_wall and rem_to_stop < 0.11 and front_dist <= 0.090

        if front_dist <= 0.090 and not front_wall_stop and not is_exit_segment:
            # Unknown close return: stop rather than treating it as a cell arrival.
            return 0.0, 0.0

        if rem_to_stop <= 0.004 or front_wall_stop or (is_exit_segment and front_dist <= 0.075):
            self.path_idx += 1
            self.run_dist = 0.0
            self.prev_lat_err = 0.0
            self.filtered_lat_rate = 0.0
            self.pause_timer = 0.02
            return 0.0, 0.0

        spd = APPROACH_SPEED if (rem_to_stop < 0.048 or front_dist < 0.13) else CRUISE_SPEED
        spd = self._braking_speed(spd, rem_to_stop)
        spd = self._sensor_speed_cap(spd, front_dist, fl, fr)
        turn = self._compute_centering_turn(
            curr_cell, left_dist, right_dist, dt, yaw_rate
        )
        return wheels(spd, turn)


def main():
    maze = Maze.official()
    print(f"official maze {maze_2b.MAZE_ID}: {maze.grid}x{maze.grid}, "
          f"spawn row {maze.spawn_row}, exit row {maze.exit_row}")

    controller = Controller(maze)
    client = _mqtt_client()

    def on_message(cli, userdata, msg):
        payload = json.loads(msg.payload.decode())
        if msg.topic == TOPIC_PELLETS:
            controller.on_pellets(payload)
            return
        if msg.topic == TOPIC_GHOST:
            controller.ghost = payload     # {"row":..,"col":..,"x":..,"y":..}
            return
        if msg.topic == TOPIC_RESULT:
            print(f"run over: solved={payload['solved']}, "
                  f"collisions={payload['collisions']}")
            return
        left, right = controller.decide(payload)
        left, right = float(left), float(right)
        peak = max(abs(left), abs(right))
        if peak > WHEEL_LIMIT:
            # Scale both wheels together so saturation does not skew steering.
            scale = WHEEL_LIMIT / peak
            left *= scale
            right *= scale
        cli.publish(TOPIC_WHEEL_VEL,
                    json.dumps({"left": left, "right": right}))

    client.on_message = on_message
    client.connect(MQTT_HOST, MQTT_PORT)
    client.subscribe(TOPIC_PELLETS)
    client.subscribe(TOPIC_GHOST)
    client.subscribe(TOPIC_RESULT)
    client.subscribe(TOPIC_SENSORS)
    print("connected; waiting for the simulator")
    client.loop_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
