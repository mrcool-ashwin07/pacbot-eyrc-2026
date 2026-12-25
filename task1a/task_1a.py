'''
# Team ID:          6709
# Theme:            PacBot
# Author List:      Ashwin Govindaraj, Pooja N Prashob, Saranga Prajin, Dharaneesh K C
# Filename:         task_1a.py
# Functions:        choose_command, _move_towards, get_neighbors, a_star_search, parse_pellets, main
# Global variables: MAZE_ROWS, MAZE_COLS, MQTT_BROKER, MQTT_PORT, POSE_TOPIC, WALL_N, WALL_E, WALL_S, WALL_W, WALLS, EXIT_CELLS, BOT_CMD_TOPIC, PELLETS_TOPIC, CMD_VEL_TOPIC, HEADING_DELTA
'''

import json
import time
import paho.mqtt.client as mqtt

MAZE_ROWS = 13
MAZE_COLS = 13
MQTT_BROKER = "localhost" 
MQTT_PORT = 1883
POSE_TOPIC = "robot/pose"

# wall bit per side, OR'd together
WALL_N, WALL_E, WALL_S, WALL_W = 0x1, 0x2, 0x4, 0x8

WALLS = [
    [12, 6, 12, 6, 13, 4, 0, 4, 5, 6, 12, 5, 6],
    [10, 11, 10, 10, 12, 3, 8, 2, 12, 1, 1, 6, 10],
    [8, 5, 3, 8, 1, 6, 9, 2, 9, 6, 13, 2, 10],
    [10, 12, 4, 3, 12, 1, 4, 0, 6, 9, 4, 2, 10],
    [10, 10, 8, 5, 3, 13, 2, 10, 9, 6, 10, 11, 10],
    [8, 3, 9, 4, 5, 6, 8, 1, 6, 10, 9, 5, 2],
    [10, 12, 4, 1, 6, 10, 9, 6, 10, 8, 5, 5, 2],
    [8, 1, 2, 12, 3, 10, 12, 3, 9, 2, 12, 6, 10],
    [9, 6, 10, 10, 12, 1, 2, 12, 5, 1, 0, 1, 3],
    [14, 8, 1, 1, 3, 12, 1, 3, 12, 4, 2, 12, 6],
    [8, 0, 4, 7, 12, 3, 12, 6, 10, 9, 1, 2, 10],
    [10, 10, 9, 6, 10, 12, 2, 8, 1, 7, 12, 0, 2],
    [9, 1, 5, 1, 1, 3, 8, 1, 5, 5, 3, 9, 3],
]

EXIT_CELLS = [
    (0, 6, 'south'),
    (MAZE_ROWS - 1, 6, 'north'),
]

BOT_CMD_TOPIC = "bot/cmd"         
PELLETS_TOPIC = "pellets/pose"    
CMD_VEL_TOPIC = "robot/cmd_vel"  

HEADING_DELTA = {
    0.0:   (0, 1, WALL_E),
    90.0:  (1, 0, WALL_N),
    180.0: (0, -1, WALL_W),
    270.0: (-1, 0, WALL_S),
}

# ============================================================================
# YOUR ALGORITHM GOES HERE. Everything above and below is plumbing.
# ============================================================================

def get_neighbors(cell):
    '''
    Purpose:
    ---
    Returns a list of valid neighboring cells based on the maze walls array.
    Includes logic to allow initial exit from the ghost house at (6,6) but
    prevents the planner from ever routing back into it.

    Input Arguments:
    ---
    `cell` :  [ tuple ]
        The current grid coordinate in the format (row, col)

    Returns:
    ---
    `neighbors` :  [ list ]
        List of valid adjacent (row, col) tuples

    Example call:
    ---
    get_neighbors((6, 6))
    '''
    r, c = cell
    neighbors = []
    
    # Allow the bot to exit the ghost house at the start of the run
    if (r, c) == (6, 6):
        return [(7, 6)]
    if (r, c) == (7, 6):
        neighbors.append((8, 6))

    if not (WALLS[r][c] & WALL_N) and r + 1 < MAZE_ROWS:
        neighbors.append((r + 1, c))
    if not (WALLS[r][c] & WALL_E) and c + 1 < MAZE_COLS:
        neighbors.append((r, c + 1))
    if not (WALLS[r][c] & WALL_S) and r - 1 >= 0:
        neighbors.append((r - 1, c))
    if not (WALLS[r][c] & WALL_W) and c - 1 >= 0:
        neighbors.append((r, c - 1))
        
    # Prevent the A* planner from ever routing back into the ghost house
    if (6, 6) in neighbors:
        neighbors.remove((6, 6))
        
    return list(set(neighbors))

def a_star_search(start, goal):
    '''
    Purpose:
    ---
    Executes the A-Star (A*) path planning algorithm to find the shortest
    route from the start cell to the goal cell using Manhattan distance as a heuristic.

    Input Arguments:
    ---
    `start` :  [ tuple ]
        Starting (row, col) coordinate.
    `goal` :  [ tuple ]
        Target (row, col) coordinate.

    Returns:
    ---
    `path` :  [ list or None ]
        List of (row, col) tuples representing the shortest path, or None if blocked.

    Example call:
    ---
    a_star_search((6, 6), (9, 0))
    '''
    open_set = [start]
    came_from = {}
    
    g_score = {start: 0}
    # Heuristic: Manhattan distance
    f_score = {start: abs(start[0] - goal[0]) + abs(start[1] - goal[1])}

    while open_set:
        current = min(open_set, key=lambda x: f_score.get(x, float('inf')))

        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.reverse()
            return path

        open_set.remove(current)

        for neighbor in get_neighbors(current):
            tentative_g = g_score[current] + 1

            if tentative_g < g_score.get(neighbor, float('inf')):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + abs(neighbor[0] - goal[0]) + abs(neighbor[1] - goal[1])
                
                if neighbor not in open_set:
                    open_set.append(neighbor)
                    
    return None

def choose_command(pacbot_cell, pacbot_yaw, pellets_remaining):
    '''
    Purpose:
    ---
    Calculates the next optimal command for the PacBot to reach the nearest pellet 
    or exit using A* Path Planning.

    Input Arguments:
    ---
    `pacbot_cell` :  [ tuple ]
        Current grid coordinate of the bot in the format (row, col).
    `pacbot_yaw` :  [ float ]
        Current heading of the bot in degrees.
    `pellets_remaining` :  [ set ]
        Set of tuples containing coordinates of remaining targets.

    Returns:
    ---
    `movement_command` :  [ str or None ]
        The command to send to the bot ("FRONT", "LEFT", "RIGHT", "BACK", or None).

    Example call:
    ---
    choose_command((6, 6), 0.0, {(9, 0), (6, 11)})
    '''
    r, c = pacbot_cell 
    current_loc = (r, c)
    
    if not pellets_remaining:
        if current_loc == (12, 6):
            return _move_towards(pacbot_yaw, 90.0) 
        elif current_loc == (0, 6):
            return _move_towards(pacbot_yaw, 270.0)
            
    targets = pellets_remaining if pellets_remaining else {(0, 6), (12, 6)}
    
    best_path = None
    for target in targets:
        path = a_star_search(current_loc, target)
        if path:
            if best_path is None or len(path) < len(best_path):
                best_path = path
                
    if not best_path:
        return None  
        
    next_r, next_c = best_path[0]
    
    target_heading = pacbot_yaw
    if next_r > r:
        target_heading = 90.0 
    elif next_r < r:
        target_heading = 270.0  
    elif next_c > c:
        target_heading = 0.0    
    elif next_c < c:
        target_heading = 180.0  
        
    return _move_towards(pacbot_yaw, target_heading)

def _move_towards(current_yaw, target_yaw):
    '''
    Purpose:
    ---
    Calculates the exact rotational command needed to transition 
    from the current heading to the target heading.

    Input Arguments:
    ---
    `current_yaw` :  [ float ]
        Current orientation of the bot in degrees.
    `target_yaw` :  [ float ]
        Desired orientation of the bot in degrees.

    Returns:
    ---
    `cmd` :  [ str ]
        The required command ("FRONT", "LEFT", "RIGHT", "BACK").

    Example call:
    ---
    _move_towards(0.0, 90.0)
    '''
    if current_yaw == target_yaw:
        return "FRONT"
        
    diff = (target_yaw - current_yaw) % 360.0
    if diff == 90.0:
        return "LEFT"
    elif diff == 270.0:
        return "RIGHT"
    else:
        return "BACK"
# ============================================================================

def parse_pellets(payload):
    '''
    Purpose:
    ---
    Parses the JSON payload from the pellets MQTT topic.

    Input Arguments:
    ---
    `payload` :  [ str ]
        JSON formatted string.

    Returns:
    ---
    `pellets_set` :  [ set ]
        Set of tuples with pellet coordinates.
    '''
    return {tuple(cell) for cell in json.loads(payload)}

def main():
    '''
    Purpose:
    ---
    Initializes the MQTT client and manages the reactive message loop.

    Input Arguments:
    ---
    None

    Returns:
    ---
    None
    '''
    state = {
        "running": False,
        "pellets": set(),
        "cell": (MAZE_ROWS // 2, MAZE_COLS // 2),
        "yaw": 0.0,
        "in_flight": False,
        "got_pose": False,
        "got_pellets": False,
    }

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="Controller")

    def decide_and_send():
        if (not state["running"] or state["in_flight"]
                or not state["got_pose"] or not state["got_pellets"]):
            return
        cmd = choose_command(state["cell"], state["yaw"], set(state["pellets"]))
        if cmd is not None:
            state["in_flight"] = True
            client.publish(CMD_VEL_TOPIC, cmd)

    def on_message(client, userdata, msg):
        try:
            if msg.topic == BOT_CMD_TOPIC:
                running = msg.payload.decode().startswith("1")
                was_running = state["running"]
                state["running"] = running
                if running and not was_running:
                    decide_and_send()   
            elif msg.topic == PELLETS_TOPIC:
                state["pellets"] = parse_pellets(msg.payload.decode())
                state["got_pellets"] = True
                decide_and_send()
            elif msg.topic == POSE_TOPIC:
                data = json.loads(msg.payload.decode())
                state["cell"] = (int(data["col"]), int(data["row"]))   
                state["got_pose"] = True
                state["yaw"] = float(data.get("yaw", 0.0))
                state["in_flight"] = False   
                decide_and_send()   
        except Exception as e:
            print("[controller] mqtt parse error:", e)

    client.on_message = on_message
    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    client.subscribe([(BOT_CMD_TOPIC, 0), (PELLETS_TOPIC, 0), (POSE_TOPIC, 0)])
    client.loop_start()

    print(f"[controller] ready; sending one '{CMD_VEL_TOPIC}' command at a time")

    try:
        while True:
            time.sleep(0.2)  
    except KeyboardInterrupt:
        pass
    finally:
        client.loop_stop()
        client.disconnect()

if __name__ == "__main__":
    main()
