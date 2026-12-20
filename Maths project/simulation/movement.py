"""
Movement mechanics and kinematics along spatial network paths.
Calculates continuous agent trajectories, waypoint interpolations,
and transit times.
"""

from typing import Dict, List, Tuple, Optional, Any
import numpy as np


def compute_path_waypoints(
    agent_pos: Tuple[float, float],
    path_nodes: List[str],
    graph_nodes: Dict[str, Dict[str, Any]],
) -> Tuple[List[Tuple[float, float]], float]:
    """
    Construct full list of (x, y) coordinates from agent starting position
    through graph path nodes to the safe destination.

    Returns:
        waypoints: List of (x, y) coordinates.
        total_distance: Total path length in meters.
    """
    waypoints = [agent_pos]
    for node in path_nodes:
        pos = graph_nodes[node]["pos"]
        waypoints.append(pos)

    # Compute total distance along waypoints
    total_dist = 0.0
    for i in range(len(waypoints) - 1):
        p1 = np.array(waypoints[i])
        p2 = np.array(waypoints[i + 1])
        total_dist += float(np.linalg.norm(p2 - p1))

    return waypoints, round(total_dist, 2)


def interpolate_position(
    waypoints: List[Tuple[float, float]],
    progress_distance: float,
) -> Tuple[float, float]:
    """
    Interpolate (x, y) position along a polyline at a given traveled distance.
    """
    if not waypoints:
        return (0.0, 0.0)
    if len(waypoints) == 1 or progress_distance <= 0:
        return waypoints[0]

    cum_dist = 0.0
    for i in range(len(waypoints) - 1):
        p1 = np.array(waypoints[i])
        p2 = np.array(waypoints[i + 1])
        seg_len = float(np.linalg.norm(p2 - p1))

        if cum_dist + seg_len >= progress_distance:
            # Point lies on this segment
            rem = progress_distance - cum_dist
            ratio = rem / max(seg_len, 1e-6)
            interp = p1 + ratio * (p2 - p1)
            return (round(float(interp[0]), 2), round(float(interp[1]), 2))

        cum_dist += seg_len

    return waypoints[-1]


def get_agent_state_at_time(
    agent: Any,
    t: float,
) -> Tuple[Tuple[float, float], str]:
    """
    Determine agent's (x, y) coordinates and state at timestamp t (seconds).
    
    States:
      - WAITING: Before movement begins (t < 0)
      - MOVING: Traversing corridors towards exit queue
      - QUEUED: Waiting at exit doorway for clearance
      - EVACUATED: Outside in safe assembly zone
    """
    if t < 0:
        return (agent.current_location, "WAITING")

    # Has reached safe zone
    if t >= agent.evacuation_time:
        safe_pos = agent.path_coords[-1] if agent.path_coords else agent.current_location
        return (safe_pos, "EVACUATED")

    # In queue at exit door
    if t >= agent.arrival_time:
        # Exit threshold position is second to last waypoint (before safe zone)
        exit_pos = agent.path_coords[-2] if len(agent.path_coords) >= 2 else agent.current_location
        # Add small queue offset so agents in queue don't stack exactly on a single pixel
        q_pos = agent.queue_position
        x_off = 0.0
        y_off = min(q_pos * 0.4, 5.0)  # queue extends back up the corridor
        return ((exit_pos[0] + x_off, exit_pos[1] + y_off), "QUEUED")

    # En route towards exit (MOVING)
    travel_time = t
    dist_walked = agent.walking_speed * travel_time
    pos = interpolate_position(agent.path_coords[:-1], dist_walked)  # Up to exit door
    return (pos, "MOVING")
