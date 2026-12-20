"""
Evacuee agent representation and population generation for the evacuation simulation.
Models individuals with room assignments, physical coordinates, walking speeds,
exit selections, queue status, and transit times.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class Evacuee:
    """Individual evacuee agent."""
    agent_id: int
    initial_room: str
    current_location: Tuple[float, float]
    walking_speed: float  # meters per second
    
    # Simulation state
    chosen_exit: Optional[str] = None
    path_nodes: List[str] = field(default_factory=list)
    path_coords: List[Tuple[float, float]] = field(default_factory=list)
    walking_distance: float = 0.0
    
    # Timing variables (seconds)
    walking_time: float = 0.0
    arrival_time: float = 0.0  # Time reached the exit queue
    queue_wait_time: float = 0.0  # Delay waiting in queue
    service_time: float = 0.0  # Time to cross threshold
    evacuation_time: float = 0.0  # Total time to reach safe zone
    
    # Status flags
    queue_position: int = -1
    status: str = "WAITING"  # "WAITING", "MOVING", "QUEUED", "EVACUATED"
    
    # Hazard impact
    hazard_delay: float = 0.0

    def copy(self) -> "Evacuee":
        """Return a fresh copy of the evacuee with the same physical traits."""
        return Evacuee(
            agent_id=self.agent_id,
            initial_room=self.initial_room,
            current_location=self.current_location,
            walking_speed=self.walking_speed,
        )


def generate_population(
    total_population: int,
    room_distribution: Dict[str, float],
    speed_category: str = "Normal",
    base_speed: Optional[float] = None,
    speed_variation: float = 0.1,
    rooms_bounds: Optional[Dict[str, Tuple[float, float, float, float]]] = None,
    random_seed: Optional[int] = 42,
) -> List[Evacuee]:
    """
    Generate population of evacuee agents distributed across rooms with realistic
    stochastic walking speed distributions.

    Parameters:
    -----------
    total_population: Total count of evacuees.
    room_distribution: Dict mapping room name to proportion (summing to 1.0) or exact counts.
    speed_category: "Fast" (1.5 m/s), "Normal" (1.2 m/s), "Slow" (0.8 m/s).
    base_speed: Explicit mean speed in m/s (overrides speed_category if provided).
    speed_variation: Standard deviation of walking speed around mean (default 0.1 m/s).
    rooms_bounds: Dictionary mapping room_id to (xmin, xmax, ymin, ymax).
    random_seed: Seed for numpy RNG reproducibility.
    """
    rng = np.random.default_rng(random_seed)

    if base_speed is None:
        speed_map = {
            "Fast": 1.5,
            "Normal": 1.2,
            "Slow": 0.8,
        }
        mean_speed = speed_map.get(speed_category, 1.2)
    else:
        mean_speed = float(base_speed)

    # Default room bounds if not provided
    if rooms_bounds is None:
        rooms_bounds = {
            "Room A": (-20.0, -10.0, 18.0, 26.0),
            "Room B": (-5.0, 5.0, 18.0, 26.0),
            "Room C": (10.0, 20.0, 18.0, 26.0),
        }

    # Normalize distribution to agent counts
    room_names = list(room_distribution.keys())
    raw_vals = [room_distribution[r] for r in room_names]
    total_val = sum(raw_vals)

    if total_val <= 0:
        raise ValueError("Room distribution values must sum to a positive number.")

    proportions = [v / total_val for v in raw_vals]
    
    # Largest remainder method for exact integer allocation summing to total_population
    float_counts = [p * total_population for p in proportions]
    int_counts = [int(np.floor(fc)) for fc in float_counts]
    remainders = [fc - ic for fc, ic in zip(float_counts, int_counts)]
    shortfall = total_population - sum(int_counts)

    # Allocate shortfall to highest remainders
    sorted_indices = np.argsort(remainders)[::-1]
    for idx in sorted_indices[:shortfall]:
        int_counts[idx] += 1

    evacuees: List[Evacuee] = []
    agent_id = 1

    for room_idx, room_name in enumerate(room_names):
        count = int_counts[room_idx]
        xmin, xmax, ymin, ymax = rooms_bounds.get(room_name, (-5.0, 5.0, 18.0, 26.0))

        for _ in range(count):
            # Sample initial coordinates inside room with small margin
            x_pos = rng.uniform(xmin + 0.5, xmax - 0.5)
            y_pos = rng.uniform(ymin + 0.5, ymax - 0.5)

            # Sample speed from truncated normal distribution (min 0.3 m/s, max 2.5 m/s)
            spd = rng.normal(loc=mean_speed, scale=speed_variation)
            spd = float(np.clip(spd, 0.3, 2.5))

            agent = Evacuee(
                agent_id=agent_id,
                initial_room=room_name,
                current_location=(round(x_pos, 2), round(y_pos, 2)),
                walking_speed=round(spd, 3),
            )
            evacuees.append(agent)
            agent_id += 1

    return evacuees
