"""
Disaster scenario modeling: Fire, Flood, and Blocked Exit events.
Quantifies physical and operational impacts on building corridors, exit usability,
and agent traversal times.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass
class DisasterConfig:
    """Disaster specification and mathematical impacts."""
    disaster_type: str = "No Disaster"  # "No Disaster", "Fire", "Flood", "Blocked Exit"
    severity: str = "Medium"  # "Low", "Medium", "High"
    target_exit: str = "Exit B"  # Default affected exit
    
    # Visual hazard zone geometry
    center: Tuple[float, float] = (0.0, 3.0)
    radius: float = 6.0
    
    # Impact metrics calculated dynamically
    delay_penalty: float = 0.0  # seconds added to transit near hazard
    throughput_multiplier: float = 1.0  # exit throughput scaling
    exit_available: bool = True  # whether target exit is completely blocked


def apply_disaster_to_environment(
    disaster: DisasterConfig,
    exits: Dict[str, any],
) -> Tuple[Dict[str, any], str]:
    """
    Apply disaster physical impacts to exit configurations and return status description.
    """
    # Reset defaults first
    for ex in exits.values():
        ex.available = True
        ex.delay_penalty = 0.0

    if disaster.disaster_type == "No Disaster":
        disaster.delay_penalty = 0.0
        disaster.throughput_multiplier = 1.0
        disaster.exit_available = True
        return exits, "Normal conditions: all exits fully operational."

    target_exit = disaster.target_exit
    if target_exit not in exits:
        return exits, f"Target exit {target_exit} not found in building environment."

    if disaster.disaster_type == "Fire":
        disaster.center = (exits[target_exit].location[0], 4.0)
        disaster.radius = 7.0

        if disaster.severity == "Low":
            disaster.exit_available = True
            disaster.throughput_multiplier = 0.85
            disaster.delay_penalty = 4.0
            exits[target_exit].delay_penalty = 4.0
            exits[target_exit].service_rate *= 0.85
            desc = f"Low Fire near {target_exit}: Exit accessible with smoke caution (15% capacity reduction, +4s transit delay)."

        elif disaster.severity == "Medium":
            disaster.exit_available = True
            disaster.throughput_multiplier = 0.50
            disaster.delay_penalty = 8.0
            exits[target_exit].delay_penalty = 8.0
            exits[target_exit].service_rate *= 0.50
            desc = f"Medium Fire near {target_exit}: Significant smoke & heat (50% throughput reduction, +8s transit delay)."

        else:  # High
            disaster.exit_available = False
            disaster.throughput_multiplier = 0.0
            disaster.delay_penalty = 20.0
            exits[target_exit].available = False
            exits[target_exit].service_rate = 0.0
            desc = f"High Fire at {target_exit}: Exit completely blocked and engulfed in flames! Zero throughput."

    elif disaster.disaster_type == "Flood":
        disaster.center = (0.0, 10.0)
        disaster.radius = 8.0

        if disaster.severity == "Low":
            disaster.exit_available = True
            disaster.throughput_multiplier = 0.9
            disaster.delay_penalty = 3.0
            for ex in exits.values():
                ex.delay_penalty = 3.0
            desc = "Low Flood in central concourse: Ankle-deep water causing +3s traversal delay."

        elif disaster.severity == "Medium":
            disaster.exit_available = True
            disaster.throughput_multiplier = 0.7
            disaster.delay_penalty = 7.0
            for ex in exits.values():
                ex.delay_penalty = 7.0
                ex.service_rate *= 0.85
            desc = "Medium Flood in corridor: Knee-deep water (+7s delay and 15% exit queue service drop)."

        else:  # High
            disaster.exit_available = False
            disaster.throughput_multiplier = 0.0
            exits[target_exit].available = False
            exits[target_exit].service_rate = 0.0
            disaster.delay_penalty = 15.0
            desc = f"Severe Flooding: {target_exit} submerged and completely inaccessible!"

    elif disaster.disaster_type == "Blocked Exit":
        disaster.center = exits[target_exit].location
        disaster.radius = 4.0

        if disaster.severity == "Low":
            disaster.exit_available = True
            disaster.throughput_multiplier = 0.6
            exits[target_exit].service_rate *= 0.6
            desc = f"Partial door blockage at {target_exit}: 40% reduction in throughput."

        elif disaster.severity == "Medium":
            disaster.exit_available = True
            disaster.throughput_multiplier = 0.25
            exits[target_exit].service_rate *= 0.25
            desc = f"Major obstruction at {target_exit}: Throughput restricted to 25%."

        else:  # High
            disaster.exit_available = False
            disaster.throughput_multiplier = 0.0
            exits[target_exit].available = False
            exits[target_exit].service_rate = 0.0
            desc = f"Total exit blockage at {target_exit}: Structural door collapse, exit impassable."

    return exits, desc
