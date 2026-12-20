"""
Building environment and graph representation for the evacuation simulator.
Models rooms, corridors, doorways, exits, and safe zones with precise geometrical
and graph-theoretic relationships.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import networkx as nx
import numpy as np


@dataclass
class ExitConfig:
    """Configuration for an exit."""
    exit_id: str
    name: str
    location: Tuple[float, float]
    service_rate: float  # Persons per second (throughput capacity μ)
    available: bool = True
    delay_penalty: float = 0.0  # Extra traversal delay (seconds) e.g. from low severity fire


@dataclass
class RoomConfig:
    """Configuration for a room."""
    room_id: str
    name: str
    center: Tuple[float, float]
    bounds: Tuple[float, float, float, float]  # (xmin, xmax, ymin, ymax)
    door_pos: Tuple[float, float]
    capacity: int = 500


class BuildingEnvironment:
    """
    Predefined 3-Room, Corridor, and 3-Exit Building Layout.
    
    Layout Scheme:
    ┌──────────────┬──────────────┬──────────────┐
    │    ROOM A    │    ROOM B    │    ROOM C    │
    │ [-22, -8]    │  [-7, 7]     │   [8, 22]    │
    │ y: [16, 28]  │ y: [16, 28]  │ y: [16, 28]  │
    └──────┬───────┴──────┬───────┴──────┬───────┘
           │ door_A       │ door_B       │ door_C
      ═════╪══════════════╪══════════════╪═════  Main Corridor (y=12)
           │              │              │
      ═════╪══════════════╪══════════════╪═════  Exit Concourse (y=4)
           │              │              │
        EXIT A         EXIT B         EXIT C
       (-15, 0)        (0, 0)        (15, 0)
           ↓              ↓              ↓
        [SAFE A]       [SAFE B]       [SAFE C]
       (-15, -6)       (0, -6)       (15, -6)
    """

    def __init__(self, exit_configs: Optional[Dict[str, ExitConfig]] = None):
        # Default rooms
        self.rooms: Dict[str, RoomConfig] = {
            "Room A": RoomConfig(
                room_id="Room A",
                name="Room A (West)",
                center=(-15.0, 22.0),
                bounds=(-22.0, -8.0, 16.0, 28.0),
                door_pos=(-15.0, 16.0),
            ),
            "Room B": RoomConfig(
                room_id="Room B",
                name="Room B (Central)",
                center=(0.0, 22.0),
                bounds=(-7.0, 7.0, 16.0, 28.0),
                door_pos=(0.0, 16.0),
            ),
            "Room C": RoomConfig(
                room_id="Room C",
                name="Room C (East)",
                center=(15.0, 22.0),
                bounds=(8.0, 22.0, 16.0, 28.0),
                door_pos=(15.0, 16.0),
            ),
        }

        # Default exits with throughput rates
        if exit_configs is not None:
            self.exits = exit_configs
        else:
            self.exits: Dict[str, ExitConfig] = {
                "Exit A": ExitConfig(
                    exit_id="Exit A",
                    name="Exit A (West)",
                    location=(-15.0, 0.0),
                    service_rate=2.0,  # 2.0 persons/sec
                    available=True,
                ),
                "Exit B": ExitConfig(
                    exit_id="Exit B",
                    name="Exit B (Central)",
                    location=(0.0, 0.0),
                    service_rate=1.5,  # 1.5 persons/sec
                    available=True,
                ),
                "Exit C": ExitConfig(
                    exit_id="Exit C",
                    name="Exit C (East)",
                    location=(15.0, 0.0),
                    service_rate=2.5,  # 2.5 persons/sec
                    available=True,
                ),
            }

        # Safe assembly locations
        self.safe_zones: Dict[str, Tuple[float, float]] = {
            "Exit A": (-15.0, -6.0),
            "Exit B": (0.0, -6.0),
            "Exit C": (15.0, -6.0),
        }

        # Build graph
        self.graph = nx.Graph()
        self._build_graph()

    def _build_graph(self):
        """Construct NetworkX graph representing the building's navigable network."""
        self.graph.clear()

        # Node coordinates
        nodes = {
            # Room Centers
            "Room A": (-15.0, 22.0),
            "Room B": (0.0, 22.0),
            "Room C": (15.0, 22.0),
            # Doors
            "door_A": (-15.0, 16.0),
            "door_B": (0.0, 16.0),
            "door_C": (15.0, 16.0),
            # Corridor Upper Nodes (y=12)
            "corr_up_A": (-15.0, 12.0),
            "corr_up_B": (0.0, 12.0),
            "corr_up_C": (15.0, 12.0),
            # Corridor Lower Nodes (y=4)
            "corr_low_A": (-15.0, 4.0),
            "corr_low_B": (0.0, 4.0),
            "corr_low_C": (15.0, 4.0),
            # Exits (y=0)
            "Exit A": (-15.0, 0.0),
            "Exit B": (0.0, 0.0),
            "Exit C": (15.0, 0.0),
            # Safe Zones (y=-6)
            "safe_A": (-15.0, -6.0),
            "safe_B": (0.0, -6.0),
            "safe_C": (15.0, -6.0),
        }

        for node_id, pos in nodes.items():
            self.graph.add_node(node_id, pos=pos)

        # Helper to compute euclidean distance
        def dist(n1: str, n2: str) -> float:
            p1, p2 = np.array(nodes[n1]), np.array(nodes[n2])
            return float(np.linalg.norm(p1 - p2))

        # Room to Door
        edges = [
            ("Room A", "door_A"),
            ("Room B", "door_B"),
            ("Room C", "door_C"),
            # Door to Upper Corridor
            ("door_A", "corr_up_A"),
            ("door_B", "corr_up_B"),
            ("door_C", "corr_up_C"),
            # Upper Corridor horizontal cross-connections
            ("corr_up_A", "corr_up_B"),
            ("corr_up_B", "corr_up_C"),
            # Vertical Hallways linking Upper to Lower Concourse
            ("corr_up_A", "corr_low_A"),
            ("corr_up_B", "corr_low_B"),
            ("corr_up_C", "corr_low_C"),
            # Lower Corridor horizontal cross-connections
            ("corr_low_A", "corr_low_B"),
            ("corr_low_B", "corr_low_C"),
            # Lower Corridor to Exits
            ("corr_low_A", "Exit A"),
            ("corr_low_B", "Exit B"),
            ("corr_low_C", "Exit C"),
            # Exits to Safe Zones
            ("Exit A", "safe_A"),
            ("Exit B", "safe_B"),
            ("Exit C", "safe_C"),
        ]

        for u, v in edges:
            w = dist(u, v)
            self.graph.add_edge(u, v, weight=w)

    def get_shortest_path(self, start_node: str, exit_name: str) -> List[str]:
        """Return the list of node IDs forming shortest path to an exit."""
        target_node = exit_name
        try:
            return nx.shortest_path(self.graph, source=start_node, target=target_node, weight="weight")
        except nx.NetworkXNoPath:
            return []

    def get_shortest_distance(self, start_node: str, exit_name: str) -> float:
        """Calculate the shortest walking distance (meters) between start node and exit."""
        target_node = exit_name
        try:
            return nx.shortest_path_length(self.graph, source=start_node, target=target_node, weight="weight")
        except nx.NetworkXNoPath:
            return float("inf")

    def get_distance_matrix(self) -> Dict[str, Dict[str, float]]:
        """
        Returns a dictionary mapping room_id -> {exit_id: distance_in_meters}.
        """
        matrix = {}
        for room_id in self.rooms:
            matrix[room_id] = {}
            for exit_id in self.exits:
                d = self.get_shortest_distance(room_id, exit_id)
                matrix[room_id][exit_id] = d
        return matrix

    def get_path_coordinates(self, path: List[str]) -> List[Tuple[float, float]]:
        """Returns sequence of (x, y) coordinates for a path of nodes."""
        coords = []
        for node in path:
            pos = self.graph.nodes[node]["pos"]
            coords.append(pos)
        return coords
