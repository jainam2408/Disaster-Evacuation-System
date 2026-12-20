"""
Preconfigured disaster evacuation scenarios showcasing different operational
bottlenecks, asymmetric room loads, and disaster severities.
"""

from typing import Dict, Any


PRESET_SCENARIOS: Dict[str, Dict[str, Any]] = {
    "Scenario 1: Standard Balanced Office (Baseline)": {
        "description": "Balanced room populations, standard walking speed, all three exits operational.",
        "total_population": 150,
        "room_distribution": {"Room A": 33.3, "Room B": 33.4, "Room C": 33.3},
        "speed_category": "Normal",
        "exit_configs": {
            "Exit A": {"service_rate": 2.0, "available": True},
            "Exit B": {"service_rate": 1.5, "available": True},
            "Exit C": {"service_rate": 2.5, "available": True},
        },
        "disaster": {
            "disaster_type": "No Disaster",
            "severity": "Low",
            "target_exit": "Exit B",
        },
    },
    "Scenario 2: Fire at Central Exit B (High Severity - Blocked)": {
        "description": "High-severity fire blocks Exit B entirely. Crowds must reroute to Exits A and C.",
        "total_population": 200,
        "room_distribution": {"Room A": 30.0, "Room B": 40.0, "Room C": 30.0},
        "speed_category": "Normal",
        "exit_configs": {
            "Exit A": {"service_rate": 2.0, "available": True},
            "Exit B": {"service_rate": 0.0, "available": False},
            "Exit C": {"service_rate": 2.5, "available": True},
        },
        "disaster": {
            "disaster_type": "Fire",
            "severity": "High",
            "target_exit": "Exit B",
        },
    },
    "Scenario 3: Severe Bottleneck & Heavy Congestion": {
        "description": "400 evacuees with degraded exit throughput and a medium fire slowing Central Exit B.",
        "total_population": 400,
        "room_distribution": {"Room A": 45.0, "Room B": 35.0, "Room C": 20.0},
        "speed_category": "Normal",
        "exit_configs": {
            "Exit A": {"service_rate": 1.8, "available": True},
            "Exit B": {"service_rate": 1.2, "available": True},
            "Exit C": {"service_rate": 2.0, "available": True},
        },
        "disaster": {
            "disaster_type": "Fire",
            "severity": "Medium",
            "target_exit": "Exit B",
        },
    },
    "Scenario 4: Impeded Mobility & Corridor Flood": {
        "description": "Slow walking speeds (0.8 m/s) with shallow corridor flooding adding traversal delay.",
        "total_population": 150,
        "room_distribution": {"Room A": 33.3, "Room B": 33.4, "Room C": 33.3},
        "speed_category": "Slow",
        "exit_configs": {
            "Exit A": {"service_rate": 1.5, "available": True},
            "Exit B": {"service_rate": 1.2, "available": True},
            "Exit C": {"service_rate": 1.8, "available": True},
        },
        "disaster": {
            "disaster_type": "Flood",
            "severity": "Low",
            "target_exit": "Exit B",
        },
    },
    "Scenario 5: Highly Asymmetric Crowd Influx (Optimization Showcase)": {
        "description": "70% of occupants concentrated in Room A. Optimization diverts occupants away from congested Exit A to high-throughput Exit C.",
        "total_population": 300,
        "room_distribution": {"Room A": 70.0, "Room B": 20.0, "Room C": 10.0},
        "speed_category": "Normal",
        "exit_configs": {
            "Exit A": {"service_rate": 1.8, "available": True},
            "Exit B": {"service_rate": 1.5, "available": True},
            "Exit C": {"service_rate": 3.0, "available": True},
        },
        "disaster": {
            "disaster_type": "No Disaster",
            "severity": "Low",
            "target_exit": "Exit B",
        },
    },
}
