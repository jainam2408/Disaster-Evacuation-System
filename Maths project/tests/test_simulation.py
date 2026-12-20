"""
Unit tests for simulation components: Environment, Population, Movement, Congestion, and Disaster.
"""

import pytest
import numpy as np

from simulation.environment import BuildingEnvironment, ExitConfig
from simulation.population import generate_population, Evacuee
from simulation.congestion import ExitQueue, CongestionManager
from simulation.disaster import DisasterConfig, apply_disaster_to_environment
from simulation.engine import EvacuationSimulator


def test_population_conservation_and_generation():
    """Verify that generated population exactly matches requested headcount and room distribution."""
    total = 250
    distribution = {"Room A": 50.0, "Room B": 30.0, "Room C": 20.0}
    pop = generate_population(
        total_population=total,
        room_distribution=distribution,
        speed_category="Normal",
        random_seed=42,
    )

    assert len(pop) == total
    counts = {"Room A": 0, "Room B": 0, "Room C": 0}
    for agent in pop:
        counts[agent.initial_room] += 1
        assert agent.walking_speed >= 0.3
        assert agent.walking_speed <= 2.5

    assert counts["Room A"] == 125
    assert counts["Room B"] == 75
    assert counts["Room C"] == 50


def test_environment_graph_and_distances():
    """Verify building network graph connectivity and shortest path distances."""
    env = BuildingEnvironment()
    dist_matrix = env.get_distance_matrix()

    for r_id in ["Room A", "Room B", "Room C"]:
        for e_id in ["Exit A", "Exit B", "Exit C"]:
            d = dist_matrix[r_id][e_id]
            assert d > 0.0
            assert d < float("inf")

    # Room A should be closest to Exit A
    assert dist_matrix["Room A"]["Exit A"] < dist_matrix["Room A"]["Exit C"]
    # Room C should be closest to Exit C
    assert dist_matrix["Room C"]["Exit C"] < dist_matrix["Room C"]["Exit A"]


def test_exit_queue_fifo_processing():
    """Verify discrete queue processing preserves FIFO ordering and computes valid wait times."""
    q = ExitQueue("Exit A", service_rate=2.0)  # 2 persons per second -> 0.5s service each

    a1 = Evacuee(agent_id=1, initial_room="Room A", current_location=(0, 0), walking_speed=1.2)
    a1.arrival_time = 10.0

    a2 = Evacuee(agent_id=2, initial_room="Room A", current_location=(0, 0), walking_speed=1.2)
    a2.arrival_time = 10.1  # Arrives 0.1s after a1

    a3 = Evacuee(agent_id=3, initial_room="Room A", current_location=(0, 0), walking_speed=1.2)
    a3.arrival_time = 12.0  # Arrives well after a1 and a2 clear

    q.add_agent(a1)
    q.add_agent(a2)
    q.add_agent(a3)
    q.process_queue()

    # a1 starts at 10.0, departs at 10.5
    assert a1.queue_wait_time == 0.0
    assert a1.evacuation_time == pytest.approx(11.5, abs=0.1)  # 10.5 + 1.0 safe transit

    # a2 arrives at 10.1, must wait until 10.5, departs at 11.0 -> wait = 0.4s
    assert a2.queue_wait_time == pytest.approx(0.4, abs=0.01)
    assert a2.evacuation_time == pytest.approx(12.0, abs=0.1)

    # a3 arrives at 12.0 (queue already clear) -> wait = 0.0s, departs 12.5
    assert a3.queue_wait_time == 0.0
    assert a3.evacuation_time == pytest.approx(13.5, abs=0.1)


def test_disaster_fire_severity_levels():
    """Verify that disaster severities alter exit availability and throughput correctly."""
    env = BuildingEnvironment()

    # Low fire
    d_low = DisasterConfig(disaster_type="Fire", severity="Low", target_exit="Exit B")
    exits_low, desc_low = apply_disaster_to_environment(d_low, env.exits)
    assert exits_low["Exit B"].available is True
    assert exits_low["Exit B"].delay_penalty > 0
    assert "Low Fire" in desc_low

    # High fire
    d_high = DisasterConfig(disaster_type="Fire", severity="High", target_exit="Exit B")
    exits_high, desc_high = apply_disaster_to_environment(d_high, env.exits)
    assert exits_high["Exit B"].available is False
    assert exits_high["Exit B"].service_rate == 0.0
    assert "High Fire" in desc_high


def test_all_exits_blocked_graceful_handling():
    """Verify simulator handles catastrophic scenarios with all exits unavailable without crashing."""
    env = BuildingEnvironment()
    for e in env.exits.values():
        e.available = False
        e.service_rate = 0.0

    pop = generate_population(total_population=20, room_distribution={"Room A": 10, "Room B": 5, "Room C": 5})
    sim = EvacuationSimulator(environment=env)
    res = sim.run_full_comparison(pop)

    assert res.normal_metrics.evacuated_count == 0
    assert res.optimized_metrics.evacuated_count == 0
    assert res.optimization_details.success is False
