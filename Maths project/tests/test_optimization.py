"""
Unit tests for Linear Programming optimization with SciPy HiGHS solver.
"""

import pytest

from mathematics.optimization import solve_evacuation_optimization
from simulation.environment import BuildingEnvironment, ExitConfig


def test_optimization_feasibility_and_conservation():
    """Verify LP solves to optimality and perfectly conserves room occupant counts."""
    room_pops = {"Room A": 50, "Room B": 70, "Room C": 30}
    env = BuildingEnvironment()
    dist_matrix = env.get_distance_matrix()

    res = solve_evacuation_optimization(
        room_populations=room_pops,
        distance_matrix=dist_matrix,
        exit_configs=env.exits,
        mean_speed=1.2,
    )

    assert res.success is True
    assert res.theoretical_makespan > 0

    # Test population conservation for every room
    for r_id, needed in room_pops.items():
        allocated = sum(res.allocation_matrix[r_id].values())
        assert allocated == needed, f"Room {r_id} allocated {allocated} != needed {needed}"


def test_blocked_exit_zero_allocation():
    """Verify solver never routes any occupants to an unavailable or zero-throughput exit."""
    room_pops = {"Room A": 40, "Room B": 40, "Room C": 40}
    env = BuildingEnvironment()
    # Mark Exit B as blocked
    env.exits["Exit B"].available = False
    env.exits["Exit B"].service_rate = 0.0

    res = solve_evacuation_optimization(
        room_populations=room_pops,
        distance_matrix=env.get_distance_matrix(),
        exit_configs=env.exits,
    )

    assert res.success is True
    for r_id in room_pops:
        assert res.allocation_matrix[r_id]["Exit B"] == 0
        assert res.continuous_allocations[r_id]["Exit B"] == 0.0

    # Total allocated across A and C must equal 120
    total_alloc = sum(
        res.allocation_matrix[r]["Exit A"] + res.allocation_matrix[r]["Exit C"]
        for r in room_pops
    )
    assert total_alloc == 120


def test_higher_throughput_exit_preference():
    """Verify solver allocates more load to higher throughput exits to minimize makespan."""
    room_pops = {"Room A": 100, "Room B": 0, "Room C": 0}
    exits = {
        "Exit A": ExitConfig("Exit A", "Exit A", (-15, 0), service_rate=1.0, available=True),
        "Exit B": ExitConfig("Exit B", "Exit B", (0, 0), service_rate=5.0, available=True),
    }
    dist_matrix = {
        "Room A": {"Exit A": 10.0, "Exit B": 15.0},
        "Room B": {"Exit A": 20.0, "Exit B": 10.0},
        "Room C": {"Exit A": 30.0, "Exit B": 20.0},
    }

    res = solve_evacuation_optimization(
        room_populations=room_pops,
        distance_matrix=dist_matrix,
        exit_configs=exits,
    )

    assert res.success is True
    # Despite Exit B being slightly further, its 5x throughput capacity should attract significant load
    assert res.allocation_matrix["Room A"]["Exit B"] > res.allocation_matrix["Room A"]["Exit A"]


def test_all_exits_unavailable_graceful_fail():
    """Verify solver returns informative failure when no exit is available."""
    room_pops = {"Room A": 50, "Room B": 50, "Room C": 50}
    env = BuildingEnvironment()
    for e in env.exits.values():
        e.available = False

    res = solve_evacuation_optimization(
        room_populations=room_pops,
        distance_matrix=env.get_distance_matrix(),
        exit_configs=env.exits,
    )

    assert res.success is False
    assert "No safe evacuation route" in res.status_message
