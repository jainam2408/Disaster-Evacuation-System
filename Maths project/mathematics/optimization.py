"""
Linear Programming Optimization module for Emergency Evacuation.
Formulates and solves the Min-Max Makespan problem using SciPy HiGHS solver,
allocating evacuees across available exits to eliminate bottlenecks.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from scipy.optimize import linprog


@dataclass
class OptimizationResult:
    """Result of linear programming optimization."""
    success: bool
    status_message: str
    allocation_matrix: Dict[str, Dict[str, int]]  # room_id -> {exit_id: count}
    continuous_allocations: Dict[str, Dict[str, float]]
    theoretical_makespan: float
    solver_name: str = "SciPy HiGHS (Linear Programming)"


def solve_evacuation_optimization(
    room_populations: Dict[str, int],
    distance_matrix: Dict[str, Dict[str, float]],
    exit_configs: Dict[str, Any],
    mean_speed: float = 1.2,
    disaster_penalties: Optional[Dict[str, float]] = None,
) -> OptimizationResult:
    """
    Solve the Min-Max linear program to find optimal room-to-exit allocations.

    Formulation:
      Minimize: T_max + ε * Σ_{i,j} (τ_{ij} * x_{ij})
      Subject to:
        - Σ_j x_{ij} = N_i                                          (∀ room i)
        - (1 / μ_j) * Σ_i x_{ij} + Σ_i (τ_{ij}/N_total) * x_{ij} <= T_max  (∀ available exit j)
        - x_{ij} = 0                                                (∀ unavailable exit j)
        - x_{ij} >= 0, T_max >= 0
    """
    rooms = list(room_populations.keys())
    exits = list(exit_configs.keys())
    
    n_rooms = len(rooms)
    n_exits = len(exits)
    total_pop = sum(room_populations.values())

    if total_pop == 0:
        return OptimizationResult(
            success=True,
            status_message="Total population is zero. No allocation required.",
            allocation_matrix={r: {e: 0 for e in exits} for r in rooms},
            continuous_allocations={r: {e: 0.0 for e in exits} for r in rooms},
            theoretical_makespan=0.0,
        )

    # Check available exits
    available_exits = [
        e for e in exits 
        if getattr(exit_configs[e], "available", True) and getattr(exit_configs[e], "service_rate", 0.0) > 0
    ]

    if not available_exits:
        return OptimizationResult(
            success=False,
            status_message="No safe evacuation route is currently available. All exits are blocked or out of service!",
            allocation_matrix={r: {e: 0 for e in exits} for r in rooms},
            continuous_allocations={r: {e: 0.0 for e in exits} for r in rooms},
            theoretical_makespan=float("inf"),
        )

    if disaster_penalties is None:
        disaster_penalties = {e: getattr(exit_configs[e], "delay_penalty", 0.0) for e in exits}

    # Variable indices:
    # x_{i, j} for i in 0..n_rooms-1, j in 0..n_exits-1 -> index = i * n_exits + j (0 to n_rooms*n_exits - 1)
    # T_max -> index = n_rooms * n_exits
    n_vars = n_rooms * n_exits + 1
    t_max_idx = n_rooms * n_exits

    # Objective function vector c:
    # Minimize 1.0 * T_max + epsilon * travel_time_ij * x_{ij}
    c = np.zeros(n_vars)
    c[t_max_idx] = 1.0
    epsilon = 1e-4

    for i, r_id in enumerate(rooms):
        for j, e_id in enumerate(exits):
            var_idx = i * n_exits + j
            dist = distance_matrix.get(r_id, {}).get(e_id, 30.0)
            transit_time = (dist / max(mean_speed, 0.1)) + disaster_penalties.get(e_id, 0.0)
            c[var_idx] = epsilon * transit_time

    # Equality constraints A_eq * x = b_eq (Room conservation: Σ_j x_{ij} = N_i)
    A_eq = np.zeros((n_rooms, n_vars))
    b_eq = np.zeros(n_rooms)

    for i, r_id in enumerate(rooms):
        b_eq[i] = room_populations[r_id]
        for j in range(n_exits):
            var_idx = i * n_exits + j
            A_eq[i, var_idx] = 1.0

    # Inequality constraints A_ub * x <= b_ub (Makespan bounds for each exit)
    # (1/μ_j) * Σ_i x_{ij} + Σ_i (τ_{ij}/N_total) * x_{ij} - T_max <= 0
    # Also enforce x_{ij} = 0 if exit is unavailable
    ineq_rows = []
    b_ub_list = []

    for j, e_id in enumerate(exits):
        if e_id in available_exits:
            row = np.zeros(n_vars)
            mu_j = exit_configs[e_id].service_rate
            inv_mu = 1.0 / max(mu_j, 0.05)

            for i, r_id in enumerate(rooms):
                var_idx = i * n_exits + j
                dist = distance_matrix.get(r_id, {}).get(e_id, 30.0)
                tau_ij = (dist / max(mean_speed, 0.1)) + disaster_penalties.get(e_id, 0.0)
                # Exit processing term + normalized transit latency term
                row[var_idx] = inv_mu + (tau_ij / max(total_pop, 1.0))

            # -1.0 * T_max
            row[t_max_idx] = -1.0
            ineq_rows.append(row)
            b_ub_list.append(0.0)

    A_ub = np.array(ineq_rows) if ineq_rows else np.zeros((0, n_vars))
    b_ub = np.array(b_ub_list) if b_ub_list else np.zeros(0)

    # Variable bounds: x_{ij} >= 0, or x_{ij} = 0 if exit unavailable
    bounds = []
    for i, r_id in enumerate(rooms):
        for j, e_id in enumerate(exits):
            if e_id in available_exits:
                bounds.append((0.0, None))
            else:
                bounds.append((0.0, 0.0))  # strictly forced to 0
    bounds.append((0.0, None))  # T_max >= 0

    # Solve LP with HiGHS
    res = linprog(
        c=c,
        A_ub=A_ub if len(b_ub_list) > 0 else None,
        b_ub=b_ub if len(b_ub_list) > 0 else None,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )

    if not res.success:
        return OptimizationResult(
            success=False,
            status_message=f"Optimization solver failed: {res.message}",
            allocation_matrix={r: {e: 0 for e in exits} for r in rooms},
            continuous_allocations={r: {e: 0.0 for e in exits} for r in rooms},
            theoretical_makespan=float("inf"),
        )

    # Extract continuous solution
    sol = res.x
    theoretical_makespan = round(float(sol[t_max_idx]), 2)
    continuous_alloc: Dict[str, Dict[str, float]] = {}
    integer_alloc: Dict[str, Dict[str, int]] = {}

    for i, r_id in enumerate(rooms):
        continuous_alloc[r_id] = {}
        room_needed = room_populations[r_id]
        raw_vals = []

        for j, e_id in enumerate(exits):
            val = max(0.0, float(sol[i * n_exits + j]))
            continuous_alloc[r_id][e_id] = round(val, 3)
            raw_vals.append(val)

        # Largest remainder method to convert continuous LP results to exact integers
        base_ints = [int(np.floor(v)) for v in raw_vals]
        remainders = [v - b for v, b in zip(raw_vals, base_ints)]
        deficit = room_needed - sum(base_ints)

        if deficit > 0:
            order = np.argsort(remainders)[::-1]
            for idx in order[:deficit]:
                base_ints[idx] += 1

        integer_alloc[r_id] = {e_id: base_ints[j] for j, e_id in enumerate(exits)}

    return OptimizationResult(
        success=True,
        status_message="Optimal exit allocation found successfully via SciPy HiGHS.",
        allocation_matrix=integer_alloc,
        continuous_allocations=continuous_alloc,
        theoretical_makespan=theoretical_makespan,
    )
