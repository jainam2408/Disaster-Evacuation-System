"""
Simulation Engine orchestrating the building environment, population,
disaster conditions, probabilistic normal evacuation, and LP-optimized evacuation.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from simulation.environment import BuildingEnvironment, ExitConfig
from simulation.population import Evacuee
from simulation.movement import compute_path_waypoints, get_agent_state_at_time
from simulation.congestion import CongestionManager
from simulation.disaster import DisasterConfig, apply_disaster_to_environment
from mathematics.probability import ProbabilityExitSelector
from mathematics.optimization import solve_evacuation_optimization, OptimizationResult
from mathematics.statistics import calculate_metrics, compare_strategies, SimulationMetrics, ComparisonSummary


@dataclass
class SimulationResult:
    """Complete bundle of normal and optimized simulation outcomes."""
    normal_evacuees: List[Evacuee]
    optimized_evacuees: List[Evacuee]
    normal_metrics: SimulationMetrics
    optimized_metrics: SimulationMetrics
    comparison: ComparisonSummary
    optimization_details: OptimizationResult
    disaster_description: str
    environment: BuildingEnvironment
    disaster_config: DisasterConfig
    # Pre-computed animation frames: list of dicts {timestamp, agents: [{id, x, y, status}]}
    animation_frames_normal: List[Dict[str, Any]]
    animation_frames_optimized: List[Dict[str, Any]]


class EvacuationSimulator:
    """Main simulation coordinator."""

    def __init__(
        self,
        environment: Optional[BuildingEnvironment] = None,
        disaster: Optional[DisasterConfig] = None,
    ):
        self.env = environment or BuildingEnvironment()
        self.disaster = disaster or DisasterConfig()
        self.prob_selector = ProbabilityExitSelector()

    def run_full_comparison(
        self,
        evacuee_cohort: List[Evacuee],
        random_seed: int = 42,
    ) -> SimulationResult:
        """
        Execute both Normal (probabilistic/unassisted) and Optimized (LP-guided)
        evacuation on an identical agent population cohort.
        """
        rng = np.random.default_rng(random_seed)

        # 1. Apply disaster impacts to environment exits
        env_copy = deepcopy(self.env)
        env_copy.exits, disaster_desc = apply_disaster_to_environment(self.disaster, env_copy.exits)

        # 2. Check for available exits
        available_exits = [
            e for e, cfg in env_copy.exits.items() 
            if cfg.available and cfg.service_rate > 0
        ]

        # Duplicate cohorts for pure side-by-side fairness
        normal_cohort = [e.copy() for e in evacuee_cohort]
        optimized_cohort = [e.copy() for e in evacuee_cohort]

        # 3. Simulate Normal Evacuation
        self._simulate_normal(normal_cohort, env_copy, rng)
        normal_metrics = calculate_metrics("Normal Evacuation", normal_cohort, env_copy.exits)

        # 4. Solve Optimization
        room_populations = {}
        for r_name in env_copy.rooms:
            room_populations[r_name] = sum(1 for e in optimized_cohort if e.initial_room == r_name)

        dist_matrix = env_copy.get_distance_matrix()
        opt_res = solve_evacuation_optimization(
            room_populations=room_populations,
            distance_matrix=dist_matrix,
            exit_configs=env_copy.exits,
            mean_speed=1.2,
        )

        # 5. Simulate Optimized Evacuation
        self._simulate_optimized(optimized_cohort, env_copy, opt_res)
        optimized_metrics = calculate_metrics("Optimized Evacuation", optimized_cohort, env_copy.exits)

        # 6. Statistical Comparison
        comparison = compare_strategies(normal_metrics, optimized_metrics)

        # 7. Generate Animation Frames
        frames_norm = self._generate_animation_frames(normal_cohort, max_time=normal_metrics.max_evacuation_time)
        frames_opt = self._generate_animation_frames(optimized_cohort, max_time=optimized_metrics.max_evacuation_time)

        return SimulationResult(
            normal_evacuees=normal_cohort,
            optimized_evacuees=optimized_cohort,
            normal_metrics=normal_metrics,
            optimized_metrics=optimized_metrics,
            comparison=comparison,
            optimization_details=opt_res,
            disaster_description=disaster_desc,
            environment=env_copy,
            disaster_config=deepcopy(self.disaster),
            animation_frames_normal=frames_norm,
            animation_frames_optimized=frames_opt,
        )

    def _simulate_normal(
        self,
        cohort: List[Evacuee],
        env: BuildingEnvironment,
        rng: np.random.Generator,
    ):
        """Execute probabilistic exit choice and queueing for normal evacuation."""
        availabilities = {e: cfg.available for e, cfg in env.exits.items()}
        service_rates = {e: cfg.service_rate for e, cfg in env.exits.items()}
        risk_penalties = {e: cfg.delay_penalty for e, cfg in env.exits.items()}

        dist_matrix = env.get_distance_matrix()

        # Dynamic queue counts tracking perceived queueing
        current_queues = {e: 0 for e in env.exits}

        for agent in cohort:
            r_name = agent.initial_room
            distances = dist_matrix[r_name]

            # Calculate multinomial logit choice probabilities
            probs = self.prob_selector.calculate_exit_probabilities(
                room_id=r_name,
                distances=distances,
                service_rates=service_rates,
                availabilities=availabilities,
                current_queues=current_queues,
                risk_penalties=risk_penalties,
                mean_speed=agent.walking_speed,
            )

            chosen_exit = self.prob_selector.sample_exit(probs, rng)

            if chosen_exit is None:
                # No route available
                agent.status = "BLOCKED"
                agent.evacuation_time = float("inf")
                continue

            agent.chosen_exit = chosen_exit
            current_queues[chosen_exit] += 1

            # Path planning
            path_nodes = env.get_shortest_path(r_name, chosen_exit)
            # Append safe zone
            safe_node = f"safe_{chosen_exit[-1]}"
            if safe_node in env.graph:
                path_nodes.append(safe_node)

            waypoints, total_dist = compute_path_waypoints(
                agent.current_location,
                path_nodes,
                env.graph.nodes,
            )
            agent.path_nodes = path_nodes
            agent.path_coords = waypoints
            agent.walking_distance = total_dist

            # Kinematics
            t_walk = total_dist / max(agent.walking_speed, 0.1)
            # Add disaster delay penalty if near hazard
            hazard_delay = env.exits[chosen_exit].delay_penalty
            agent.hazard_delay = hazard_delay
            agent.walking_time = round(t_walk + hazard_delay, 2)
            agent.arrival_time = agent.walking_time

        # Process discrete exit queues
        congest_mgr = CongestionManager(env.exits)
        congest_mgr.assign_and_process(cohort)

        # Mark successfully evacuated agents
        for agent in cohort:
            if agent.chosen_exit and agent.evacuation_time < float("inf"):
                agent.status = "EVACUATED"

    def _simulate_optimized(
        self,
        cohort: List[Evacuee],
        env: BuildingEnvironment,
        opt_res: OptimizationResult,
    ):
        """Execute LP-assigned exit routing and queueing for optimized evacuation."""
        if not opt_res.success:
            for agent in cohort:
                agent.status = "BLOCKED"
                agent.evacuation_time = float("inf")
            return

        # Prepare allocations queue per room
        # allocation_matrix: {room_id: {exit_id: count}}
        alloc_queues = {}
        for r_name, exit_counts in opt_res.allocation_matrix.items():
            alloc_queues[r_name] = []
            for exit_id, count in exit_counts.items():
                alloc_queues[r_name].extend([exit_id] * count)

        # Assign agents strictly according to optimal LP allocations
        for agent in cohort:
            r_name = agent.initial_room
            if alloc_queues.get(r_name):
                chosen_exit = alloc_queues[r_name].pop(0)
            else:
                # Fallback to any available exit
                available = [e for e, c in env.exits.items() if c.available]
                chosen_exit = available[0] if available else None

            if chosen_exit is None:
                agent.status = "BLOCKED"
                agent.evacuation_time = float("inf")
                continue

            agent.chosen_exit = chosen_exit

            # Path planning
            path_nodes = env.get_shortest_path(r_name, chosen_exit)
            safe_node = f"safe_{chosen_exit[-1]}"
            if safe_node in env.graph:
                path_nodes.append(safe_node)

            waypoints, total_dist = compute_path_waypoints(
                agent.current_location,
                path_nodes,
                env.graph.nodes,
            )
            agent.path_nodes = path_nodes
            agent.path_coords = waypoints
            agent.walking_distance = total_dist

            # Kinematics
            t_walk = total_dist / max(agent.walking_speed, 0.1)
            hazard_delay = env.exits[chosen_exit].delay_penalty
            agent.hazard_delay = hazard_delay
            agent.walking_time = round(t_walk + hazard_delay, 2)
            agent.arrival_time = agent.walking_time

        # Process discrete exit queues
        congest_mgr = CongestionManager(env.exits)
        congest_mgr.assign_and_process(cohort)

        # Mark successfully evacuated agents
        for agent in cohort:
            if agent.chosen_exit and agent.evacuation_time < float("inf"):
                agent.status = "EVACUATED"

    def _generate_animation_frames(
        self,
        cohort: List[Evacuee],
        max_time: float,
        step: float = 1.0,
    ) -> List[Dict[str, Any]]:
        """Pre-compute agent coordinates for visual simulation animation."""
        if max_time <= 0 or max_time == float("inf"):
            max_time = 30.0

        # Sample timestamps evenly (up to ~60 frames for snappy UI performance)
        total_span = max_time + 2.0
        n_frames = min(60, max(15, int(total_span / step)))
        timestamps = np.linspace(0.0, total_span, n_frames)

        frames = []
        for t in timestamps:
            t_val = round(float(t), 1)
            agent_data = []
            evac_count = 0
            for a in cohort:
                pos, st = get_agent_state_at_time(a, t_val)
                if st == "EVACUATED":
                    evac_count += 1
                agent_data.append({
                    "id": a.agent_id,
                    "room": a.initial_room,
                    "x": pos[0],
                    "y": pos[1],
                    "status": st,
                    "exit": a.chosen_exit or "None",
                })

            frames.append({
                "time": t_val,
                "evacuated": evac_count,
                "remaining": len(cohort) - evac_count,
                "agents": agent_data,
            })

        return frames
