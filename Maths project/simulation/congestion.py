"""
Congestion and queueing dynamics for building exits.
Implements discrete FIFO service queues, bottleneck service rates (μ),
waiting times, and temporal queue length profiles.
"""

from typing import Dict, List, Tuple, Any
import numpy as np


class ExitQueue:
    """Discrete queue at a single exit door."""

    def __init__(self, exit_id: str, service_rate: float):
        self.exit_id = exit_id
        self.service_rate = max(service_rate, 0.01)  # persons/second
        self.agents: List[Any] = []
        self.service_interval = 1.0 / self.service_rate

    def add_agent(self, agent: Any):
        self.agents.append(agent)

    def process_queue(self):
        """
        Sort arriving agents by arrival time and calculate departure times,
        waiting times, and queue positions using First-Come First-Served (FCFS).
        """
        if not self.agents:
            return

        # Sort agents strictly by arrival time
        self.agents.sort(key=lambda a: a.arrival_time)

        last_departure = 0.0
        for idx, agent in enumerate(self.agents):
            agent.queue_position = idx
            # Service starts when agent arrives or when previous person finishes service
            service_start = max(agent.arrival_time, last_departure)
            service_duration = 1.0 / self.service_rate
            departure_time = service_start + service_duration

            # Queue wait time is the time spent standing in queue before service started
            agent.queue_wait_time = round(service_start - agent.arrival_time, 2)
            agent.service_time = round(service_duration, 2)
            # Total evacuation time = departure from exit door + transit to safe zone (approx 1s)
            transit_to_safe = 1.0
            agent.evacuation_time = round(departure_time + transit_to_safe, 2)

            last_departure = departure_time

    def get_queue_length_over_time(self, time_steps: np.ndarray) -> np.ndarray:
        """Calculate number of agents waiting in queue at each timestamp in time_steps."""
        q_lengths = np.zeros(len(time_steps), dtype=int)
        for i, t in enumerate(time_steps):
            count = sum(1 for a in self.agents if a.arrival_time <= t < (a.evacuation_time - 1.0))
            q_lengths[i] = count
        return q_lengths


class CongestionManager:
    """Manages queues across all building exits."""

    def __init__(self, exit_configs: Dict[str, Any]):
        self.queues: Dict[str, ExitQueue] = {
            e_id: ExitQueue(e_id, getattr(cfg, "service_rate", 1.5))
            for e_id, cfg in exit_configs.items()
        }

    def assign_and_process(self, evacuees: List[Any]):
        """Group agents by their chosen exit and compute queue dynamics."""
        # Clear queues
        for q in self.queues.values():
            q.agents.clear()

        # Add to respective queues
        for agent in evacuees:
            if agent.chosen_exit in self.queues:
                self.queues[agent.chosen_exit].add_agent(agent)

        # Process each queue
        for q in self.queues.values():
            q.process_queue()
