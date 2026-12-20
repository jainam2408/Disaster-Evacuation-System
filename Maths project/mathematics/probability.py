"""
Probabilistic exit choice modeling using Multinomial Logit (Softmax) formulation.
Models human bounded rationality, perception of distance, crowd congestion, and disaster hazards.
"""

from typing import Dict, List, Optional
import numpy as np


class ProbabilityExitSelector:
    """
    Multinomial Logit choice model for normal crowd evacuation.
    
    Mathematical Formulation:
    For an evacuee in room i evaluating exit j:
      Cost: C_{ij} = w_d * (d_{ij} / v_mean) + w_q * (Q_j / μ_j) + w_r * Risk_j
      Choice Probability: P_{ij} = exp(-β * C_{ij}) / Σ_k exp(-β * C_{ik})
      
    If exit j is blocked or unavailable: P_{ij} = 0.
    """

    def __init__(
        self,
        weight_distance: float = 1.0,
        weight_queue: float = 0.15,
        weight_risk: float = 2.5,
        beta_rationality: float = 0.25,
    ):
        self.w_d = weight_distance
        self.w_q = weight_queue
        self.w_r = weight_risk
        self.beta = beta_rationality

    def calculate_exit_probabilities(
        self,
        room_id: str,
        distances: Dict[str, float],
        service_rates: Dict[str, float],
        availabilities: Dict[str, bool],
        current_queues: Dict[str, int],
        risk_penalties: Dict[str, float],
        mean_speed: float = 1.2,
    ) -> Dict[str, float]:
        """
        Compute probabilistic exit preference distribution for people in a given room.
        
        Returns:
            Dict[exit_id, probability] where probabilities sum to 1.0 across available exits.
        """
        available_exits = [e for e, avail in availabilities.items() if avail and service_rates.get(e, 0) > 0]

        if not available_exits:
            # All exits are blocked
            return {e: 0.0 for e in availabilities}

        costs = {}
        for exit_id in available_exits:
            dist = distances.get(exit_id, 50.0)
            t_walk = dist / max(mean_speed, 0.1)

            q_len = current_queues.get(exit_id, 0)
            mu = max(service_rates.get(exit_id, 1.0), 0.1)
            t_queue = q_len / mu

            risk = risk_penalties.get(exit_id, 0.0)

            cost = (self.w_d * t_walk) + (self.w_q * t_queue) + (self.w_r * risk)
            costs[exit_id] = cost

        # Compute softmax utilities with numerical stability (subtract min cost)
        min_cost = min(costs.values())
        exp_utilities = {}
        for exit_id, cost in costs.items():
            # Scaled negative cost
            scaled = -self.beta * (cost - min_cost)
            exp_utilities[exit_id] = float(np.exp(scaled))

        sum_exp = sum(exp_utilities.values())
        probs = {}
        for exit_id in availabilities:
            if exit_id in available_exits and sum_exp > 0:
                probs[exit_id] = round(exp_utilities[exit_id] / sum_exp, 5)
            else:
                probs[exit_id] = 0.0

        # Renormalize to ensure exact sum of 1.0
        total_p = sum(probs.values())
        if total_p > 0:
            for k in probs:
                probs[k] /= total_p

        return probs

    def sample_exit(
        self,
        probabilities: Dict[str, float],
        rng: np.random.Generator,
    ) -> Optional[str]:
        """
        Sample an exit given the multinomial probability distribution.
        """
        valid_items = [(k, v) for k, v in probabilities.items() if v > 0]
        if not valid_items:
            return None

        exits, probs = zip(*valid_items)
        probs = np.array(probs, dtype=float)
        probs = probs / probs.sum()  # strictly normalize

        chosen = rng.choice(exits, p=probs)
        return str(chosen)
