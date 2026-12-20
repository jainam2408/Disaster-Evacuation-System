"""
Statistical calculations and Monte Carlo analysis engine.
Computes sample moments, percentiles, confidence intervals, exit utilizations,
and comparative metrics between evacuation strategies.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import numpy as np


@dataclass
class SimulationMetrics:
    """Summary metrics of a completed evacuation simulation run."""
    strategy_name: str
    total_population: int
    evacuated_count: int
    evacuation_rate: float  # percentage evacuated
    
    # Times (seconds)
    mean_evacuation_time: float
    median_evacuation_time: float
    min_evacuation_time: float
    max_evacuation_time: float  # Makespan
    std_evacuation_time: float
    variance_evacuation_time: float
    
    # Waiting times (seconds)
    mean_waiting_time: float
    max_waiting_time: float
    std_waiting_time: float
    
    # Exit metrics
    exit_counts: Dict[str, int]
    exit_utilizations: Dict[str, float]
    
    # Raw data series for distribution plotting
    evacuation_times: List[float]
    waiting_times: List[float]


def calculate_metrics(
    strategy_name: str,
    evacuees: List[Any],
    exit_configs: Dict[str, Any],
) -> SimulationMetrics:
    """
    Calculate comprehensive descriptive statistics for an evacuation cohort.
    """
    total = len(evacuees)
    if total == 0:
        return SimulationMetrics(
            strategy_name=strategy_name,
            total_population=0,
            evacuated_count=0,
            evacuation_rate=0.0,
            mean_evacuation_time=0.0,
            median_evacuation_time=0.0,
            min_evacuation_time=0.0,
            max_evacuation_time=0.0,
            std_evacuation_time=0.0,
            variance_evacuation_time=0.0,
            mean_waiting_time=0.0,
            max_waiting_time=0.0,
            std_waiting_time=0.0,
            exit_counts={e: 0 for e in exit_configs},
            exit_utilizations={e: 0.0 for e in exit_configs},
            evacuation_times=[],
            waiting_times=[],
        )

    evacuated = [e for e in evacuees if e.status == "EVACUATED"]
    evac_count = len(evacuated)
    evac_rate = (evac_count / total) * 100.0

    if evac_count == 0:
        return SimulationMetrics(
            strategy_name=strategy_name,
            total_population=total,
            evacuated_count=0,
            evacuation_rate=0.0,
            mean_evacuation_time=0.0,
            median_evacuation_time=0.0,
            min_evacuation_time=0.0,
            max_evacuation_time=0.0,
            std_evacuation_time=0.0,
            variance_evacuation_time=0.0,
            mean_waiting_time=0.0,
            max_waiting_time=0.0,
            std_waiting_time=0.0,
            exit_counts={e: 0 for e in exit_configs},
            exit_utilizations={e: 0.0 for e in exit_configs},
            evacuation_times=[],
            waiting_times=[],
        )

    e_times = np.array([e.evacuation_time for e in evacuated], dtype=float)
    w_times = np.array([e.queue_wait_time for e in evacuated], dtype=float)

    mean_e = float(np.mean(e_times))
    median_e = float(np.median(e_times))
    min_e = float(np.min(e_times))
    max_e = float(np.max(e_times))
    var_e = float(np.var(e_times, ddof=1)) if evac_count > 1 else 0.0
    std_e = float(np.std(e_times, ddof=1)) if evac_count > 1 else 0.0

    mean_w = float(np.mean(w_times))
    max_w = float(np.max(w_times))
    std_w = float(np.std(w_times, ddof=1)) if evac_count > 1 else 0.0

    # Exit Counts
    exit_counts = {e: 0 for e in exit_configs}
    for e in evacuees:
        if e.chosen_exit in exit_counts:
            exit_counts[e.chosen_exit] += 1

    # Exit Utilizations: (people served) / (service_rate * max_evac_time)
    exit_utilizations = {}
    for e_name, cfg in exit_configs.items():
        count = exit_counts.get(e_name, 0)
        rate = getattr(cfg, "service_rate", 1.0)
        if rate > 0 and max_e > 0:
            # Theoretical maximum capacity of this exit over the simulation makespan
            max_possible = rate * max_e
            util = min(1.0, count / max_possible) if max_possible > 0 else 0.0
            exit_utilizations[e_name] = round(util * 100.0, 1)
        else:
            exit_utilizations[e_name] = 0.0

    return SimulationMetrics(
        strategy_name=strategy_name,
        total_population=total,
        evacuated_count=evac_count,
        evacuation_rate=round(evac_rate, 1),
        mean_evacuation_time=round(mean_e, 2),
        median_evacuation_time=round(median_e, 2),
        min_evacuation_time=round(min_e, 2),
        max_evacuation_time=round(max_e, 2),
        std_evacuation_time=round(std_e, 2),
        variance_evacuation_time=round(var_e, 2),
        mean_waiting_time=round(mean_w, 2),
        max_waiting_time=round(max_w, 2),
        std_waiting_time=round(std_w, 2),
        exit_counts=exit_counts,
        exit_utilizations=exit_utilizations,
        evacuation_times=[round(x, 2) for x in e_times],
        waiting_times=[round(x, 2) for x in w_times],
    )


@dataclass
class ComparisonSummary:
    """Quantitative comparison between Normal and Optimized strategies."""
    normal_metrics: SimulationMetrics
    optimized_metrics: SimulationMetrics
    
    # Improvements (%): ((Normal - Opt) / Normal) * 100
    makespan_improvement_pct: float
    mean_time_improvement_pct: float
    mean_wait_improvement_pct: float
    
    # Recommendations text
    recommendation_text: str


def compare_strategies(
    normal: SimulationMetrics,
    optimized: SimulationMetrics,
) -> ComparisonSummary:
    """
    Generate comparative analysis and analytical recommendation.
    """
    def calc_pct(norm_val: float, opt_val: float) -> float:
        if norm_val <= 0:
            return 0.0
        return round(((norm_val - opt_val) / norm_val) * 100.0, 2)

    makespan_imp = calc_pct(normal.max_evacuation_time, optimized.max_evacuation_time)
    mean_imp = calc_pct(normal.mean_evacuation_time, optimized.mean_evacuation_time)
    wait_imp = calc_pct(normal.mean_waiting_time, optimized.mean_waiting_time)

    # Automated mathematical recommendation synthesis
    recs = []
    if makespan_imp > 0:
        recs.append(
            f"✅ **Throughput Optimization**: Optimization reduced maximum building clearance time (makespan) by **{makespan_imp}%** "
            f"(from {normal.max_evacuation_time}s down to {optimized.max_evacuation_time}s)."
        )
    elif makespan_imp < 0:
        recs.append(
            f"⚠️ **Balanced Flow**: Optimization maintained equitable exit loading with a slight trade-off in makespan ({abs(makespan_imp)}%)."
        )
    else:
        recs.append("ℹ️ Both strategies achieved equal makespan under the current constraints.")

    if wait_imp > 0:
        recs.append(
            f"⏳ **Queue Reduction**: Average queueing delay fell by **{wait_imp}%** (from {normal.mean_waiting_time}s to {optimized.mean_waiting_time}s)."
        )

    # Check exit imbalance in normal
    counts_norm = list(normal.exit_counts.values())
    counts_opt = list(optimized.exit_counts.values())
    if len(counts_norm) > 1:
        norm_disparity = max(counts_norm) - min(counts_norm)
        opt_disparity = max(counts_opt) - min(counts_opt)
        if norm_disparity > opt_disparity:
            recs.append(
                f"🔀 **Bottleneck Mitigation**: Unassisted evacuation concentrated crowds into bottlenecks (range {norm_disparity} people), "
                f"whereas the LP solver distributed evacuees across available exits (range reduced to {opt_disparity} people)."
            )

    recommendation_text = "\n\n".join(recs)

    return ComparisonSummary(
        normal_metrics=normal,
        optimized_metrics=optimized,
        makespan_improvement_pct=makespan_imp,
        mean_time_improvement_pct=mean_imp,
        mean_wait_improvement_pct=wait_imp,
        recommendation_text=recommendation_text,
    )


@dataclass
class MonteCarloSummary:
    """Statistical summary of multiple stochastic simulation iterations."""
    n_runs: int
    normal_makespans: List[float]
    optimized_makespans: List[float]
    normal_mean_times: List[float]
    optimized_mean_times: List[float]
    
    # 95% Confidence Intervals: (mean, lower, upper)
    normal_ci_makespan: Tuple[float, float, float]
    optimized_ci_makespan: Tuple[float, float, float]
    normal_ci_mean_time: Tuple[float, float, float]
    optimized_ci_mean_time: Tuple[float, float, float]
    
    average_improvement_pct: float


def compute_confidence_interval(data: List[float], confidence: float = 0.95) -> Tuple[float, float, float]:
    """Calculate sample mean and (lower, upper) confidence interval bounds."""
    arr = np.array(data, dtype=float)
    n = len(arr)
    if n < 2:
        val = float(arr[0]) if n == 1 else 0.0
        return (val, val, val)

    mean = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / np.sqrt(n))
    z = 1.96  # for 95% CI
    return (round(mean, 2), round(mean - z * se, 2), round(mean + z * se, 2))
