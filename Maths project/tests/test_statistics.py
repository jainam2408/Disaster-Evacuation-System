"""
Unit tests for descriptive statistics, metric calculations, and confidence intervals.
"""

import pytest
import numpy as np

from mathematics.statistics import (
    calculate_metrics,
    compare_strategies,
    compute_confidence_interval,
    SimulationMetrics,
)
from simulation.population import Evacuee
from simulation.environment import ExitConfig


def test_calculate_metrics_correctness():
    """Verify descriptive statistics formulas (mean, std, variance, percentiles)."""
    exit_configs = {
        "Exit A": ExitConfig("Exit A", "Exit A", (-15, 0), service_rate=2.0),
        "Exit B": ExitConfig("Exit B", "Exit B", (0, 0), service_rate=2.0),
    }

    # Construct synthetic evacuated cohort
    e1 = Evacuee(1, "Room A", (0, 0), 1.2)
    e1.status = "EVACUATED"
    e1.evacuation_time = 10.0
    e1.queue_wait_time = 2.0
    e1.chosen_exit = "Exit A"

    e2 = Evacuee(2, "Room A", (0, 0), 1.2)
    e2.status = "EVACUATED"
    e2.evacuation_time = 20.0
    e2.queue_wait_time = 4.0
    e2.chosen_exit = "Exit B"

    metrics = calculate_metrics("Test Cohort", [e1, e2], exit_configs)

    assert metrics.total_population == 2
    assert metrics.evacuated_count == 2
    assert metrics.evacuation_rate == 100.0
    assert metrics.mean_evacuation_time == pytest.approx(15.0)
    assert metrics.min_evacuation_time == 10.0
    assert metrics.max_evacuation_time == 20.0
    assert metrics.mean_waiting_time == pytest.approx(3.0)
    assert metrics.max_waiting_time == 4.0
    assert metrics.variance_evacuation_time == pytest.approx(50.0)  # ddof=1: ((10-15)^2 + (20-15)^2) / 1 = 50
    assert metrics.std_evacuation_time == pytest.approx(np.sqrt(50.0), abs=0.01)


def test_compare_strategies_improvements():
    """Verify percentage improvement calculation logic."""
    exit_configs = {"Exit A": ExitConfig("Exit A", "Exit A", (0, 0), 2.0)}

    norm = SimulationMetrics(
        strategy_name="Normal",
        total_population=100,
        evacuated_count=100,
        evacuation_rate=100.0,
        mean_evacuation_time=50.0,
        median_evacuation_time=50.0,
        min_evacuation_time=10.0,
        max_evacuation_time=100.0,
        std_evacuation_time=10.0,
        variance_evacuation_time=100.0,
        mean_waiting_time=20.0,
        max_waiting_time=40.0,
        std_waiting_time=5.0,
        exit_counts={"Exit A": 100},
        exit_utilizations={"Exit A": 80.0},
        evacuation_times=[50.0] * 100,
        waiting_times=[20.0] * 100,
    )

    opt = SimulationMetrics(
        strategy_name="Optimized",
        total_population=100,
        evacuated_count=100,
        evacuation_rate=100.0,
        mean_evacuation_time=35.0,
        median_evacuation_time=35.0,
        min_evacuation_time=10.0,
        max_evacuation_time=60.0,
        std_evacuation_time=8.0,
        variance_evacuation_time=64.0,
        mean_waiting_time=10.0,
        max_waiting_time=20.0,
        std_waiting_time=3.0,
        exit_counts={"Exit A": 100},
        exit_utilizations={"Exit A": 95.0},
        evacuation_times=[35.0] * 100,
        waiting_times=[10.0] * 100,
    )

    comp = compare_strategies(norm, opt)
    # Makespan improvement: (100 - 60) / 100 = 40.0%
    assert comp.makespan_improvement_pct == pytest.approx(40.0)
    # Mean improvement: (50 - 35) / 50 = 30.0%
    assert comp.mean_time_improvement_pct == pytest.approx(30.0)
    # Mean wait improvement: (20 - 10) / 20 = 50.0%
    assert comp.mean_wait_improvement_pct == pytest.approx(50.0)


def test_confidence_interval_formula():
    """Verify sample mean and 95% confidence interval bounds."""
    data = [10.0, 12.0, 11.0, 9.0, 13.0, 10.5, 11.5, 12.5, 9.5, 10.0]
    mean, lower, upper = compute_confidence_interval(data, confidence=0.95)

    arr = np.array(data)
    expected_mean = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))

    assert mean == pytest.approx(expected_mean, abs=0.01)
    assert lower == pytest.approx(expected_mean - 1.96 * se, abs=0.01)
    assert upper == pytest.approx(expected_mean + 1.96 * se, abs=0.01)
