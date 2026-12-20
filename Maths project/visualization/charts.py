"""
Analytical Plotly charts for comparative evacuation metrics, exit utilizations,
temporal progress curves, and probability distributions.
"""

from typing import Dict, List, Optional, Tuple, Any
import plotly.graph_objects as go
import plotly.express as px
import numpy as np

from mathematics.statistics import SimulationMetrics, ComparisonSummary, MonteCarloSummary


def create_time_comparison_chart(comparison: ComparisonSummary) -> go.Figure:
    """Grouped bar chart comparing Makespan and Mean Evacuation Times."""
    norm = comparison.normal_metrics
    opt = comparison.optimized_metrics

    categories = ["Max Time (Makespan)", "Mean Evacuation Time", "Mean Queue Wait Time"]
    norm_vals = [norm.max_evacuation_time, norm.mean_evacuation_time, norm.mean_waiting_time]
    opt_vals = [opt.max_evacuation_time, opt.mean_evacuation_time, opt.mean_waiting_time]

    fig = go.Figure(data=[
        go.Bar(
            name="Normal Evacuation",
            x=categories,
            y=norm_vals,
            marker_color="#e74c3c",
            text=[f"{v:.1f}s" for v in norm_vals],
            textposition="auto",
        ),
        go.Bar(
            name="Optimized Evacuation",
            x=categories,
            y=opt_vals,
            marker_color="#27ae60",
            text=[f"{v:.1f}s" for v in opt_vals],
            textposition="auto",
        ),
    ])

    fig.update_layout(
        title="<b>Evacuation Time Comparison (Normal vs. Optimized)</b>",
        barmode="group",
        yaxis=dict(title="Time (seconds)", showgrid=True, gridcolor="#f0f2f5"),
        plot_bgcolor="#ffffff",
        height=380,
        margin=dict(l=30, r=30, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def create_exit_utilization_chart(comparison: ComparisonSummary) -> go.Figure:
    """Grouped bar chart showing exit load and utilization percentage."""
    norm = comparison.normal_metrics
    opt = comparison.optimized_metrics

    exits = list(norm.exit_utilizations.keys())
    norm_utils = [norm.exit_utilizations.get(e, 0.0) for e in exits]
    opt_utils = [opt.exit_utilizations.get(e, 0.0) for e in exits]

    norm_counts = [norm.exit_counts.get(e, 0) for e in exits]
    opt_counts = [opt.exit_counts.get(e, 0) for e in exits]

    fig = go.Figure(data=[
        go.Bar(
            name="Normal Utilization (%)",
            x=exits,
            y=norm_utils,
            marker_color="#e67e22",
            text=[f"{u:.1f}% ({c}p)" for u, c in zip(norm_utils, norm_counts)],
            textposition="auto",
        ),
        go.Bar(
            name="Optimized Utilization (%)",
            x=exits,
            y=opt_utils,
            marker_color="#2980b9",
            text=[f"{u:.1f}% ({c}p)" for u, c in zip(opt_utils, opt_counts)],
            textposition="auto",
        ),
    ])

    fig.update_layout(
        title="<b>Exit Capacity Utilization & Headcount Allocation</b>",
        barmode="group",
        yaxis=dict(title="Utilization (%)", range=[0, 115], showgrid=True, gridcolor="#f0f2f5"),
        plot_bgcolor="#ffffff",
        height=380,
        margin=dict(l=30, r=30, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def create_progress_curve_chart(
    normal_times: List[float],
    opt_times: List[float],
    total_population: int,
) -> go.Figure:
    """Cumulative evacuation progress curve over time (S-curve)."""
    fig = go.Figure()

    if normal_times:
        s_norm = np.sort(normal_times)
        cum_norm = np.arange(1, len(s_norm) + 1)
        # Prepend 0 at t=0
        t_norm = np.concatenate(([0.0], s_norm))
        c_norm = np.concatenate(([0], cum_norm))
        fig.add_trace(go.Scatter(
            x=t_norm,
            y=c_norm,
            mode="lines",
            name="Normal Strategy",
            line=dict(color="#e74c3c", width=3),
        ))

    if opt_times:
        s_opt = np.sort(opt_times)
        cum_opt = np.arange(1, len(s_opt) + 1)
        t_opt = np.concatenate(([0.0], s_opt))
        c_opt = np.concatenate(([0], cum_opt))
        fig.add_trace(go.Scatter(
            x=t_opt,
            y=c_opt,
            mode="lines",
            name="Optimized Strategy",
            line=dict(color="#27ae60", width=3),
        ))

    # Reference total population line
    fig.add_hline(
        y=total_population,
        line_dash="dash",
        line_color="#7f8c8d",
        annotation_text=f"Total: {total_population}",
    )

    fig.update_layout(
        title="<b>Cumulative Evacuation Progress (Egress Efficacy)</b>",
        xaxis=dict(title="Time Elapsed (seconds)", showgrid=True, gridcolor="#f0f2f5"),
        yaxis=dict(title="Cumulative Evacuated Persons", showgrid=True, gridcolor="#f0f2f5"),
        plot_bgcolor="#ffffff",
        height=380,
        margin=dict(l=30, r=30, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def create_distribution_histogram(
    normal_times: List[float],
    opt_times: List[float],
) -> go.Figure:
    """Histogram comparing the frequency distribution of individual evacuation times."""
    fig = go.Figure()

    if normal_times:
        fig.add_trace(go.Histogram(
            x=normal_times,
            name="Normal Evacuation",
            opacity=0.6,
            marker_color="#e74c3c",
            nbinsx=25,
        ))

    if opt_times:
        fig.add_trace(go.Histogram(
            x=opt_times,
            name="Optimized Evacuation",
            opacity=0.6,
            marker_color="#27ae60",
            nbinsx=25,
        ))

    fig.update_layout(
        title="<b>Distribution of Individual Evacuation Times</b>",
        barmode="overlay",
        xaxis=dict(title="Evacuation Time (seconds)", showgrid=True, gridcolor="#f0f2f5"),
        yaxis=dict(title="Number of Evacuees", showgrid=True, gridcolor="#f0f2f5"),
        plot_bgcolor="#ffffff",
        height=380,
        margin=dict(l=30, r=30, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def create_waiting_time_box_chart(
    normal_waits: List[float],
    opt_waits: List[float],
) -> go.Figure:
    """Box plot comparison of queue waiting times."""
    fig = go.Figure()

    if normal_waits:
        fig.add_trace(go.Box(
            y=normal_waits,
            name="Normal Evacuation",
            marker_color="#e67e22",
            boxmean=True,
        ))

    if opt_waits:
        fig.add_trace(go.Box(
            y=opt_waits,
            name="Optimized Evacuation",
            marker_color="#2980b9",
            boxmean=True,
        ))

    fig.update_layout(
        title="<b>Queue Waiting Time Dispersion (Boxplot & Mean)</b>",
        yaxis=dict(title="Waiting Time in Queue (seconds)", showgrid=True, gridcolor="#f0f2f5"),
        plot_bgcolor="#ffffff",
        height=380,
        margin=dict(l=30, r=30, t=50, b=30),
    )
    return fig


def create_monte_carlo_chart(mc_summary: MonteCarloSummary) -> go.Figure:
    """Plot distribution of makespans across Monte Carlo runs with confidence intervals."""
    fig = go.Figure()

    fig.add_trace(go.Histogram(
        x=mc_summary.normal_makespans,
        name="Normal Makespans",
        marker_color="#e74c3c",
        opacity=0.6,
        nbinsx=15,
    ))

    fig.add_trace(go.Histogram(
        x=mc_summary.optimized_makespans,
        name="Optimized Makespans",
        marker_color="#27ae60",
        opacity=0.6,
        nbinsx=15,
    ))

    # Add vertical lines for 95% Confidence Interval means
    norm_mean = mc_summary.normal_ci_makespan[0]
    opt_mean = mc_summary.optimized_ci_makespan[0]

    fig.add_vline(
        x=norm_mean,
        line_width=2.5,
        line_dash="dash",
        line_color="#c0392b",
        annotation_text=f"Norm Mean: {norm_mean}s",
    )
    fig.add_vline(
        x=opt_mean,
        line_width=2.5,
        line_dash="dash",
        line_color="#1e8449",
        annotation_text=f"Opt Mean: {opt_mean}s",
    )

    fig.update_layout(
        title=f"<b>Monte Carlo Simulation Results ({mc_summary.n_runs} Iterations)</b>",
        barmode="overlay",
        xaxis=dict(title="Maximum Evacuation Time / Makespan (seconds)", showgrid=True, gridcolor="#f0f2f5"),
        yaxis=dict(title="Frequency", showgrid=True, gridcolor="#f0f2f5"),
        plot_bgcolor="#ffffff",
        height=400,
        margin=dict(l=30, r=30, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig
