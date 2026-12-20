"""
Mathematical Disaster Evacuation Simulator for Optimizing Emergency Escape Strategies
Interactive Streamlit College Mathematics Software Project.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from copy import deepcopy

# Simulation and Math modules
from simulation.environment import BuildingEnvironment, ExitConfig
from simulation.population import generate_population
from simulation.disaster import DisasterConfig
from simulation.engine import EvacuationSimulator, SimulationResult
from mathematics.statistics import compute_confidence_interval, MonteCarloSummary
from visualization.map import create_building_map
from visualization.charts import (
    create_time_comparison_chart,
    create_exit_utilization_chart,
    create_progress_curve_chart,
    create_distribution_histogram,
    create_waiting_time_box_chart,
    create_monte_carlo_chart,
)
from scenarios.presets import PRESET_SCENARIOS

# ==============================================================================
# Page Configuration & Styling
# ==============================================================================
st.set_page_config(
    page_title="Disaster Evacuation Simulator | Math Optimization",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Academic Theme CSS
st.markdown("""
<style>
    .main-title {
        font-family: 'Segoe UI', Helvetica, Arial, sans-serif;
        font-size: 2.1rem;
        font-weight: 700;
        color: #1a252f;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #566573;
        margin-bottom: 1.5rem;
    }
    .kpi-card {
        background-color: #ffffff;
        border-radius: 8px;
        padding: 16px 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        border: 1px solid #eaeded;
        text-align: center;
    }
    .kpi-title {
        font-size: 0.85rem;
        font-weight: 600;
        color: #7f8c8d;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .kpi-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #2c3e50;
        margin: 4px 0;
    }
    .kpi-badge-good {
        font-size: 0.8rem;
        font-weight: 600;
        color: #27ae60;
        background-color: #eafaf1;
        padding: 3px 8px;
        border-radius: 12px;
    }
    .kpi-badge-alert {
        font-size: 0.8rem;
        font-weight: 600;
        color: #e74c3c;
        background-color: #fdedec;
        padding: 3px 8px;
        border-radius: 12px;
    }
    .badge-normal {
        background-color: #fdedec;
        color: #c0392b;
        font-weight: bold;
        padding: 4px 8px;
        border-radius: 4px;
    }
    .badge-opt {
        background-color: #eafaf1;
        color: #27ae60;
        font-weight: bold;
        padding: 4px 8px;
        border-radius: 4px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.95rem;
        padding-top: 10px;
        padding-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# Session State Initialization
# ==============================================================================
if "simulation_result" not in st.session_state:
    st.session_state.simulation_result = None
if "monte_carlo_result" not in st.session_state:
    st.session_state.monte_carlo_result = None
if "selected_preset" not in st.session_state:
    st.session_state.selected_preset = "Scenario 1: Standard Balanced Office (Baseline)"

# ==============================================================================
# Header
# ==============================================================================
st.markdown('<div class="main-title">Mathematical Disaster Evacuation Simulator</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title"><b>Optimizing Emergency Escape Strategies</b> using '
    'Probability, Discrete Queueing Theory, and SciPy HiGHS Linear Programming</div>',
    unsafe_allow_html=True
)

# ==============================================================================
# Sidebar Configuration
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Simulation Parameters")

    # Preset Selector
    preset_names = list(PRESET_SCENARIOS.keys())
    chosen_preset_name = st.selectbox(
        "Load Preset Scenario",
        options=preset_names,
        index=0,
        help="Quickly load preconfigured operational disaster conditions and crowd configurations.",
    )
    preset_data = PRESET_SCENARIOS[chosen_preset_name]
    st.caption(f"ℹ️ *{preset_data['description']}*")

    st.markdown("---")

    # Population Settings
    st.subheader("👥 Population")
    total_pop = st.number_input(
        "Total Population",
        min_value=10,
        max_value=2000,
        value=preset_data["total_population"],
        step=25,
        help="Total number of occupants to be evacuated from the facility.",
    )

    st.markdown("**Room Proportions (%)**")
    col_r1, col_r2, col_r3 = st.columns(3)
    with col_r1:
        pct_a = st.number_input("Room A", min_value=0.0, max_value=100.0, value=float(preset_data["room_distribution"]["Room A"]), step=5.0)
    with col_r2:
        pct_b = st.number_input("Room B", min_value=0.0, max_value=100.0, value=float(preset_data["room_distribution"]["Room B"]), step=5.0)
    with col_r3:
        pct_c = st.number_input("Room C", min_value=0.0, max_value=100.0, value=float(preset_data["room_distribution"]["Room C"]), step=5.0)

    sum_pct = pct_a + pct_b + pct_c
    distribution_valid = abs(sum_pct - 100.0) < 0.1

    if not distribution_valid:
        st.error(f"❌ Distribution sum is **{sum_pct:.1f}%**! Percentages must sum to exactly **100%**.")
    else:
        st.success(f"✓ Valid room split: {pct_a:.0f}% / {pct_b:.0f}% / {pct_c:.0f}%")

    st.markdown("---")

    # Kinematics & Walking Speed
    st.subheader("🏃 Mobility & Speeds")
    speed_mode = st.selectbox(
        "Base Walking Speed",
        options=["Normal", "Fast", "Slow", "Custom"],
        index=["Normal", "Fast", "Slow"].index(preset_data["speed_category"]) if preset_data["speed_category"] in ["Normal", "Fast", "Slow"] else 0,
        help="Baseline velocity of pedestrians before stochastic variation.",
    )
    if speed_mode == "Custom":
        mean_speed = st.slider("Mean Velocity (m/s)", 0.4, 2.2, 1.2, 0.1)
    else:
        speed_defaults = {"Normal": 1.2, "Fast": 1.5, "Slow": 0.8}
        mean_speed = speed_defaults[speed_mode]
        st.caption(f"Velocity: **{mean_speed:.1f} m/s** (with Gaussian $\\sigma = 0.1$ m/s)")

    st.markdown("---")

    # Exit Configuration
    st.subheader("🚪 Exit Capacities & Throughputs")
    st.caption("Throughput $\\mu$ (people/sec) dictates queue clearance rate.")

    exit_configs = {}
    preset_exits = preset_data["exit_configs"]

    for e_name in ["Exit A", "Exit B", "Exit C"]:
        with st.expander(f"{e_name} Settings", expanded=(e_name == "Exit B")):
            col_e1, col_e2 = st.columns(2)
            default_avail = preset_exits[e_name]["available"]
            default_rate = preset_exits[e_name]["service_rate"]
            with col_e1:
                e_avail = st.checkbox("Available", value=default_avail, key=f"avail_{e_name}")
            with col_e2:
                e_rate = st.number_input(
                    "Service μ (p/s)",
                    min_value=0.1 if e_avail else 0.0,
                    max_value=10.0,
                    value=float(default_rate) if e_avail else 0.0,
                    step=0.2,
                    key=f"rate_{e_name}",
                    disabled=not e_avail,
                )
            exit_configs[e_name] = ExitConfig(
                exit_id=e_name,
                name=f"{e_name}",
                location=(-15.0 if "A" in e_name else (0.0 if "B" in e_name else 15.0), 0.0),
                service_rate=e_rate if e_avail else 0.0,
                available=e_avail,
            )

    st.markdown("---")

    # Disaster Configuration
    st.subheader("⚠️ Disaster Environment")
    disaster_preset = preset_data["disaster"]
    d_type = st.selectbox(
        "Disaster Scenario",
        options=["No Disaster", "Fire", "Flood", "Blocked Exit"],
        index=["No Disaster", "Fire", "Flood", "Blocked Exit"].index(disaster_preset["disaster_type"]),
    )
    d_sev = st.select_slider(
        "Disaster Severity",
        options=["Low", "Medium", "High"],
        value=disaster_preset["severity"],
        disabled=(d_type == "No Disaster"),
    )
    d_target = st.selectbox(
        "Impact Location",
        options=["Exit B", "Exit A", "Exit C"],
        index=0,
        disabled=(d_type == "No Disaster"),
    )

    disaster_cfg = DisasterConfig(
        disaster_type=d_type,
        severity=d_sev,
        target_exit=d_target,
    )

    st.markdown("---")
    sim_seed = st.number_input("Random Seed", min_value=0, max_value=99999, value=42, step=1)

    # Action Buttons
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        run_sim = st.button("🚀 RUN SIMULATION", type="primary", use_container_width=True, disabled=not distribution_valid)
    with col_btn2:
        reset_sim = st.button("🔄 RESET", use_container_width=True)

if reset_sim:
    st.session_state.simulation_result = None
    st.session_state.monte_carlo_result = None
    st.rerun()

# ==============================================================================
# Simulation Execution Trigger
# ==============================================================================
if run_sim and distribution_valid:
    with st.spinner("Executing Mathematical Evacuation Simulation & HiGHS LP Solver..."):
        # 1. Environment
        env = BuildingEnvironment(exit_configs=exit_configs)

        # 2. Population
        room_dist = {"Room A": pct_a, "Room B": pct_b, "Room C": pct_c}
        cohort = generate_population(
            total_population=total_pop,
            room_distribution=room_dist,
            speed_category=speed_mode,
            base_speed=mean_speed,
            random_seed=sim_seed,
        )

        # 3. Engine Run
        engine = EvacuationSimulator(environment=env, disaster=disaster_cfg)
        sim_res = engine.run_full_comparison(cohort, random_seed=sim_seed)
        st.session_state.simulation_result = sim_res
        st.session_state.monte_carlo_result = None  # Reset MC until explicitly triggered

# ==============================================================================
# Main Dashboard Tabs
# ==============================================================================
tab_sim, tab_results, tab_math, tab_mc, tab_config, tab_about = st.tabs([
    "🏠 Simulation",
    "📊 Results",
    "🧮 Mathematics",
    "📈 Multiple Simulations",
    "⚙️ Configuration",
    "ℹ️ About",
])

sim_data: SimulationResult = st.session_state.simulation_result

# ------------------------------------------------------------------------------
# TAB 1: SIMULATION
# ------------------------------------------------------------------------------
with tab_sim:
    if sim_data is None:
        st.info("👋 Welcome to the **Mathematical Disaster Evacuation Simulator**. Configure your building and disaster settings on the left sidebar and click **'RUN SIMULATION'** to begin.")
        
        # Display static empty floor plan
        env_preview = BuildingEnvironment(exit_configs=exit_configs)
        fig_preview = create_building_map(
            agents_data=None,
            disaster_config=disaster_cfg,
            exit_configs=exit_configs,
            title="Building Architectural Layout Preview",
        )
        st.plotly_chart(fig_preview, use_container_width=True)

    else:
        # Status Banner
        st.success(f"Simulation Computed: {sim_data.disaster_description}")

        # Top KPI Quick Stats
        kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
        with kpi_col1:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">Total Headcount</div>
                <div class="kpi-value">{sim_data.normal_metrics.total_population}</div>
                <span class="kpi-badge-good">100% Tracked</span>
            </div>
            """, unsafe_allow_html=True)
        with kpi_col2:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">Normal Makespan</div>
                <div class="kpi-value" style="color: #e74c3c;">{sim_data.normal_metrics.max_evacuation_time}s</div>
                <span class="kpi-badge-alert">Bottleneck Time</span>
            </div>
            """, unsafe_allow_html=True)
        with kpi_col3:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">Optimized Makespan</div>
                <div class="kpi-value" style="color: #27ae60;">{sim_data.optimized_metrics.max_evacuation_time}s</div>
                <span class="kpi-badge-good">LP Global Optimum</span>
            </div>
            """, unsafe_allow_html=True)
        with kpi_col4:
            imp = sim_data.comparison.makespan_improvement_pct
            badge_cls = "kpi-badge-good" if imp >= 0 else "kpi-badge-alert"
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">Makespan Improvement</div>
                <div class="kpi-value" style="color: {'#27ae60' if imp >= 0 else '#e74c3c'};">{imp:+0.1f}%</div>
                <span class="{badge_cls}">Time Reduction</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Interactive Playback Controls
        ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2, 3, 2])
        with ctrl_col1:
            view_strategy = st.radio(
                "Display Strategy:",
                ["Normal Evacuation", "Optimized Evacuation"],
                horizontal=True,
            )
        
        frames = (
            sim_data.animation_frames_normal 
            if view_strategy == "Normal Evacuation" 
            else sim_data.animation_frames_optimized
        )

        with ctrl_col2:
            max_t = frames[-1]["time"] if frames else 10.0
            t_selected = st.slider(
                "⏱️ Timeline Scrub (seconds):",
                min_value=0.0,
                max_value=float(max_t),
                value=float(max_t / 2.0),
                step=float(frames[1]["time"] - frames[0]["time"]) if len(frames) > 1 else 0.5,
            )

        # Find closest frame
        closest_frame = min(frames, key=lambda f: abs(f["time"] - t_selected))
        with ctrl_col3:
            st.metric(
                label=f"Clock @ {closest_frame['time']:.1f}s",
                value=f"{closest_frame['evacuated']} Safe",
                delta=f"-{closest_frame['remaining']} In Building",
            )

        # Render Map for Current Timestamp
        map_title = f"{view_strategy} @ Time t = {closest_frame['time']:.1f}s"
        fig_map = create_building_map(
            agents_data=closest_frame["agents"],
            disaster_config=sim_data.disaster_config,
            exit_configs=sim_data.environment.exits,
            title=map_title,
        )
        st.plotly_chart(fig_map, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 2: RESULTS
# ------------------------------------------------------------------------------
with tab_results:
    if sim_data is None:
        st.warning("⚠️ No simulation has been run yet. Configure sidebar parameters and click **'RUN SIMULATION'**.")
    else:
        st.subheader("📊 Comparative Statistical Results")

        # Analytical Recommendation Alert
        st.info(sim_data.comparison.recommendation_text)

        # Side by Side KPI Cards
        st.markdown("### Metric Comparison: Normal vs. LP Optimized")
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)

        with col_m1:
            st.metric(
                label="Maximum Evacuation Time (Makespan)",
                value=f"{sim_data.optimized_metrics.max_evacuation_time:.1f} s",
                delta=f"{sim_data.comparison.makespan_improvement_pct:+.1f}% vs Normal ({sim_data.normal_metrics.max_evacuation_time:.1f}s)",
                delta_color="normal",
            )
        with col_m2:
            st.metric(
                label="Mean Evacuation Time",
                value=f"{sim_data.optimized_metrics.mean_evacuation_time:.1f} s",
                delta=f"{sim_data.comparison.mean_time_improvement_pct:+.1f}% vs Normal ({sim_data.normal_metrics.mean_evacuation_time:.1f}s)",
                delta_color="normal",
            )
        with col_m3:
            st.metric(
                label="Mean Queue Wait Time",
                value=f"{sim_data.optimized_metrics.mean_waiting_time:.1f} s",
                delta=f"{sim_data.comparison.mean_wait_improvement_pct:+.1f}% vs Normal ({sim_data.normal_metrics.mean_waiting_time:.1f}s)",
                delta_color="normal",
            )
        with col_m4:
            st.metric(
                label="Evacuation Success Rate",
                value=f"{sim_data.optimized_metrics.evacuation_rate:.1f}%",
                delta=f"{sim_data.optimized_metrics.evacuated_count}/{sim_data.optimized_metrics.total_population} persons",
                delta_color="off",
            )

        st.markdown("---")

        # Plotly Charts Grid
        c_col1, c_col2 = st.columns(2)
        with c_col1:
            st.plotly_chart(create_time_comparison_chart(sim_data.comparison), use_container_width=True)
        with c_col2:
            st.plotly_chart(create_exit_utilization_chart(sim_data.comparison), use_container_width=True)

        c_col3, c_col4 = st.columns(2)
        with c_col3:
            st.plotly_chart(create_progress_curve_chart(
                sim_data.normal_metrics.evacuation_times,
                sim_data.optimized_metrics.evacuation_times,
                sim_data.normal_metrics.total_population,
            ), use_container_width=True)
        with c_col4:
            st.plotly_chart(create_distribution_histogram(
                sim_data.normal_metrics.evacuation_times,
                sim_data.optimized_metrics.evacuation_times,
            ), use_container_width=True)

        st.plotly_chart(create_waiting_time_box_chart(
            sim_data.normal_metrics.waiting_times,
            sim_data.optimized_metrics.waiting_times,
        ), use_container_width=True)

        # Detailed Comparison Table
        st.markdown("### 📋 Detailed Evacuation Statistics Table")
        stats_df = pd.DataFrame([
            {
                "Metric": "Total Population",
                "Normal Evacuation": sim_data.normal_metrics.total_population,
                "Optimized Evacuation": sim_data.optimized_metrics.total_population,
                "Improvement": "0%",
            },
            {
                "Metric": "Evacuated Population",
                "Normal Evacuation": sim_data.normal_metrics.evacuated_count,
                "Optimized Evacuation": sim_data.optimized_metrics.evacuated_count,
                "Improvement": f"{sim_data.optimized_metrics.evacuated_count - sim_data.normal_metrics.evacuated_count:+d}",
            },
            {
                "Metric": "Max Evacuation Time (Makespan)",
                "Normal Evacuation": f"{sim_data.normal_metrics.max_evacuation_time:.2f} s",
                "Optimized Evacuation": f"{sim_data.optimized_metrics.max_evacuation_time:.2f} s",
                "Improvement": f"{sim_data.comparison.makespan_improvement_pct:+.2f}%",
            },
            {
                "Metric": "Mean Evacuation Time",
                "Normal Evacuation": f"{sim_data.normal_metrics.mean_evacuation_time:.2f} s",
                "Optimized Evacuation": f"{sim_data.optimized_metrics.mean_evacuation_time:.2f} s",
                "Improvement": f"{sim_data.comparison.mean_time_improvement_pct:+.2f}%",
            },
            {
                "Metric": "Standard Deviation (Evac Time)",
                "Normal Evacuation": f"{sim_data.normal_metrics.std_evacuation_time:.2f} s",
                "Optimized Evacuation": f"{sim_data.optimized_metrics.std_evacuation_time:.2f} s",
                "Improvement": "-",
            },
            {
                "Metric": "Mean Waiting Time in Queue",
                "Normal Evacuation": f"{sim_data.normal_metrics.mean_waiting_time:.2f} s",
                "Optimized Evacuation": f"{sim_data.optimized_metrics.mean_waiting_time:.2f} s",
                "Improvement": f"{sim_data.comparison.mean_wait_improvement_pct:+.2f}%",
            },
            {
                "Metric": "Max Waiting Time in Queue",
                "Normal Evacuation": f"{sim_data.normal_metrics.max_waiting_time:.2f} s",
                "Optimized Evacuation": f"{sim_data.optimized_metrics.max_waiting_time:.2f} s",
                "Improvement": f"{((sim_data.normal_metrics.max_waiting_time - sim_data.optimized_metrics.max_waiting_time)/max(sim_data.normal_metrics.max_waiting_time, 0.1))*100:+.1f}%",
            },
        ])
        st.dataframe(stats_df, use_container_width=True, hide_index=True)

        # Optimization Allocations Table
        if sim_data.optimization_details.success:
            st.markdown("### 🔀 LP Solver Exit Allocations (SciPy HiGHS)")
            alloc_records = []
            for r_id, exit_map in sim_data.optimization_details.allocation_matrix.items():
                row = {"Room": r_id}
                row.update(exit_map)
                row["Total Allocated"] = sum(exit_map.values())
                alloc_records.append(row)
            st.dataframe(pd.DataFrame(alloc_records), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# TAB 3: MATHEMATICS
# ------------------------------------------------------------------------------
with tab_math:
    st.subheader("🧮 Mathematical Modeling & Optimization Theory")

    st.markdown("""
    This project models emergency crowd egress through five interconnected mathematical domains:
    1. **Kinematics of Pedestrian Motion**
    2. **Probabilistic Human Exit Choice (Multinomial Softmax Logit)**
    3. **Discrete Queueing & Bottleneck Theory**
    4. **Linear Programming Min-Max Makespan Optimization**
    5. **Sample Statistics & Monte Carlo Confidence Intervals**
    """)

    st.markdown("---")

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown("### 1. Kinematics & Walking Time")
        st.latex(r"T_{\text{walk}, k} = \frac{d_k}{v_k} + \Delta_{\text{hazard}}")
        st.markdown("""
        - $d_k$: Shortest walking distance (meters) along graph edges computed via Dijkstra's algorithm.
        - $v_k$: Individual walking speed sampled from a truncated normal distribution:
        """)
        st.latex(r"v_k \sim \max(0.3, \, \mathcal{N}(\mu_v, \sigma^2_v))")
        st.markdown("- $\\Delta_{\\text{hazard}}$: Delay penalty incurred when traversing hazardous corridors.")

    with col_m2:
        st.markdown("### 2. Probabilistic Discrete Choice Model")
        st.markdown("""
        In an uncoordinated (Normal) evacuation, individuals do not possess global information.
        Choice probabilities follow a **Multinomial Logit (Softmax)** utility function:
        """)
        st.latex(r"C_{ij} = w_d \cdot \frac{d_{ij}}{\bar{v}} + w_q \cdot \frac{Q_j}{\mu_j} + w_r \cdot \text{Risk}_j")
        st.latex(r"P_{ij} = \frac{\exp(-\beta C_{ij})}{\sum_{m \in \text{Available}} \exp(-\beta C_{im})}")
        st.markdown("""
        - If an exit $j$ is blocked, $P_{ij} = 0$.
        - $\\beta$: Decision rationality parameter (higher $\\beta$ = deterministic rational, lower $\\beta$ = high panic / randomness).
        """)

    st.markdown("---")

    col_m3, col_m4 = st.columns(2)
    with col_m3:
        st.markdown("### 3. Queueing & Bottleneck Theory")
        st.markdown("""
        Each exit doorway functions as a discrete server with service throughput capacity $\\mu_j$ (persons/second).
        Individual threshold crossing duration:
        """)
        st.latex(r"\Delta t_{\text{service}} = \frac{1}{\mu_j}")
        st.markdown("""
        Under First-Come, First-Served (FCFS) dynamics with arrival times $t_{\\text{arr}, k}$:
        """)
        st.latex(r"t_{\text{depart}, k} = \max(t_{\text{arr}, k}, \, t_{\text{depart}, k-1}) + \Delta t_{\text{service}}")
        st.latex(r"T_{\text{wait}, k} = t_{\text{depart}, k} - t_{\text{arr}, k} - \Delta t_{\text{service}}")
        st.latex(r"T_{\text{evac}, k} = T_{\text{walk}, k} + T_{\text{wait}, k} + t_{\text{safe}}")

    with col_m4:
        st.markdown("### 4. Min-Max Linear Program Formulation")
        st.markdown("""
        The optimization objective is to **minimize the maximum evacuation time (makespan)**
        across all building exits:
        """)
        st.latex(r"\min \quad T_{\max} + \epsilon \sum_{i} \sum_{j} \tau_{ij} x_{ij}")
        st.markdown("**Subject to Constraints:**")
        st.latex(r"\sum_{j \in \text{Exits}} x_{ij} = N_i \quad \forall i \in \{\text{Rooms}\}")
        st.latex(r"\frac{1}{\mu_j} \sum_{i} x_{ij} + \sum_{i} \frac{\tau_{ij}}{N_{\text{total}}} x_{ij} \le T_{\max} \quad \forall j \text{ with } \mu_j > 0")
        st.latex(r"x_{ij} = 0 \quad \text{if exit } j \text{ is blocked}")
        st.latex(r"x_{ij} \ge 0, \quad T_{\max} \ge 0")
        st.markdown("Solved globally using the **SciPy HiGHS** dual-simplex interior-point solver.")

    st.markdown("---")

    st.markdown("### 5. Statistical Estimation & Moments")
    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        st.markdown("**Sample Mean**")
        st.latex(r"\bar{X} = \frac{1}{N} \sum_{i=1}^{N} X_i")
    with col_s2:
        st.markdown("**Sample Variance ($ddof=1$)**")
        st.latex(r"S^2 = \frac{1}{N-1} \sum_{i=1}^{N} (X_i - \bar{X})^2")
    with col_s3:
        st.markdown("**95% Confidence Interval**")
        st.latex(r"\text{CI}_{0.95} = \left[ \bar{X} - 1.96 \frac{S}{\sqrt{M}}, \; \bar{X} + 1.96 \frac{S}{\sqrt{M}} \right]")

# ------------------------------------------------------------------------------
# TAB 4: MULTIPLE SIMULATIONS (MONTE CARLO)
# ------------------------------------------------------------------------------
with tab_mc:
    st.subheader("📈 Monte Carlo Simulation Suite")
    st.markdown("""
    Execute repeated stochastic simulation trials to evaluate the statistical stability
    of Normal vs. Optimized evacuation strategies under speed variations and probabilistic human choices.
    """)

    col_mc_ctrl1, col_mc_ctrl2 = st.columns([1, 2])
    with col_mc_ctrl1:
        n_mc_runs = st.select_slider("Number of Monte Carlo Iterations", options=[10, 25, 50, 100], value=25)
        run_mc = st.button("🎲 RUN MONTE CARLO", type="primary", use_container_width=True)

    if run_mc:
        with st.spinner(f"Running {n_mc_runs} Monte Carlo iterations..."):
            norm_makespans = []
            opt_makespans = []
            norm_means = []
            opt_means = []

            env_mc = BuildingEnvironment(exit_configs=exit_configs)
            room_dist_mc = {"Room A": pct_a, "Room B": pct_b, "Room C": pct_c}

            progress_bar = st.progress(0.0)

            for run_idx in range(n_mc_runs):
                iter_seed = (sim_seed + run_idx * 17) % 99999
                cohort_iter = generate_population(
                    total_population=total_pop,
                    room_distribution=room_dist_mc,
                    speed_category=speed_mode,
                    base_speed=mean_speed,
                    random_seed=iter_seed,
                )
                engine_iter = EvacuationSimulator(environment=env_mc, disaster=disaster_cfg)
                res_iter = engine_iter.run_full_comparison(cohort_iter, random_seed=iter_seed)

                norm_makespans.append(res_iter.normal_metrics.max_evacuation_time)
                opt_makespans.append(res_iter.optimized_metrics.max_evacuation_time)
                norm_means.append(res_iter.normal_metrics.mean_evacuation_time)
                opt_means.append(res_iter.optimized_metrics.mean_evacuation_time)

                progress_bar.progress((run_idx + 1) / n_mc_runs)

            norm_ci_ms = compute_confidence_interval(norm_makespans)
            opt_ci_ms = compute_confidence_interval(opt_makespans)
            norm_ci_mean = compute_confidence_interval(norm_means)
            opt_ci_mean = compute_confidence_interval(opt_means)

            avg_imp = float(np.mean([
                ((nm - om) / max(nm, 0.1)) * 100.0
                for nm, om in zip(norm_makespans, opt_makespans)
            ]))

            mc_summary = MonteCarloSummary(
                n_runs=n_mc_runs,
                normal_makespans=norm_makespans,
                optimized_makespans=opt_makespans,
                normal_mean_times=norm_means,
                optimized_mean_times=opt_means,
                normal_ci_makespan=norm_ci_ms,
                optimized_ci_makespan=opt_ci_ms,
                normal_ci_mean_time=norm_ci_mean,
                optimized_ci_mean_time=opt_ci_mean,
                average_improvement_pct=round(avg_imp, 2),
            )
            st.session_state.monte_carlo_result = mc_summary

    mc_res: MonteCarloSummary = st.session_state.monte_carlo_result
    if mc_res is not None:
        st.markdown(f"### 🎯 Results across {mc_res.n_runs} Iterations")

        # Summary KPIs
        col_k1, col_k2, col_k3 = st.columns(3)
        with col_k1:
            st.metric(
                label="Normal Makespan (95% CI)",
                value=f"{mc_res.normal_ci_makespan[0]:.1f} s",
                delta=f"[{mc_res.normal_ci_makespan[1]:.1f}s, {mc_res.normal_ci_makespan[2]:.1f}s]",
                delta_color="off",
            )
        with col_k2:
            st.metric(
                label="Optimized Makespan (95% CI)",
                value=f"{mc_res.optimized_ci_makespan[0]:.1f} s",
                delta=f"[{mc_res.optimized_ci_makespan[1]:.1f}s, {mc_res.optimized_ci_makespan[2]:.1f}s]",
                delta_color="off",
            )
        with col_k3:
            st.metric(
                label="Average Makespan Improvement",
                value=f"{mc_res.average_improvement_pct:+.1f}%",
                delta="Empirical Expectation",
                delta_color="normal",
            )

        # Plotly Monte Carlo Histogram
        st.plotly_chart(create_monte_carlo_chart(mc_res), use_container_width=True)

        # Statistical Summary Table
        mc_table = pd.DataFrame([
            {
                "Metric": "Maximum Evacuation Time (Makespan)",
                "Normal Mean": f"{mc_res.normal_ci_makespan[0]} s",
                "Normal 95% CI": f"[{mc_res.normal_ci_makespan[1]}, {mc_res.normal_ci_makespan[2]}] s",
                "Optimized Mean": f"{mc_res.optimized_ci_makespan[0]} s",
                "Optimized 95% CI": f"[{mc_res.optimized_ci_makespan[1]}, {mc_res.optimized_ci_makespan[2]}] s",
            },
            {
                "Metric": "Mean Evacuation Time",
                "Normal Mean": f"{mc_res.normal_ci_mean_time[0]} s",
                "Normal 95% CI": f"[{mc_res.normal_ci_mean_time[1]}, {mc_res.normal_ci_mean_time[2]}] s",
                "Optimized Mean": f"{mc_res.optimized_ci_mean_time[0]} s",
                "Optimized 95% CI": f"[{mc_res.optimized_ci_mean_time[1]}, {mc_res.optimized_ci_mean_time[2]}] s",
            },
        ])
        st.dataframe(mc_table, use_container_width=True, hide_index=True)
    else:
        st.info("💡 Select the number of iterations above and click **'RUN MONTE CARLO'** to generate stochastic empirical distributions.")

# ------------------------------------------------------------------------------
# TAB 5: CONFIGURATION
# ------------------------------------------------------------------------------
with tab_config:
    st.subheader("⚙️ Active Mathematical & Geometrical Parameters")

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.markdown("### Exit Properties & Capacities")
        exit_summary = []
        for e_id, cfg in exit_configs.items():
            exit_summary.append({
                "Exit": e_id,
                "Coordinates": f"({cfg.location[0]}, {cfg.location[1]})",
                "Service Rate (μ)": f"{cfg.service_rate:.1f} persons/sec",
                "Service Interval (1/μ)": f"{1.0 / max(cfg.service_rate, 0.01):.2f} sec/person",
                "Status": "AVAILABLE" if cfg.available else "BLOCKED",
            })
        st.dataframe(pd.DataFrame(exit_summary), use_container_width=True, hide_index=True)

    with col_c2:
        st.markdown("### Room Geometries & Initial Occupants")
        env_inspect = BuildingEnvironment()
        room_summary = []
        for r_id, r_cfg in env_inspect.rooms.items():
            pct = {"Room A": pct_a, "Room B": pct_b, "Room C": pct_c}[r_id]
            room_summary.append({
                "Room": r_id,
                "Center Pos": f"({r_cfg.center[0]}, {r_cfg.center[1]})",
                "Doorway Pos": f"({r_cfg.door_pos[0]}, {r_cfg.door_pos[1]})",
                "Proportion": f"{pct:.1f}%",
                "Occupant Count": int(round((pct / 100.0) * total_pop)),
            })
        st.dataframe(pd.DataFrame(room_summary), use_container_width=True, hide_index=True)

    st.markdown("### Shortest Path Distance Matrix $D_{ij}$ (Meters)")
    dist_matrix_inspect = env_inspect.get_distance_matrix()
    dist_df = pd.DataFrame(dist_matrix_inspect).T
    dist_df.columns = [f"{c} (m)" for c in dist_df.columns]
    st.dataframe(dist_df, use_container_width=True)

    st.markdown("### HiGHS Solver Configuration")
    st.code("""
Solver: SciPy HiGHS (High Performance Dual Simplex & Interior Point Solver)
Tolerance: Primal feasibility = 1e-7, Dual feasibility = 1e-7
Apportionment Method: Largest Remainder Algorithm (Hamilton-Hare integer balancing)
Objective: Minimize makespan T_max + ε * sum(travel_times * x_ij)
    """, language="text")

# ------------------------------------------------------------------------------
# TAB 6: ABOUT
# ------------------------------------------------------------------------------
with tab_about:
    st.subheader("ℹ️ About the Disaster Evacuation Simulator")
    st.markdown("""
    ### Project Overview
    The **Mathematical Disaster Evacuation Simulator for Optimizing Emergency Escape Strategies** is an academic software project developed to demonstrate how rigorous mathematical principles—namely **probability distributions, queueing theory, statistical analysis, and linear programming**—can be synthesized to evaluate and optimize building egress during crises.

    ### Key Discoveries & Insights
    - **Bottleneck Inefficiency**: In an uncoordinated evacuation, evacuees gravitate towards the closest exit or follow herd behavior, causing severe congestion and idle exit capacities elsewhere.
    - **Global Egress Optimization**: By solving a **Min-Max Linear Program (LP)** using the `scipy.optimize.linprog` HiGHS solver, evacuee flows are balanced across available exits according to their respective throughput rates ($\\mu$), dramatically reducing overall evacuation clearance time (makespan).
    - **Robustness under Disaster**: When an exit is blocked or compromised by hazard events (fire, flooding), mathematical optimization dynamically re-routes human traffic through remaining concourses to avert disaster.

    ### Software Architecture
    - **Frontend / Dashboard**: Streamlit with custom CSS and Plotly interactive visualizations.
    - **Simulation Engine**: Discrete-event agent kinetics and FCFS exit queues.
    - **Mathematical Solvers**: SciPy (`scipy.optimize.linprog`), NumPy vectorization, NetworkX graph networks.
    - **Testing Suite**: Comprehensive unit tests covering simulation physics, statistics, and LP optimization.

    ---
    *Disclaimer: This software is designed for educational, mathematical modeling, and academic demonstration purposes. Real-world architectural fire and life-safety systems must comply with local building regulations (e.g., NFPA, IBC) and professional egress engineering standards.*
    """)
