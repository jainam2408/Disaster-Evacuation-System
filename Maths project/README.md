# Mathematical Disaster Evacuation Simulator for Optimizing Emergency Escape Strategies

An interactive, college-level mathematics and simulation software project that models and optimizes emergency crowd evacuation from buildings during disaster events.

The system demonstrates how **probability theory**, **discrete queueing dynamics**, **statistical inference**, and **linear programming (SciPy HiGHS)** can be applied to significantly reduce building evacuation times and prevent deadly exit bottlenecks.

---

## Key Features

- **Mathematical Foundations**:
  - **Kinematics & Walking Speed**: $T_{\text{walk}} = \frac{d}{v}$ with stochastic Gaussian variation $\mathcal{N}(\mu, \sigma^2)$.
  - **Probabilistic Choice Model**: Softmax Multinomial Logit modeling human perception of distance, queues, and hazard risk.
  - **Queueing & Congestion**: First-Come First-Served (FCFS) exit queues parameterized by throughput service rates $\mu$ (persons/second).
  - **Min-Max LP Optimization**: Solves the makespan minimization problem using `scipy.optimize.linprog(method='highs')`.
  - **Monte Carlo Analysis**: Multi-run statistical suite (10 to 100 runs) computing empirical distributions and 95% Confidence Intervals.
- **Disaster Dynamics**:
  - Models **Fire**, **Flood**, and **Blocked Exit** conditions with Low, Medium, and High severity impacts (reduced throughput, transit delays, or total blockades).
- **Interactive Academic Dashboard**:
  - 2D building floor plan with animated agent trajectories, hazard areas, and exit concourses using Plotly.
  - Side-by-side KPI comparison cards (Makespan, Mean Time, Wait Time, Improvement %).
  - Dynamic automated recommendations explaining bottlenecks and optimization gains.
  - Interactive scrubbable simulation clock.
- **Preset Scenarios**:
  - Pre-configured baseline, fire hazard, bottleneck, slow mobility, and asymmetric influx scenarios.
- **Verified Unit Test Suite**:
  - Comprehensive `pytest` test suite covering simulation physics, descriptive statistics, and LP optimization.

---

## Technology Stack

- **Language**: Python 3.11+
- **Interactive Dashboard**: Streamlit
- **Mathematical Optimization**: SciPy (`scipy.optimize.linprog` with HiGHS solver)
- **Scientific Computing & Statistics**: NumPy, Pandas
- **Interactive Visualizations**: Plotly
- **Network Graph Modeling**: NetworkX
- **Testing**: pytest

---

## Installation & Setup

1. **Clone or Navigate to the Workspace Directory**:
   ```bash
   cd Disaster-Evacuation-System
cd "Maths project"
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## Running the Application

Launch the Streamlit dashboard by executing:

```bash
streamlit run app.py
```

The interactive application will automatically open in your default web browser (default: `http://localhost:8501`).

---

## Running the Unit Test Suite

Execute the automated test suite with pytest:

```bash
pytest tests/ -v
```

The current 12 unit tests validate:
- **Simulation**: Agent conservation, NetworkX shortest-path Dijkstra, FIFO queue departure times, disaster severity levels, and all-exits-blocked handling.
- **Statistics**: Exact sample mean, sample variance ($ddof=1$), standard deviation, percentage improvement, and 95% confidence interval formulas.
- **Optimization**: HiGHS solver feasibility, exact integer population conservation, zero allocation to blocked exits, and throughput-based crowd routing.

---

## Project Structure

```
Maths project/
│
├── app.py                     # Main Streamlit dashboard application
├── requirements.txt           # Project dependencies
├── README.md                  # Comprehensive documentation
│
├── simulation/
│   ├── __init__.py
│   ├── environment.py         # Building layout, room geometries, NetworkX graph
│   ├── population.py          # Evacuee agent dataclass & stochastic population generator
│   ├── movement.py            # Spatial kinematics, waypoints, & trajectory interpolation
│   ├── congestion.py          # ExitQueue (FCFS) & CongestionManager throughput dynamics
│   ├── disaster.py            # DisasterConfig & physical impacts (Fire, Flood, Blocked Exit)
│   └── engine.py              # EvacuationSimulator coordinating Normal vs. Optimized runs
│
├── mathematics/
│   ├── __init__.py
│   ├── probability.py         # Softmax Multinomial Logit exit choice model
│   ├── statistics.py          # Descriptive statistics, metrics, & confidence intervals
│   └── optimization.py        # SciPy HiGHS Min-Max Linear Programming solver
│
├── visualization/
│   ├── __init__.py
│   ├── map.py                 # 2D Plotly architectural floor plan & agent scatter
│   └── charts.py              # Comparative Plotly bar, progress, histogram, & box charts
│
├── scenarios/
│   ├── __init__.py
│   └── presets.py             # 5 Pre-configured disaster & operational scenarios
│
└── tests/
    ├── __init__.py
    ├── test_simulation.py     # Unit tests for simulation mechanics & disaster
    ├── test_statistics.py     # Unit tests for statistical calculations
    └── test_optimization.py   # Unit tests for SciPy HiGHS LP solver
```

---

## Mathematical Formulation

### 1. Kinematics & Walking Time
$$T_{\text{walk}, k} = \frac{d_k}{v_k} + \Delta_{\text{hazard}}$$
Where $d_k$ is the shortest path distance along corridor nodes, $v_k \sim \max(0.3, \mathcal{N}(\mu_v, \sigma_v^2))$ is the agent's individual walking speed, and $\Delta_{\text{hazard}}$ is the delay penalty from passing near a hazard.

### 2. Probabilistic Human Exit Choice (Normal Evacuation)
$$C_{ij} = w_d \frac{d_{ij}}{\bar{v}} + w_q \frac{Q_j}{\mu_j} + w_r \text{Risk}_j$$
$$P_{ij} = \frac{\exp(-\beta C_{ij})}{\sum_{k \in \text{Available}} \exp(-\beta C_{ik})}$$
Where $\beta$ models human rationality vs panic, $Q_j$ is the current queue length, and $\mu_j$ is the exit throughput rate.

### 3. Exit Queue Dynamics (FCFS)
$$\Delta t_{\text{service}} = \frac{1}{\mu_j}$$
$$t_{\text{depart}, k} = \max(t_{\text{arr}, k}, \, t_{\text{depart}, k-1}) + \Delta t_{\text{service}}$$
$$T_{\text{wait}, k} = t_{\text{depart}, k} - t_{\text{arr}, k} - \Delta t_{\text{service}}$$

### 4. Min-Max Linear Programming Optimization (Optimized Evacuation)
$$\min \quad T_{\max} + \epsilon \sum_{i} \sum_{j} \tau_{ij} x_{ij}$$
Subject to:
$$\sum_{j \in \text{Exits}} x_{ij} = N_i \quad \forall \text{room } i$$
$$\frac{1}{\mu_j} \sum_{i} x_{ij} + \sum_{i} \frac{\tau_{ij}}{N_{\text{total}}} x_{ij} \le T_{\max} \quad \forall j \text{ with } \mu_j > 0$$
$$x_{ij} = 0 \quad \text{if exit } j \text{ is blocked}$$
$$x_{ij} \ge 0, \quad T_{\max} \ge 0$$
Continuous optimal values are discretized using the Largest Remainder algorithm to strictly preserve integer headcounts for each room.

---

## Academic Attribution & Scope
Developed as an academic software project in Applied Mathematics, Mathematical Modeling, and Operational Research. The application is a simulation prototype with a predefined building layout and simulated hazards; it is not connected to live sensors or CCTV and is not a certified life-safety system.
