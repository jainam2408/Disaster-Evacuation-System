# Mathematical Disaster Evacuation Simulator

> **Optimizing emergency egress through probability, queueing theory, simulation, and linear programming.**

An interactive Python application that models evacuation from a multi-room building and compares a probabilistic, queue-driven evacuation strategy with a mathematically optimized exit-allocation strategy. Users can configure population, mobility, exit throughput, and disaster conditions, then inspect animated evacuation behaviour and statistical results.

**Project status:** Implemented academic simulation prototype. The current model uses a predefined indoor building layout and simulated emergency conditions; it is not connected to live building sensors, CCTV, or a certified emergency-response network.

## What it does

- Simulates individual evacuees with variable walking speeds and room assignments.
- Represents rooms, corridors, and exits as a navigable building environment.
- Models exit queues with first-come, first-served (FCFS) service and configurable throughput.
- Applies fire, flood, and blocked-exit scenarios with configurable severity.
- Uses a probabilistic exit-choice model for the baseline evacuation.
- Uses a min-max linear programming model, solved with SciPy HiGHS, to allocate room populations across available exits while balancing clearance time.
- Animates agent movement on an interactive Plotly floor plan.
- Compares makespan, mean evacuation time, queue waiting time, and evacuation rate.
- Runs Monte Carlo experiments and reports empirical distributions and 95% confidence intervals.
- Includes preset scenarios for baseline operation, fire, bottleneck conditions, slow mobility, and uneven population distribution.

## Mathematical methods

| Method | Role in the simulator |
|---|---|
| Walking-time kinematics | Estimates travel time from path distance and individual speed |
| Softmax / multinomial-logit choice | Models probabilistic exit selection in the baseline strategy |
| FCFS queueing | Models exit service and waiting-time accumulation |
| NetworkX shortest paths | Calculates distances through the building graph |
| Min-max linear programming | Balances exit allocations to reduce the overall evacuation makespan |
| Largest Remainder apportionment | Converts continuous LP allocations into integer evacuee counts while preserving totals |
| Descriptive statistics | Computes evacuation and waiting-time metrics |
| Monte Carlo analysis | Examines variation across repeated stochastic runs |

The optimization is an allocation model for the simulated building, not a proof of real-world evacuation safety. Results depend on the assumptions and parameters supplied to the simulation.

## Technology stack

- **Language:** Python 3.11+
- **Dashboard:** Streamlit
- **Numerical computing:** NumPy, Pandas
- **Optimization:** SciPy `linprog` with the HiGHS solver
- **Graph modelling:** NetworkX
- **Visualization:** Plotly
- **Testing:** pytest

## Repository structure

```text
Disaster-Evacuation-System/
├── README.md
├── .gitignore
└── Maths project/
    ├── app.py
    ├── requirements.txt
    ├── README.md
    ├── mathematics/
    │   ├── optimization.py
    │   ├── probability.py
    │   └── statistics.py
    ├── scenarios/
    │   └── presets.py
    ├── simulation/
    │   ├── environment.py
    │   ├── population.py
    │   ├── movement.py
    │   ├── congestion.py
    │   ├── disaster.py
    │   └── engine.py
    ├── visualization/
    │   ├── map.py
    │   └── charts.py
    └── tests/
        ├── test_simulation.py
        ├── test_statistics.py
        └── test_optimization.py
```

## Run locally

Python 3.11 or newer is recommended.

```bash
git clone https://github.com/jainam2408/Disaster-Evacuation-System.git
cd Disaster-Evacuation-System
cd "Maths project"

python -m venv .venv
source .venv/bin/activate       # macOS / Linux
# .venv\Scripts\activate      # Windows

python -m pip install --upgrade pip
pip install -r requirements.txt

streamlit run app.py
```

The dashboard opens locally, normally at `http://localhost:8501`.

## Run tests

From inside the `Maths project` directory:

```bash
pytest tests/ -v
```

The repository currently contains 12 focused tests covering population generation, building graph distances, FCFS queues, disaster severity, blocked-exit handling, statistical metrics, confidence intervals, LP feasibility, population conservation, and exit-allocation behaviour.

## Dashboard sections

1. **Simulation** — configure a scenario and inspect the evacuation animation.
2. **Results** — compare baseline and optimized evacuation metrics.
3. **Mathematics** — review the models and optimization formulation.
4. **Monte Carlo** — run repeated experiments and inspect confidence intervals.
5. **Configuration** — inspect exits, room geometry, and distance matrices.
6. **About** — project context and model assumptions.

## Current scope and limitations

- The building layout and exit configuration are predefined in the code.
- Disaster conditions and population movement are simulated, not detected from live sensors.
- The LP model optimizes room-to-exit allocation under the implemented assumptions; it does not perform certified occupant-level safety planning.
- Monte Carlo results are model-based estimates and depend on selected parameters and stochastic assumptions.
- This is an academic simulation prototype, not a certified life-safety product. In a real emergency, follow official instructions and approved building evacuation procedures.

## Development roadmap

- [x] Modular simulation, mathematics, scenario, and visualization packages
- [x] Interactive Streamlit dashboard
- [x] Probabilistic baseline evacuation model
- [x] FCFS exit congestion and disaster scenarios
- [x] HiGHS-based min-max allocation optimization
- [x] Statistical comparison and Monte Carlo analysis
- [x] Unit tests for core mathematical and simulation behaviour
- [ ] Add reproducible benchmark datasets and experiment exports
- [ ] Expand building-layout configuration beyond the predefined environment
- [ ] Add additional validation scenarios and sensitivity analysis
- [ ] Improve packaging and automated continuous integration

## Academic use and safety

Developed as an academic project in applied mathematics, simulation, and operational research. The simulator is intended for learning and controlled experimentation. It must not replace professional evacuation engineering, local building codes, alarms, emergency services, or instructions from authorities.
