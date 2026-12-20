# Disaster Evacuation System

> **Smarter Routes. Faster Evacuations. Safer Lives.**

An intelligent indoor disaster-evacuation planning system designed to help occupants identify safer routes during emergencies. The proposed system models building layouts, changing hazard conditions, blocked passages, and crowd movement to generate and update evacuation guidance.

**Project status:** Concept / initial repository setup. The repository is being prepared; implementation details and supported capabilities will be updated as development progresses.

---

## Overview

During an indoor emergency, the shortest path to an exit may no longer be the safest. Fire, structural damage, debris, smoke, or crowd congestion can make corridors and exits inaccessible or dangerous.

The Disaster Evacuation System aims to address this challenge through a dynamic evacuation model. Instead of relying on a fixed route, it is designed to evaluate the current building situation and recommend safer alternative paths as conditions change.

## Problem Statement

Conventional evacuation plans are often static. They may not account for:
- Corridors or exits becoming blocked after an incident.
- Different levels of damage or hazard across building sections.
- Crowd density and congestion along evacuation paths.
- Changes in route safety while an evacuation is underway.
- The need to communicate updated directions clearly to occupants.

## Project Objectives

- Represent an indoor environment as a connected floor plan or navigable graph.
- Model emergency conditions and damage to building areas or passageways.
- Estimate route suitability using safety, accessibility, and crowd-related factors.
- Recalculate routes when conditions change.
- Present understandable, step-by-step evacuation guidance.
- Explore optional CCTV or sensor-assisted confirmation of conditions, subject to reliable data and privacy safeguards.

## Proposed System Workflow

1. **Building representation** — create a navigable model of rooms, corridors, stairs, and exits.
2. **Emergency scenario** — define the incident type and affected areas.
3. **Condition assessment** — represent blocked paths, hazard intensity, damage, and crowd levels using available scenario data.
4. **Route evaluation** — assign costs or risk weights to traversable connections.
5. **Route planning** — find a suitable safe route to an available exit.
6. **Dynamic updates** — recalculate guidance when the simulated environment changes.
7. **Evacuation interface** — show the recommended path and clear directions to occupants.

## Proposed Technical Approach

The following is a design direction, not a claim about features already implemented.

| Component | Intended responsibility |
|---|---|
| Building / floor-plan model | Represent indoor spaces and connections |
| Scenario engine | Simulate emergency events and affected areas |
| Hazard and damage model | Represent unsafe, damaged, or blocked regions |
| Crowd model | Represent occupancy and congestion |
| Route-planning engine | Evaluate and recalculate evacuation paths |
| Visualization interface | Display the environment, hazards, and route guidance |
| Optional data integration | Explore sensor or CCTV inputs where feasible |

### Route-planning concept

The building can be represented as a graph:
- **Nodes:** rooms, junctions, stairwells, and exits.
- **Edges:** corridors, doors, stairs, and other connections.
- **Edge attributes:** accessibility, hazard level, damage state, and estimated congestion.

A route planner can evaluate more than distance. A conceptual route cost may combine travel distance, hazard exposure, and congestion:

~~~text
Route Cost = w1 × Distance
           + w2 × Hazard Risk
           + w3 × Congestion
           + w4 × Accessibility Penalty
~~~

The weights and risk model will need to be designed, tested, and validated. A low-cost route in a simulation must not be treated as proof that a real evacuation route is safe.

## Planned Development Roadmap

- [ ] Define project requirements and emergency use cases.
- [ ] Design the indoor map / graph data model.
- [ ] Build a basic building and floor-plan representation.
- [ ] Implement configurable disaster scenarios.
- [ ] Model damage, blocked passages, and hazard levels.
- [ ] Add crowd-density and congestion simulation.
- [ ] Implement baseline pathfinding and dynamic rerouting.
- [ ] Build a visual interface for routes and emergency conditions.
- [ ] Evaluate route quality across repeatable test scenarios.
- [ ] Investigate optional sensor / CCTV integration.
- [ ] Document limitations, safety assumptions, and results.

## Evaluation Plan

The system should be evaluated in controlled simulations before any real-world use is considered. Useful measures include:
- Route validity and whether blocked links are avoided.
- Estimated evacuation distance and time.
- Exposure to simulated hazards.
- Congestion and distribution of occupants across exits.
- Time taken to update routes after a scenario change.
- Reliability across different building layouts and emergency scenarios.

## Safety and Limitations

This project is an experimental planning and simulation system. It is **not a certified life-safety system** and must not replace building-specific emergency plans, trained emergency personnel, fire alarms, or instructions from authorities. Real deployments would require validated building data, dependable sensing, expert review, accessibility testing, and regulatory approval.

CCTV or sensor integration is an optional research direction, not an assumed current capability. Any such integration should follow applicable privacy, security, and consent requirements.

## Suggested Repository Structure

The structure below is a suggested organization for future development and may change as the implementation takes shape.

~~~text
Disaster-Evacuation-System/
├── docs/              # Requirements, design notes, and diagrams
├── data/              # Sample floor plans and simulation inputs
├── simulation/        # Disaster and crowd scenario logic
├── routing/           # Graph model and path-planning algorithms
├── frontend/          # User interface and visualization
├── backend/           # Application services and APIs
├── tests/             # Unit and scenario tests
├── README.md
└── .gitignore
~~~

## Getting Started

The project implementation and setup instructions are not available yet. Installation and run commands will be added once the application stack and initial runnable version are committed.

## Contributing

This repository is currently in its initial setup stage. Suggestions, design feedback, and issue reports are welcome. Please describe the scenario, expected behaviour, and relevant assumptions when reporting a problem.

## Disclaimer

Evacuation decisions in real emergencies should follow official instructions and approved emergency procedures. This repository is intended for educational development and simulation.

---

*Built as an exploration of intelligent, adaptive indoor evacuation planning.*
