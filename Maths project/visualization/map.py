"""
2D Building Layout Floor Plan and Agent Position Map using Plotly.
Renders architectural rooms, doorways, corridors, exits, disaster hazards,
and dynamic evacuee positions.
"""

from typing import Dict, List, Optional, Tuple, Any
import plotly.graph_objects as go
import numpy as np


def create_building_map(
    agents_data: Optional[List[Dict[str, Any]]] = None,
    disaster_config: Optional[Any] = None,
    exit_configs: Optional[Dict[str, Any]] = None,
    title: str = "Building Evacuation Floor Plan",
) -> go.Figure:
    """
    Create a detailed 2D architectural floor plan with room boundaries,
    exits, hazard areas, and agent positions.
    """
    fig = go.Figure()

    # Room Geometries: (xmin, xmax, ymin, ymax, name, color)
    rooms = [
        (-22.0, -8.0, 16.0, 28.0, "ROOM A", "rgba(52, 152, 219, 0.08)", "#2980b9"),
        (-7.0, 7.0, 16.0, 28.0, "ROOM B", "rgba(155, 89, 182, 0.08)", "#8e44ad"),
        (8.0, 22.0, 16.0, 28.0, "ROOM C", "rgba(46, 204, 113, 0.08)", "#27ae60"),
    ]

    # Draw Rooms
    for xmin, xmax, ymin, ymax, label, fillcolor, linecolor in rooms:
        fig.add_shape(
            type="rect",
            x0=xmin, x1=xmax, y0=ymin, y1=ymax,
            fillcolor=fillcolor,
            line=dict(color=linecolor, width=2.5),
            layer="below",
        )
        fig.add_annotation(
            x=(xmin + xmax) / 2, y=ymax - 2.0,
            text=f"<b>{label}</b>",
            showarrow=False,
            font=dict(size=13, color=linecolor, family="Arial Black"),
        )

    # Corridors
    # Main Upper Corridor Band (y: 11 to 15)
    fig.add_shape(
        type="rect",
        x0=-24.0, x1=24.0, y0=11.0, y1=16.0,
        fillcolor="rgba(240, 243, 244, 0.5)",
        line=dict(color="#bdc3c7", width=1.5, dash="dot"),
        layer="below",
    )
    fig.add_annotation(
        x=-18.0, y=13.5,
        text="<i>Upper Corridor</i>",
        showarrow=False,
        font=dict(size=10, color="#7f8c8d"),
    )

    # Concourse / Lower Corridor Band (y: 2 to 6)
    fig.add_shape(
        type="rect",
        x0=-24.0, x1=24.0, y0=2.0, y1=6.0,
        fillcolor="rgba(240, 243, 244, 0.5)",
        line=dict(color="#bdc3c7", width=1.5, dash="dot"),
        layer="below",
    )
    fig.add_annotation(
        x=-18.0, y=4.0,
        text="<i>Exit Concourse</i>",
        showarrow=False,
        font=dict(size=10, color="#7f8c8d"),
    )

    # Vertical Hallways
    for x_hall in [-15.0, 0.0, 15.0]:
        fig.add_shape(
            type="rect",
            x0=x_hall - 2.5, x1=x_hall + 2.5, y0=5.5, y1=11.5,
            fillcolor="rgba(245, 247, 248, 0.4)",
            line=dict(color="#d5dbdb", width=1),
            layer="below",
        )

    # Safe Assembly Zone at the bottom (y: -8 to -4)
    fig.add_shape(
        type="rect",
        x0=-24.0, x1=24.0, y0=-8.5, y1=-3.5,
        fillcolor="rgba(39, 174, 96, 0.12)",
        line=dict(color="#27ae60", width=2, dash="dash"),
        layer="below",
    )
    fig.add_annotation(
        x=0.0, y=-6.0,
        text="<b>SAFE EXTERNAL ASSEMBLY AREA</b>",
        showarrow=False,
        font=dict(size=12, color="#1e8449", family="Arial Black"),
    )

    # Draw Doors & Exits
    # Doors
    doors = [(-15.0, 16.0), (0.0, 16.0), (15.0, 16.0)]
    for dx, dy in doors:
        fig.add_shape(
            type="line",
            x0=dx - 2.0, x1=dx + 2.0, y0=dy, y1=dy,
            line=dict(color="#f39c12", width=4),
        )

    # Exits
    exits = [
        ("Exit A", -15.0, 0.0),
        ("Exit B", 0.0, 0.0),
        ("Exit C", 15.0, 0.0),
    ]

    for exit_name, ex_x, ex_y in exits:
        # Check if exit is available or blocked
        is_avail = True
        svc_rate = 2.0
        if exit_configs and exit_name in exit_configs:
            cfg = exit_configs[exit_name]
            is_avail = getattr(cfg, "available", True)
            svc_rate = getattr(cfg, "service_rate", 2.0)

        color = "#27ae60" if is_avail else "#c0392b"
        status_str = f"μ={svc_rate:.1f}/s" if is_avail else "BLOCKED"

        fig.add_shape(
            type="rect",
            x0=ex_x - 3.0, x1=ex_x + 3.0, y0=ex_y - 1.0, y1=ex_y + 1.0,
            fillcolor="rgba(231, 76, 60, 0.2)" if not is_avail else "rgba(46, 204, 113, 0.2)",
            line=dict(color=color, width=3),
        )
        fig.add_annotation(
            x=ex_x, y=ex_y - 2.3,
            text=f"<b>{exit_name}</b><br><span style='font-size:10px;'>[{status_str}]</span>",
            showarrow=False,
            font=dict(size=11, color=color),
        )

    # Render Disaster Hazard Zone if present
    if disaster_config and disaster_config.disaster_type != "No Disaster":
        cx, cy = disaster_config.center
        r = disaster_config.radius
        dtype = disaster_config.disaster_type
        sev = disaster_config.severity

        hazard_color = "rgba(231, 76, 60, 0.35)" if dtype in ["Fire", "Blocked Exit"] else "rgba(41, 128, 185, 0.35)"
        border_color = "#c0392b" if dtype in ["Fire", "Blocked Exit"] else "#2980b9"
        icon = "🔥" if dtype == "Fire" else ("🌊" if dtype == "Flood" else "⛔")

        # Hazard circle
        fig.add_shape(
            type="circle",
            x0=cx - r, x1=cx + r, y0=cy - r, y1=cy + r,
            fillcolor=hazard_color,
            line=dict(color=border_color, width=2, dash="dot"),
            layer="below",
        )
        fig.add_annotation(
            x=cx, y=cy,
            text=f"<b>{icon} {dtype.upper()}<br>({sev} Severity)</b>",
            showarrow=False,
            font=dict(size=12, color=border_color, family="Arial Black"),
        )

    # Render Evacuee Agents
    if agents_data:
        status_colors = {
            "WAITING": "#7f8c8d",   # Grey
            "MOVING": "#2980b9",    # Blue
            "QUEUED": "#e67e22",    # Amber/Orange
            "EVACUATED": "#27ae60", # Green
            "BLOCKED": "#c0392b",   # Red
        }

        # Group by status for clean legend
        by_status = {}
        for a in agents_data:
            st = a["status"]
            by_status.setdefault(st, []).append(a)

        for st, ag_list in by_status.items():
            xs = [a["x"] for a in ag_list]
            ys = [a["y"] for a in ag_list]
            texts = [
                f"Agent #{a['id']}<br>Room: {a['room']}<br>Exit: {a.get('exit', 'N/A')}<br>Status: {st}"
                for a in ag_list
            ]

            fig.add_trace(
                go.Scatter(
                    x=xs, y=ys,
                    mode="markers",
                    name=st,
                    marker=dict(
                        size=8,
                        color=status_colors.get(st, "#34495e"),
                        line=dict(width=0.8, color="#ffffff"),
                        opacity=0.85,
                    ),
                    text=texts,
                    hoverinfo="text",
                )
            )

    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", font=dict(size=16, color="#2c3e50")),
        xaxis=dict(
            range=[-26, 26],
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            title="Building Corridor Axis (X)",
        ),
        yaxis=dict(
            range=[-10, 30],
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            scaleanchor="x",
            scaleratio=1,
            title="Building Depth Axis (Y)",
        ),
        plot_bgcolor="#fafbfc",
        paper_bgcolor="#ffffff",
        height=520,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.8)",
        ),
    )

    return fig
