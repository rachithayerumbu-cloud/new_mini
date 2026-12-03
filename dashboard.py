"""Streamlit dashboard for saved federated-learning research results."""

from pathlib import Path
import json
import math
import re
from xml.sax.saxutils import escape

import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

try:
    import plotly.express as px
except ImportError:
    px = None

from security.request_handler import handle_request
from security.rate_limiter import reset_rate_limiter


PROJECT_DIR = Path(__file__).resolve().parent
WEEK3_RESULTS_DIR = PROJECT_DIR / "week3_energy_comparison"
RESULTS_DIR = PROJECT_DIR / "week4_results"
TEST_FILE = PROJECT_DIR / "data" / "independent_test.csv"
MQTT_EVENT_LOG = PROJECT_DIR / "mqtt_security_events.jsonl"
def load_mqtt_security_events():
    """Read recent security decisions received through MQTT."""
    if not MQTT_EVENT_LOG.exists():
        return []

    events = []

    try:
        with MQTT_EVENT_LOG.open("r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    events.append(json.loads(line))
    except (OSError, json.JSONDecodeError):
        return []

    return events
CHART_COLORS = ["#45d9e8", "#4f83ff", "#8a78ff", "#39d6b1"]

st.set_page_config(
    page_title="IoT Federated Learning Research",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --canvas: #080d17;
        --line: rgba(130, 165, 190, 0.16);
        --text: #e8f0f7;
        --muted: #91a2b5;
        --cyan: #45d9e8;
        --teal: #39d6b1;
        --glass: rgba(15, 27, 43, 0.72);
        --glass-border: rgba(126, 181, 207, 0.2);
        --glow-cyan: 0 0 28px rgba(69, 217, 232, 0.09);
    }

    body, [data-testid="stAppViewContainer"],
    [data-testid="stSidebar"] {
        font-family: "Inter", "Segoe UI", sans-serif;
    }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 82% 0%, rgba(38, 156, 196, 0.15), transparent 36%),
            radial-gradient(ellipse at 0% 40%, rgba(72, 91, 178, 0.1), transparent 32%),
            var(--canvas);
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(8, 13, 23, 0.42);
        border-bottom: 1px solid rgba(126, 181, 207, 0.08);
    }

    #MainMenu, footer {
        display: none;
    }

    [data-testid="stSidebar"] {
        background: rgba(9, 17, 29, 0.88);
        border-right: 1px solid rgba(126, 181, 207, 0.16);
        backdrop-filter: blur(18px);
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: var(--muted);
    }

    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #91a2b5 !important;
        opacity: 1;
    }

    h1, h2, h3 {
        color: var(--text);
        font-family: "Space Grotesk", "Inter", sans-serif;
        letter-spacing: -0.025em;
    }

    h1 {
        font-size: clamp(1.8rem, 3vw, 2.45rem) !important;
        font-weight: 650 !important;
    }

    h2 {
        font-size: 1.45rem !important;
        font-weight: 620 !important;
    }

    h3 {
        font-size: 1.05rem !important;
        font-weight: 600 !important;
    }

    [data-testid="stMetric"] {
        background:
            linear-gradient(145deg, rgba(22, 39, 60, 0.74), rgba(11, 21, 35, 0.76));
        border: 1px solid var(--glass-border);
        border-radius: 16px;
        padding: 18px 20px;
        min-height: 118px;
        box-shadow: inset 0 1px rgba(255, 255, 255, 0.035), var(--glow-cyan);
        backdrop-filter: blur(16px);
        transition: transform 180ms ease, border-color 180ms ease, box-shadow 180ms ease;
    }

    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        border-color: rgba(69, 217, 232, 0.38);
        box-shadow: inset 0 1px rgba(255, 255, 255, 0.045), 0 14px 32px rgba(0, 0, 0, 0.22);
    }

    [data-testid="stMetricLabel"] {
        color: var(--muted);
    }

    [data-testid="stMetricValue"] {
        color: #eafcff;
        font-family: "DM Mono", Consolas, monospace;
        font-size: clamp(1.25rem, 2vw, 1.75rem) !important;
    }

    button:focus-visible,
    input:focus-visible,
    select:focus-visible,
    [role="button"]:focus-visible,
    [role="radio"]:focus-visible,
    [role="tab"]:focus-visible,
    [tabindex]:not([tabindex="-1"]):focus-visible {
        outline: 2px solid #78edff !important;
        outline-offset: 3px;
        box-shadow: 0 0 0 4px rgba(69, 217, 232, 0.22) !important;
    }

    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }

    [data-testid="stAlert"] {
        border: 1px solid rgba(126, 181, 207, 0.22);
        border-radius: 13px;
        background: rgba(15, 27, 43, 0.82);
    }

    div[data-baseweb="tab-list"] {
        gap: 8px;
        overflow-x: auto;
        scrollbar-width: thin;
    }

    .research-hero {
        border: 1px solid rgba(69, 217, 232, 0.28);
        border-radius: 22px;
        padding: clamp(24px, 4vw, 42px);
        margin: 0 0 24px;
        background:
            radial-gradient(ellipse at 82% 0%, rgba(69, 217, 232, 0.16), transparent 44%),
            linear-gradient(125deg, rgba(21, 39, 60, 0.84), rgba(10, 19, 33, 0.9));
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.2), 0 0 34px rgba(69, 217, 232, 0.06);
        backdrop-filter: blur(18px);
    }

    .research-kicker {
        color: var(--cyan);
        font-size: 0.73rem;
        font-weight: 700;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        margin-bottom: 12px;
    }

    .research-title {
        color: var(--text);
        font-size: clamp(1.8rem, 3.2vw, 2.65rem);
        font-weight: 660;
        line-height: 1.13;
        letter-spacing: -0.04em;
        max-width: 900px;
    }

    .research-description {
        color: #a7b8c8;
        font-size: 1rem;
        line-height: 1.65;
        max-width: 850px;
        margin: 14px 0 0;
    }

    .section-heading {
        color: var(--text);
        font-size: 1.45rem;
        font-weight: 620;
        letter-spacing: -0.025em;
        margin: 4px 0 5px;
    }

    .section-subtitle {
        color: var(--muted);
        font-size: 0.92rem;
        margin: 0 0 20px;
    }

    .status-strip {
        display: flex;
        align-items: flex-start;
        gap: 12px;
        background: var(--glass);
        border: 1px solid var(--glass-border);
        border-radius: 14px;
        color: #a8b8c8;
        font-size: 0.88rem;
        line-height: 1.6;
        padding: 14px 17px;
        margin: 0 0 18px;
        box-shadow: inset 0 1px rgba(255, 255, 255, 0.025);
        backdrop-filter: blur(14px);
    }

    .status-strip-label {
        flex: 0 0 auto;
        color: var(--cyan);
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.11em;
        padding-top: 2px;
    }

    .status-strip-copy {
        color: #b7c8d7;
    }

    .network-cards {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(205px, 1fr));
        gap: 12px;
        margin-top: 12px;
    }

    .network-card {
        min-width: 0;
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 14px;
        background: linear-gradient(145deg, rgba(18, 29, 45, 0.96), rgba(12, 21, 34, 0.92));
        transition: transform 180ms ease, box-shadow 180ms ease, border-color 180ms ease;
    }

    .network-card:hover,
    .network-card:focus-within {
        transform: translateY(-3px);
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.24), 0 0 16px rgba(69, 217, 232, 0.08);
    }

    .network-card.selected {
        border-color: rgba(57, 214, 177, 0.6);
        background: linear-gradient(145deg, rgba(16, 39, 33, 0.96), rgba(12, 28, 29, 0.94));
    }

    .network-card.active {
        border-color: var(--cyan);
        box-shadow: 0 0 0 1px rgba(69, 217, 232, 0.28), 0 0 22px rgba(69, 217, 232, 0.14);
    }

    .network-card-header {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 12px;
    }

    .network-device-icon {
        display: inline-flex;
        width: 38px;
        height: 38px;
        flex: 0 0 38px;
        align-items: center;
        justify-content: center;
        border: 1px solid rgba(69, 217, 232, 0.35);
        border-radius: 12px;
        background: rgba(16, 45, 58, 0.8);
    }

    .network-device-icon svg {
        width: 22px;
        height: 22px;
    }

    .network-client-name {
        color: var(--text);
        font-size: 1rem;
        font-weight: 700;
    }

    .network-client-kind {
        color: var(--muted);
        font-size: 0.76rem;
        margin-top: 2px;
    }

    .network-card-state {
        font-size: 0.82rem;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .network-card-state.selected { color: var(--teal); }
    .network-card-state.not-selected { color: #b0bfce; }
    .network-card-state.unavailable { color: #a0afbf; }

    .network-card-detail {
        color: #bac8d5;
        font-size: 0.82rem;
        line-height: 1.5;
    }

    .network-note {
        color: var(--muted);
        font-size: 0.84rem;
        line-height: 1.55;
        margin: 12px 0 18px;
    }

    @media (max-width: 720px) {
        [data-testid="stMetric"] {
            padding: 12px;
            min-height: 96px;
        }
        .research-hero {
            border-radius: 15px;
        }
        .status-strip {
            flex-direction: column;
            gap: 4px;
        }
    }

    @media (max-width: 560px) {
        [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap;
            gap: 0.75rem;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="column"],
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            flex: 1 1 100% !important;
            width: 100% !important;
            min-width: 100% !important;
        }
    }

    @media (prefers-reduced-motion: reduce) {
        [data-testid="stMetric"] {
            transition: none;
        }
        [data-testid="stMetric"]:hover {
            transform: none;
        }
        .network-card {
            transition: none;
        }
        .network-card:hover,
        .network-card:focus-within {
            transform: none;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_saved_csv(path):
    if not path.exists():
        return None, f"Saved file not found: {path.relative_to(PROJECT_DIR)}"

    try:
        return pd.read_csv(path), None
    except (OSError, ValueError, pd.errors.ParserError) as error:
        return None, f"Could not read {path.relative_to(PROJECT_DIR)}: {error}"


def metric_value(row, column, percent=False):
    if row is None or column not in row or pd.isna(row[column]):
        return "—"
    value = float(row[column])
    return f"{value * 100:.2f}%" if percent else f"{value:.4f}"


def render_kpi_cards(items, columns=4):
    if not items:
        return

    for start in range(0, len(items), columns):
        row_items = items[start:start + columns]
        metric_columns = st.columns(len(row_items))
        for metric_column, item in zip(metric_columns, row_items):
            metric_column.metric(
                item["label"],
                item["value"],
                help=item.get("help"),
            )


def render_status_banner(label, message):
    st.markdown(
        '<div class="status-strip">'
        f'<span class="status-strip-label">{escape(label)}</span>'
        f'<span class="status-strip-copy">{escape(message)}</span>'
        '</div>',
        unsafe_allow_html=True,
    )


def experiment_row(frame, experiment):
    if frame is None or "Experiment" not in frame.columns:
        return None
    rows = frame.loc[frame["Experiment"] == experiment]
    return None if rows.empty else rows.iloc[0]


def mean_seed_metrics(frame, strategy):
    metric_fields = ["Accuracy", "Precision", "DDoS_Recall", "F1_Score"]
    required_fields = {"Seed", "Strategy", *metric_fields}
    if frame is None or not required_fields.issubset(frame.columns):
        return None

    strategy_rows = frame.loc[
        frame["Strategy"].eq(strategy),
        ["Seed"] + metric_fields,
    ].copy()
    strategy_rows["Seed"] = pd.to_numeric(
        strategy_rows["Seed"], errors="coerce"
    )
    for field in metric_fields:
        strategy_rows[field] = pd.to_numeric(
            strategy_rows[field], errors="coerce"
        )
    strategy_rows = strategy_rows.dropna(
        subset=["Seed"] + metric_fields
    )
    seed_means = strategy_rows.groupby("Seed")[metric_fields].mean()
    if len(seed_means) != 5:
        return None

    means = seed_means.mean()
    return {
        "Accuracy": float(means["Accuracy"]),
        "Precision": float(means["Precision"]),
        "Recall": float(means["DDoS_Recall"]),
        "F1_Score": float(means["F1_Score"]),
    }


def render_chart(figure, fallback_data, chart_type="bar"):
    if px is None:
        if chart_type == "line":
            st.line_chart(fallback_data, height=360)
        else:
            st.bar_chart(fallback_data, height=360)
        return

    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(11,20,34,0.56)",
        font={"color": "#dce8f2", "family": "Inter, sans-serif"},
        margin={"l": 12, "r": 12, "t": 28, "b": 12},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "font": {"color": "#b9c9d8"},
        },
        hoverlabel={
            "bgcolor": "#102238",
            "bordercolor": "#45d9e8",
            "font": {"color": "#e8f0f7"},
        },
    )
    figure.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor="rgba(145,162,181,0.28)",
        tickfont={"color": "#aebdcb"},
    )
    figure.update_yaxes(
        gridcolor="rgba(145,162,181,0.14)",
        zeroline=False,
        linecolor="rgba(145,162,181,0.18)",
        tickfont={"color": "#aebdcb"},
    )
    st.plotly_chart(
        figure,
        width="stretch",
        config={"displayModeBar": False, "responsive": True},
    )


def render_iot_network(frame, round_metrics, strategy, round_number):
    """Render saved client participation in an illustrative network."""
    required = {"Round", "Strategy", "Client", "Participated"}
    client_rows = {}
    metric_row = None

    def numeric_value(value):
        parsed = pd.to_numeric(value, errors="coerce")
        if pd.isna(parsed):
            return None
        number = float(parsed)
        return number if math.isfinite(number) else None

    if frame is not None and required.issubset(frame.columns):
        round_values = pd.to_numeric(frame["Round"], errors="coerce")
        selected_rows = frame.loc[
            (round_values == round_number) & (frame["Strategy"] == strategy)
        ]
        for _, row in selected_rows.iterrows():
            match = re.fullmatch(
                r"(?:iot_)?client[_\s-]*0?([1-5])",
                str(row["Client"]).strip().lower(),
            )
            if match:
                client_rows[int(match.group(1))] = row

    if round_metrics is not None and {
        "Round", "Strategy", "Participating_Clients"
    }.issubset(round_metrics.columns):
        round_values = pd.to_numeric(round_metrics["Round"], errors="coerce")
        matching_metrics = round_metrics.loc[
            (round_values == round_number)
            & (round_metrics["Strategy"] == strategy)
        ]
        if not matching_metrics.empty:
            metric_row = matching_metrics.iloc[0]

    selected_client = st.selectbox(
        "Inspect a simulated client",
        options=range(1, 6),
        format_func=lambda number: f"Client {number}",
        key="iot_network_selected_client",
    )
    icon_shapes = {
        1: '<path d="M-10 5h20M-7 1a10 10 0 0 1 14 0M-3 -3a5 5 0 0 1 6 0"/><circle cx="0" cy="8" r="1.5" fill="#45d9e8" stroke="none"/>',
        2: '<rect x="-8" y="-8" width="6" height="6" rx="1"/><rect x="2" y="-8" width="6" height="6" rx="1"/><rect x="-8" y="2" width="6" height="6" rx="1"/><rect x="2" y="2" width="6" height="6" rx="1"/>',
        3: '<path d="M-10 4h4l3-9 5 13 3-7h5"/>',
        4: '<rect x="-9" y="-8" width="18" height="5" rx="1"/><rect x="-9" y="1" width="18" height="5" rx="1"/><circle cx="-5" cy="-5.5" r="1" fill="#45d9e8" stroke="none"/><circle cx="-5" cy="3.5" r="1" fill="#45d9e8" stroke="none"/>',
        5: '<circle cx="-6" cy="-5" r="3"/><circle cx="6" cy="-5" r="3"/><circle cx="0" cy="6" r="3"/><path d="M-4-3 0 3 4-3"/>',
    }

    clients = []
    for client_number in range(1, 6):
        row = client_rows.get(client_number)
        participation = None
        if row is not None and pd.notna(row.get("Participated")):
            value = str(row.get("Participated")).strip().lower()
            if value in ("true", "1", "yes"):
                participation = True
            elif value in ("false", "0", "no"):
                participation = False

        energy_before = (
            numeric_value(row.get("Energy_Before"))
            if row is not None else None
        )
        energy_used = (
            numeric_value(row.get("Energy_Used"))
            if row is not None else None
        )
        energy_remaining = (
            numeric_value(row.get("Energy_Remaining"))
            if row is not None else None
        )
        energy_fraction = None
        if energy_before is not None and energy_remaining is not None and energy_before > 0:
            energy_fraction = max(0.0, min(1.0, energy_remaining / energy_before))
        clients.append({
            "id": f"client{client_number}",
            "label": f"Client {client_number}",
            "participated": participation,
            "energy_before": energy_before,
            "energy_used": energy_used,
            "energy_remaining": energy_remaining,
            "energy_fraction": energy_fraction,
        })

    participant_count = (
        numeric_value(metric_row.get("Participating_Clients"))
        if metric_row is not None else None
    )
    if participant_count is not None and participant_count.is_integer():
        participant_count = int(participant_count)
    st.metric(
        "Participating clients",
        f"{participant_count} / 5" if participant_count is not None else "—",
    )

    component_data = {
        "strategy": strategy,
        "round": int(round_number),
        "selected_client": int(selected_client),
        "clients": clients,
    }
    component_json = json.dumps(
        component_data,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    component_json = (
        component_json.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )

    positions = {
        1: (18, 30),
        2: (742, 30),
        3: (18, 340),
        4: (742, 340),
        5: (380, 585),
    }
    upload_paths = {
        1: "M238 86 C285 110 320 180 360 270",
        2: "M742 86 C695 110 660 180 620 270",
        3: "M238 396 C285 396 315 350 360 320",
        4: "M742 396 C695 396 665 350 620 320",
        5: "M490 585 C490 505 490 425 490 352",
    }
    broadcast_paths = {
        1: "M360 270 C320 180 285 110 238 86",
        2: "M620 270 C660 180 695 110 742 86",
        3: "M360 320 C315 350 285 396 238 396",
        4: "M620 320 C665 350 695 396 742 396",
        5: "M490 352 C490 425 490 505 490 585",
    }
    svg_parts = [
        '<svg class="network-svg" viewBox="0 0 980 750" role="img" '
        'aria-label="Illustrative network of five simulated clients and one federated learning server">',
        '<title>Five simulated clients connected to the Federated Learning server</title>',
        '<desc>Saved participation and energy values for the selected strategy and round. Packet animation is illustrative.</desc>',
        '<defs><linearGradient id="serverGlow" x1="0" x2="1" y1="0" y2="1">',
        '<stop offset="0" stop-color="#102d43"/><stop offset="1" stop-color="#0b1c31"/>',
        '</linearGradient></defs>',
    ]
    for client_number, path in upload_paths.items():
        svg_parts.append(
            f'<path id="link-{client_number}" class="network-link" d="{path}"/>'
        )
    svg_parts.extend([
        '<circle class="aggregation-ring outer" cx="490" cy="306" r="68"/>',
        '<circle class="aggregation-ring inner" cx="490" cy="306" r="54"/>',
        '<rect class="server-card" x="360" y="252" width="260" height="108" rx="18"/>',
        '<g transform="translate(400 306)" fill="none" stroke="#69eaff" stroke-width="2">',
        '<rect x="-13" y="-15" width="26" height="11" rx="3"/>',
        '<rect x="-13" y="3" width="26" height="11" rx="3"/>',
        '<circle cx="-7" cy="-9.5" r="1.5" fill="#69eaff"/>',
        '<circle cx="-7" cy="8.5" r="1.5" fill="#69eaff"/></g>',
        '<text class="server-title" x="424" y="297">Federated Learning</text>',
        '<text class="server-subtitle" x="424" y="320">Server · saved round</text>',
    ])
    for client_number in range(1, 6):
        path = upload_paths[client_number]
        reverse_path = broadcast_paths[client_number]
        svg_parts.extend([
            f'<circle class="network-packet upload packet-{client_number}" r="4">',
            f'<animateMotion dur="{3.3 + client_number * 0.18:.2f}s" '
            f'begin="{client_number * 0.16:.2f}s" repeatCount="indefinite" '
            f'path="{path}"/></circle>',
            f'<circle class="network-packet broadcast packet-{client_number}" r="3">',
            f'<animateMotion dur="{3.7 + client_number * 0.18:.2f}s" '
            f'begin="{client_number * 0.16 + 0.5:.2f}s" repeatCount="indefinite" '
            f'path="{reverse_path}"/></circle>',
        ])
    for client_number, (x, y) in positions.items():
        icon = icon_shapes[client_number]
        svg_parts.extend([
            f'<g class="client-node" data-client="{client_number}" '
            'tabindex="0" role="button" aria-label="Client node">',
            f'<g transform="translate({x} {y})">',
            '<rect class="client-card" x="0" y="0" width="220" height="112" rx="15"/>',
            '<circle class="client-icon-halo" cx="28" cy="27" r="18"/>',
            f'<g transform="translate(28 27)" fill="none" stroke="currentColor" '
            f'stroke-width="1.7">{icon}</g>',
            f'<text class="client-name" x="55" y="25">Client {client_number}</text>',
            '<text class="client-state" x="55" y="44">Not available</text>',
            '<text class="client-energy" x="14" y="82">Simulated energy · Not available</text>',
            '<circle class="energy-track" cx="188" cy="79" r="14"/>',
            '<circle class="energy-ring-fill" cx="188" cy="79" r="14" '
            'transform="rotate(-90 188 79)"/>',
            '</g></g>',
        ])
    for client_number in range(1, 6):
        svg_parts.append(
            f'<path class="network-link broadcast-link" '
            f'd="{broadcast_paths[client_number]}"/>'
        )
    svg_parts.extend([
        '<text class="svg-caption" x="490" y="730" text-anchor="middle">',
        'Animation is illustrative; values reflect saved results.</text>',
        '</svg>',
    ])
    svg_markup = "".join(svg_parts)
    component_html = f"""
    <div class="network-shell">
      <style>
        * {{ box-sizing: border-box; }}
        body {{ margin: 0; background: #071321; color: #e6f4ff;
          font-family: Inter, "Segoe UI", sans-serif; }}
        .network-shell {{ border: 1px solid rgba(77, 208, 235, .22);
          border-radius: 20px; padding: 18px; background:
          radial-gradient(ellipse at 50% 42%, rgba(12, 72, 99, .28), transparent 55%),
          linear-gradient(145deg, #0b1c30, #071321 78%); }}
        .network-heading {{ display: flex; justify-content: space-between;
          align-items: flex-start; gap: 12px; margin: 0 4px 10px; flex-wrap: wrap; }}
        .network-eyebrow {{ display: block; color: #74dcec; font: 700 10px/1.5
          "JetBrains Mono", Consolas, monospace; letter-spacing: .14em;
          text-transform: uppercase; }}
        .network-selection {{ display: block; margin-top: 4px; color: #f0f8ff;
          font-size: 15px; font-weight: 650; }}
        .network-scroll {{ width: 100%; overflow-x: auto; overflow-y: hidden; }}
        .network-svg {{ display: block; width: 100%; height: auto;
          max-height: 740px; overflow: visible; }}
        .network-link {{ fill: none; stroke: rgba(66, 153, 183, .28);
          stroke-width: 2; stroke-dasharray: 4 9; }}
        .network-link.broadcast-link {{ stroke: rgba(80, 129, 188, .22);
          stroke-dasharray: 3 10; }}
        .network-link.active {{ stroke: #47d9ec; stroke-width: 2.5;
          stroke-dasharray: 9 10; animation: link-flow 2.2s linear infinite,
          link-glow 2.8s ease-in-out infinite; }}
        .network-link.broadcast-link.active {{ stroke: #668dff; }}
        .server-card {{ fill: url(#serverGlow); stroke: rgba(81, 225, 246, .72);
          stroke-width: 1.4; filter: drop-shadow(0 0 13px rgba(37,194,225,.18)); }}
        .server-title {{ fill: #effaff; font-size: 15px; font-weight: 700; }}
        .server-subtitle {{ fill: #75d7ec; font-size: 12px; }}
        .server-count {{ fill: #aac3d5; font-size: 10px; }}
        .aggregation-ring {{ fill: none; stroke: rgba(53, 211, 235, .42);
          stroke-width: 1.4; transform-box: fill-box; transform-origin: center;
          animation: aggregate-pulse 3.2s ease-out infinite; }}
        .aggregation-ring.inner {{ animation-delay: 1.1s; stroke: rgba(85,145,255,.32); }}
        .network-packet {{ display: none; fill: #78f3ff;
          filter: drop-shadow(0 0 6px #38d9f4); }}
        .network-packet.broadcast {{ fill: #8d9eff;
          filter: drop-shadow(0 0 6px #8092ff); }}
        .network-packet.active {{ display: block; }}
        .client-node {{ cursor: pointer; color: #72dff0; outline: none; }}
        .client-node:hover .client-card {{ stroke: #70e7f2; }}
        .client-node:focus-visible .client-card {{ stroke: #ffffff;
          stroke-width: 2.5; stroke-dasharray: 4 3; }}
        .client-card {{ fill: rgba(10, 30, 48, .96);
          stroke: rgba(95, 169, 197, .34); stroke-width: 1.2;
          transition: fill .2s ease, stroke .2s ease, filter .2s ease; }}
        .client-node.participating .client-card {{ fill: rgba(9, 47, 64, .98);
          stroke: rgba(74, 228, 245, .8); }}
        .client-node.selected .client-card {{ stroke: #7ceeff; stroke-width: 2;
          filter: drop-shadow(0 0 10px rgba(59,221,245,.32)); }}
        .client-node.idle {{ color: #647d8e; }}
        .client-node.idle .client-card {{ fill: rgba(12, 25, 39, .9);
          stroke: rgba(105, 130, 148, .24); }}
        .client-node.unavailable {{ color: #7f91a2; }}
        .client-icon-halo {{ fill: rgba(34, 111, 139, .18);
          stroke: rgba(80, 205, 229, .38); stroke-width: 1; }}
        .client-name {{ fill: #edf8ff; font-size: 13px; font-weight: 700; }}
        .client-state {{ fill: #7ccfdf; font-size: 10px; }}
        .client-node.idle .client-state {{ fill: #8192a2; }}
        .client-energy {{ fill: #abc0cf; font-size: 9px; }}
        .energy-track {{ fill: none; stroke: rgba(117,146,163,.25); stroke-width: 3; }}
        .energy-ring-fill {{ fill: none; stroke: #52e5e9; stroke-width: 3;
          stroke-linecap: round; stroke-dasharray: 88; stroke-dashoffset: 88;
          transition: stroke-dashoffset .35s ease; }}
        .client-node.idle .energy-ring-fill {{ stroke: #7f98a9; }}
        .svg-caption {{ fill: #7790a4; font-size: 11px; }}
        .client-detail {{ margin: 0 5px 2px; padding: 12px 14px;
          border: 1px solid rgba(77,208,235,.2); border-radius: 13px;
          background: rgba(8,24,39,.72); }}
        .client-detail-title {{ color: #e9f8ff; font-size: 13px; font-weight: 700; }}
        .client-detail-values {{ margin: 5px 0 0; color: #a9bfce;
          font: 11px/1.65 "JetBrains Mono", Consolas, monospace;
          white-space: pre-wrap; }}
        .motion-paused * {{ animation-play-state: paused !important; }}
        @keyframes link-flow {{ to {{ stroke-dashoffset: -38; }} }}
        @keyframes link-glow {{ 50% {{ opacity: .48; }} }}
        @keyframes aggregate-pulse {{ 0% {{ opacity: .7; transform: scale(.88); }}
          70%, 100% {{ opacity: 0; transform: scale(1.16); }} }}
        @media (max-width: 700px) {{
          .network-shell {{ padding: 10px; border-radius: 14px; }}
          .network-svg {{ min-width: 720px; }}
          .network-heading {{ margin: 0 2px 6px; }}
        }}
        @media (prefers-reduced-motion: reduce) {{
          *, *::before, *::after {{ animation: none !important;
            scroll-behavior: auto !important; transition: none !important; }}
          .network-packet {{ display: none !important; }}
        }}
      </style>
      <div class="network-heading">
        <div><span class="network-eyebrow">Historical saved simulation</span>
          <strong class="network-selection" id="network-selection"></strong></div>
      </div>
      <div class="network-scroll">{svg_markup}</div>
      <div class="client-detail" aria-live="polite">
        <div class="client-detail-title" id="client-detail-title"></div>
        <div class="client-detail-values" id="client-detail-values"></div>
      </div>
      <script>
        const networkData = {component_json};
        const svg = document.querySelector(".network-svg");
        const networkShell = document.querySelector(".network-shell");
        const motionPreference = window.matchMedia("(prefers-reduced-motion: reduce)");
        function syncNetworkMotion() {{
          const canAnimate = !document.hidden && !motionPreference.matches;
          networkShell.classList.toggle("motion-paused", !canAnimate);
          if (canAnimate) svg.unpauseAnimations();
          else svg.pauseAnimations();
        }}
        const formatEnergy = value => value === null
          ? "Not available" : `${{Number(value).toFixed(2)}} units`;
        const nodes = [...document.querySelectorAll(".client-node")];
        const clientsById = new Map(networkData.clients.map(client =>
          [Number(client.id.replace("client", "")), client]));
        document.getElementById("network-selection").textContent =
          `${{networkData.strategy}} · Round ${{networkData.round}}`;

        function stateLabel(client) {{
          if (client.participated === true) return "Selected · participated";
          if (client.participated === false) return "Idle this round";
          return "Participation · Not available";
        }}
        function showClient(clientNumber) {{
          const client = clientsById.get(clientNumber);
          if (!client) return;
          document.getElementById("client-detail-title").textContent =
            `${{client.label}} · ${{stateLabel(client)}}`;
          document.getElementById("client-detail-values").textContent =
            `Simulated energy before: ${{formatEnergy(client.energy_before)}}\\n` +
            `Simulated energy used: ${{formatEnergy(client.energy_used)}}\\n` +
            `Simulated energy remaining: ${{formatEnergy(client.energy_remaining)}}`;
        }}
        nodes.forEach(node => {{
          const clientNumber = Number(node.dataset.client);
          const client = clientsById.get(clientNumber);
          const state = client ? client.participated : null;
          node.classList.toggle("participating", state === true);
          node.classList.toggle("idle", state === false);
          node.classList.toggle("unavailable", state === null);
          node.classList.toggle("selected",
            clientNumber === networkData.selected_client);
          node.setAttribute("aria-label",
            `${{client.label}}; ${{stateLabel(client)}}`);
          node.querySelector(".client-state").textContent =
            client ? stateLabel(client) : "Participation · Not available";
          const remaining = client ? client.energy_remaining : null;
          node.querySelector(".client-energy").textContent = remaining === null
            ? "Simulated energy · Not available"
            : `Simulated energy remaining · ${{Number(remaining).toFixed(2)}} units`;
          const ring = node.querySelector(".energy-ring-fill");
          const fraction = client ? client.energy_fraction : null;
          if (fraction !== null) {{
            ring.style.strokeDashoffset = String(88 * (1 - fraction));
          }}
          document.querySelectorAll(`.packet-${{clientNumber}}`).forEach(packet => {{
            packet.classList.toggle("active", state === true);
          }});
          document.getElementById(`link-${{clientNumber}}`).classList.toggle(
            "active", state === true);
          node.addEventListener("mouseenter", () => showClient(clientNumber));
          node.addEventListener("focus", () => showClient(clientNumber));
          node.addEventListener("click", () => showClient(clientNumber));
          node.addEventListener("mouseleave", () =>
            showClient(networkData.selected_client));
          node.addEventListener("keydown", event => {{
            if (event.key === "Enter" || event.key === " ") {{
              event.preventDefault();
              showClient(clientNumber);
            }}
          }});
        }});
        document.querySelectorAll(".broadcast-link").forEach((link, index) => {{
          const client = clientsById.get(index + 1);
          link.classList.toggle("active", client && client.participated === true);
        }});
        showClient(networkData.selected_client);
        document.addEventListener("visibilitychange", syncNetworkMotion);
        if (motionPreference.addEventListener) {{
          motionPreference.addEventListener("change", syncNetworkMotion);
        }}
        syncNetworkMotion();
      </script>
    </div>
    """
    st.iframe(
        component_html,
        width="stretch",
        height="content",
        tab_index=0,
        alt="Interactive saved-results network of five simulated IoT clients",
    )
    selected_row = client_rows.get(selected_client)
    if selected_row is None:
        st.info("No saved participation record is available for this client.")
    st.markdown(
        '<div class="network-note">Saved simulation data only; these are not '
        'live devices or traffic. Animation is illustrative.</div>',
        unsafe_allow_html=True,
    )


@st.cache_resource
def run_request_security_demo(test_path):
    """Run one supplied-record security demonstration per cached process."""
    test_data = pd.read_csv(test_path)

    if "Label" not in test_data.columns:
        raise ValueError("Independent test data has no Label column.")

    normal_rows = test_data[test_data["Label"] == 0]
    ddos_rows = test_data[test_data["Label"] == 1]
    if normal_rows.empty or ddos_rows.empty:
        raise ValueError(
            "Independent test data needs normal and DDoS records."
        )

    normal_record = normal_rows.iloc[0].drop(labels=["Label"]).to_dict()
    ddos_record = ddos_rows.iloc[0].drop(labels=["Label"]).to_dict()
    invalid_record = normal_record.copy()
    invalid_record.pop(next(iter(invalid_record)))

    reset_rate_limiter()
    fixed_time = lambda: 1000.0

    normal_result = handle_request(
        normal_record,
        "dashboard-normal-device",
        time_source=fixed_time,
    )
    ddos_result = handle_request(
        ddos_record,
        "dashboard-ddos-device",
        time_source=fixed_time,
    )
    repeated_results = [
        handle_request(
            normal_record,
            "dashboard-repeated-device",
            time_source=fixed_time,
        )
        for _ in range(11)
    ]
    invalid_result = handle_request(
        invalid_record,
        "dashboard-invalid-device",
        time_source=fixed_time,
    )

    results = [
        normal_result,
        ddos_result,
        *repeated_results,
        invalid_result,
    ]
    counts = {
        status: sum(
            result["status"] == status
            for result in results
        )
        for status in ("allowed", "blocked", "limited", "invalid")
    }

    return (
        normal_result,
        ddos_result,
        repeated_results,
        invalid_result,
        counts,
    )


def render_request_security_gateway(
    normal_result,
    ddos_result,
    repeated_results,
    invalid_result,
    request_counts,
):
    """Render the supplied-record demo results as an animated visual layer."""
    scenarios = [
        ("normal", "Normal request", [normal_result]),
        ("ddos", "DDoS-labeled request", [ddos_result]),
        ("repeated", "Repeated-request burst", repeated_results),
        ("invalid", "Invalid record", [invalid_result]),
    ]
    requests = []
    for scenario, scenario_label, scenario_results in scenarios:
        for request_number, result in enumerate(scenario_results, start=1):
            prediction = result["prediction"]
            requests.append({
                "scenario": scenario,
                "scenario_label": scenario_label,
                "request_number": (
                    request_number if scenario == "repeated" else None
                ),
                "status": result["status"],
                "reason": result["reason"],
                "prediction": (
                    int(prediction) if prediction is not None else None
                ),
            })

    component_data = {
        "requests": requests,
        "counts": {
            status: int(request_counts[status])
            for status in ("allowed", "blocked", "limited", "invalid")
        },
    }
    component_json = json.dumps(
        component_data,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    component_json = (
        component_json.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    svg_markup = """
      <svg id="security-gateway-svg" class="security-svg"
           viewBox="0 0 980 530" role="img"
           aria-label="Request security gateway processing supplied demo records">
        <title>Request security gateway outcomes</title>
        <desc>Packets follow the actual returned allowed, blocked, rate-limited, or invalid status for each supplied-record request.</desc>
        <defs>
          <linearGradient id="gateway-fill" x1="0" x2="1" y1="0" y2="1">
            <stop offset="0" stop-color="#15354b"/>
            <stop offset="1" stop-color="#0b1c31"/>
          </linearGradient>
          <filter id="gateway-glow" x="-60%" y="-60%" width="220%" height="220%">
            <feGaussianBlur stdDeviation="7" result="blur"/>
            <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
          </filter>
        </defs>
        <text class="svg-section-label" x="24" y="24">INCOMING SUPPLIED RECORDS</text>
        <text class="svg-section-label" x="721" y="24">RESULT LANES</text>

        <g id="source-normal" class="source-card" data-request-index="0"
           tabindex="0" role="button" aria-label="Normal request">
          <rect x="22" y="42" width="238" height="68" rx="13"/>
          <circle class="source-icon" cx="48" cy="76" r="13"/>
          <path class="source-glyph" d="M42 76h12M48 70v12"/>
          <text class="source-title" x="72" y="70">Normal request</text>
          <text class="source-status" id="source-status-0" x="72" y="91">Not available</text>
        </g>
        <g id="source-ddos" class="source-card" data-request-index="1"
           tabindex="0" role="button" aria-label="DDoS-labeled request">
          <rect x="22" y="128" width="238" height="68" rx="13"/>
          <circle class="source-icon ddos" cx="48" cy="162" r="13"/>
          <path class="source-glyph" d="M42 162h12M48 156v12"/>
          <text class="source-title" x="72" y="156">DDoS-labeled request</text>
          <text class="source-status" id="source-status-1" x="72" y="177">Not available</text>
        </g>
        <g id="source-repeated" class="source-card repeated"
           role="group" aria-label="Repeated-request burst">
          <rect x="22" y="214" width="238" height="142" rx="13"/>
          <text class="source-title" x="40" y="239">Repeated-request burst</text>
          <text class="source-status" id="burst-count" x="40" y="257">Not available</text>
          <g id="burst-items"></g>
        </g>
        <g id="source-invalid" class="source-card"
           tabindex="0" role="button" aria-label="Invalid record">
          <rect x="22" y="392" width="238" height="68" rx="13"/>
          <circle class="source-icon invalid" cx="48" cy="426" r="13"/>
          <path class="source-glyph" d="m43 421 10 10m0-10-10 10"/>
          <text class="source-title" x="72" y="420">Invalid record</text>
          <text class="source-status" id="source-status-invalid" x="72" y="441">Not available</text>
        </g>

        <path class="incoming-trace" d="M260 76 C335 76 365 258 430 280"/>
        <path class="incoming-trace" d="M260 162 C340 162 372 270 430 280"/>
        <path class="incoming-trace repeated-trace" d="M260 285 C330 285 370 280 430 280"/>
        <path class="incoming-trace" d="M260 426 C340 426 372 300 430 280"/>

        <path class="lane-trace allowed" d="M568 280 C640 270 655 78 718 78"/>
        <path class="lane-trace blocked" d="M568 280 Q604 280 620 228 T718 185"/>
        <path class="lane-trace limited" d="M568 280 Q598 280 606 322 T718 292"/>
        <path class="lane-trace invalid" d="M568 280 C640 300 655 405 718 405"/>

        <path class="gateway-halo" d="M500 208 563 232 558 292
          Q553 336 500 360 Q447 336 442 292 L437 232Z"/>
        <path class="gateway-shield" d="M500 218 553 239 549 289
          Q545 326 500 347 Q455 326 451 289 L447 239Z"
          filter="url(#gateway-glow)"/>
        <path class="shield-mark" d="m478 282 15 15 31-34"/>
        <text class="gateway-title" x="500" y="373" text-anchor="middle">SECURITY GATEWAY</text>
        <text class="gateway-caption" x="500" y="391" text-anchor="middle">demo outcomes</text>

        <g class="outcome-lane allowed">
          <rect x="718" y="46" width="238" height="64" rx="13"/>
          <circle cx="741" cy="78" r="7"/>
          <text class="lane-title" x="760" y="73">Allowed</text>
        </g>
        <g class="outcome-lane blocked">
          <rect x="718" y="153" width="238" height="64" rx="13"/>
          <circle cx="741" cy="185" r="7"/>
          <text class="lane-title" x="760" y="180">Blocked</text>
        </g>
        <g class="outcome-lane limited">
          <rect x="718" y="260" width="238" height="64" rx="13"/>
          <circle cx="741" cy="292" r="7"/>
          <text class="lane-title" x="760" y="287">Rate-limited</text>
        </g>
        <g class="outcome-lane invalid">
          <rect x="718" y="373" width="238" height="64" rx="13"/>
          <circle cx="741" cy="405" r="7"/>
          <text class="lane-title" x="760" y="400">Invalid</text>
        </g>
        <g id="request-packets"></g>
        <text class="svg-footnote" x="490" y="502" text-anchor="middle">
          Each packet color and destination reflects that request's returned status.</text>
      </svg>
    """
    component_html = f"""
    <div class="security-gateway-shell">
      <style>
        * {{ box-sizing: border-box; }}
        body {{ margin: 0; color: #e7f2fb; background: #071321;
          font-family: Inter, "Segoe UI", sans-serif; }}
        .security-gateway-shell {{ border: 1px solid rgba(69,217,232,.23);
          border-radius: 20px; padding: 16px;
          background: radial-gradient(ellipse at 51% 47%, rgba(19,72,98,.24), transparent 49%),
          linear-gradient(145deg,#0b1c30,#071321 78%); }}
        .gateway-heading {{ display:flex; justify-content:space-between;
          align-items:center; gap:12px; flex-wrap:wrap; margin:0 3px 8px; }}
        .gateway-kicker {{ color:#75ddec; font:700 10px/1.5 "JetBrains Mono",Consolas,monospace;
          letter-spacing:.14em; text-transform:uppercase; }}
        .gateway-title-text {{ display:block; margin-top:3px; font-size:15px;
          font-weight:700; color:#f0f8ff; }}
        .replay-button {{ border:1px solid rgba(77,222,239,.5); border-radius:10px;
          padding:9px 13px; color:#dffaff; background:rgba(22,93,119,.35);
          font:650 12px Inter,"Segoe UI",sans-serif; cursor:pointer;
          transition:background .2s ease, box-shadow .2s ease; }}
        .replay-button:hover,.replay-button:focus-visible {{ background:rgba(29,125,151,.55);
          box-shadow:0 0 16px rgba(55,215,235,.24); outline:none; }}
        .security-svg {{ display:block; width:100%; height:auto; }}
        .security-svg-scroll {{ width:100%; overflow-x:auto; overflow-y:hidden; }}
        .svg-section-label {{ fill:#7595a9; font:700 10px "JetBrains Mono",Consolas,monospace;
          letter-spacing:.11em; }}
        .source-card rect {{ fill:rgba(11,30,47,.95); stroke:rgba(87,173,198,.34);
          stroke-width:1.2; transition:stroke .18s ease,fill .18s ease; }}
        .source-card {{ cursor:pointer; outline:none; }}
        .source-card:hover rect,.source-card:focus rect {{ stroke:#5ad8e9; fill:rgba(16,49,66,.96); }}
        .source-card:focus-visible rect {{ stroke:#ffffff; stroke-width:2.5;
          stroke-dasharray:4 3; }}
        .source-card.repeated {{ cursor:default; }}
        .source-icon {{ fill:rgba(59,206,222,.14); stroke:#50dce8; stroke-width:1.4; }}
        .source-icon.ddos {{ fill:rgba(255,87,105,.14); stroke:#ff6876; }}
        .source-icon.invalid {{ fill:rgba(167,142,220,.15); stroke:#b0a1d9; }}
        .source-glyph {{ fill:none; stroke:#8df2f5; stroke-width:1.5; stroke-linecap:round; }}
        .source-title {{ fill:#e7f4fb; font-size:12px; font-weight:700; }}
        .source-status {{ fill:#9bb2c1; font-size:10px; }}
        .source-status.allowed {{ fill:#70e6d5; }}
        .source-status.blocked {{ fill:#ff7886; }}
        .source-status.limited {{ fill:#f2c56b; }}
        .source-status.invalid {{ fill:#b4a4dc; }}
        .incoming-trace {{ fill:none; stroke:rgba(62,156,182,.24); stroke-width:1.5;
          stroke-dasharray:3 7; }}
        .lane-trace {{ fill:none; stroke-width:2; stroke-dasharray:5 8; opacity:.5; }}
        .lane-trace.allowed {{ stroke:#37d8c6; }}
        .lane-trace.blocked {{ stroke:#ff6574; }}
        .lane-trace.limited {{ stroke:#e9b64f; }}
        .lane-trace.invalid {{ stroke:#ad9bd6; }}
        .gateway-halo {{ fill:rgba(51,210,231,.07); stroke:rgba(58,212,234,.27);
          stroke-width:1; }}
        .gateway-shield {{ fill:url(#gateway-fill); stroke:#5fe7f1; stroke-width:1.6; }}
        .shield-mark {{ fill:none; stroke:#8cf6f5; stroke-width:4;
          stroke-linecap:round; stroke-linejoin:round; }}
        .gateway-title {{ fill:#c6faff; font:700 10px "JetBrains Mono",Consolas,monospace;
          letter-spacing:.09em; }}
        .gateway-caption {{ fill:#7795a7; font-size:10px; }}
        .outcome-lane rect {{ fill:rgba(12,28,44,.84); stroke-width:1.1; }}
        .outcome-lane.allowed rect {{ stroke:rgba(55,216,198,.48); }}
        .outcome-lane.blocked rect {{ stroke:rgba(255,101,116,.48); }}
        .outcome-lane.limited rect {{ stroke:rgba(233,182,79,.48); }}
        .outcome-lane.invalid rect {{ stroke:rgba(173,155,214,.48); }}
        .outcome-lane.allowed circle {{ fill:#37d8c6; filter:drop-shadow(0 0 5px #37d8c6); }}
        .outcome-lane.blocked circle {{ fill:#ff6574; filter:drop-shadow(0 0 5px #ff6574); }}
        .outcome-lane.limited circle {{ fill:#e9b64f; filter:drop-shadow(0 0 5px #e9b64f); }}
        .outcome-lane.invalid circle {{ fill:#ad9bd6; filter:drop-shadow(0 0 5px #ad9bd6); }}
        .lane-title {{ fill:#eaf4fb; font-size:12px; font-weight:700; }}
        .lane-count {{ fill:#9fb4c2; font-size:10px; }}
        .burst-dot {{ cursor:pointer; stroke:#081523; stroke-width:1.4; }}
        .burst-dot:focus-visible,.request-packet:focus-visible {{ stroke:#ffffff;
          stroke-width:2.5; filter:drop-shadow(0 0 7px #ffffff); outline:none; }}
        .burst-dot.allowed {{ fill:#37d8c6; }}
        .burst-dot.blocked {{ fill:#ff6574; }}
        .burst-dot.limited {{ fill:#e9b64f; }}
        .burst-dot.invalid {{ fill:#ad9bd6; }}
        .burst-number {{ fill:#06131f; font-size:8px; font-weight:800;
          text-anchor:middle; dominant-baseline:central; pointer-events:none; }}
        .request-packet {{ display:block; cursor:pointer; stroke:#f5fbff; stroke-width:1.5; }}
        .request-packet.allowed {{ fill:#37d8c6; filter:drop-shadow(0 0 6px #37d8c6); }}
        .request-packet.blocked {{ fill:#ff6574; filter:drop-shadow(0 0 6px #ff6574); }}
        .request-packet.limited {{ fill:#e9b64f; filter:drop-shadow(0 0 6px #e9b64f); }}
        .request-packet.invalid {{ fill:#ad9bd6; filter:drop-shadow(0 0 6px #ad9bd6); }}
        .svg-footnote {{ fill:#718a9c; font-size:10px; }}
        .request-reason-panel {{ margin:4px 3px 12px; padding:11px 13px;
          border:1px solid rgba(77,208,235,.2); border-radius:12px;
          background:rgba(8,24,39,.72); }}
        .reason-title {{ color:#e8f7ff; font-size:12px; font-weight:700; }}
        .reason-text {{ margin-top:4px; color:#b0c2cf; font-size:11px; line-height:1.55; }}
        .prediction-text {{ margin-top:4px; color:#82cbd9; font:10px "JetBrains Mono",Consolas,monospace; }}
        .tally-strip {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr));
          gap:8px; margin:0 3px 3px; }}
        .tally-item {{ display:flex; justify-content:space-between; gap:8px;
          padding:9px 11px; border:1px solid rgba(82,159,184,.2);
          border-radius:10px; background:rgba(10,28,44,.74);
          color:#aec2cf; font-size:11px; }}
        .tally-item strong {{ color:#effaff; font:700 13px "JetBrains Mono",Consolas,monospace; }}
        .tally-item.allowed strong {{ color:#70e6d5; }}
        .tally-item.blocked strong {{ color:#ff7886; }}
        .tally-item.limited strong {{ color:#f2c56b; }}
        .tally-item.invalid strong {{ color:#b4a4dc; }}
        @media (max-width:680px) {{
          .security-gateway-shell {{ padding:10px; border-radius:14px; }}
          .security-svg {{ min-width:760px; }}
          .tally-strip {{ grid-template-columns:repeat(2,minmax(0,1fr)); }}
        }}
        @media (prefers-reduced-motion:reduce) {{
          *,*::before,*::after {{ animation:none !important; transition:none !important; }}
          .request-packet {{ display:none !important; }}
        }}
      </style>
      <div class="gateway-heading">
        <div><span class="gateway-kicker">Request security demo on supplied records</span>
          <strong class="gateway-title-text">Request security gateway</strong></div>
        <button class="replay-button" id="replay-demo" type="button">Replay demo</button>
      </div>
      <div class="security-svg-scroll">{svg_markup}</div>
      <div class="request-reason-panel" aria-live="polite">
        <div class="reason-title" id="reason-title"></div>
        <div class="reason-text" id="reason-text"></div>
        <div class="prediction-text" id="prediction-text"></div>
      </div>
      <div class="tally-strip" id="tally-strip" aria-label="Demo outcome counts"></div>
      <script>
        const demoData = {component_json};
        const svg = document.getElementById("security-gateway-svg");
        const svgNamespace = "http://www.w3.org/2000/svg";
        const outcomeNames = ["allowed", "blocked", "limited", "invalid"];
        const requests = demoData.requests;
        const packetLayer = document.getElementById("request-packets");
        const laneY = {{allowed: 78, blocked: 185, limited: 292, invalid: 405}};
        const motionPreference = window.matchMedia("(prefers-reduced-motion: reduce)");

        function syncPacketMotion() {{
          if (document.hidden || motionPreference.matches) svg.pauseAnimations();
          else svg.unpauseAnimations();
        }}

        function sourceY(request) {{
          if (request.scenario === "normal") return 76;
          if (request.scenario === "ddos") return 162;
          if (request.scenario === "repeated") return 285;
          return 426;
        }}
        function packetPath(request, startY) {{
          if (request.status === "allowed") {{
            return `M260 ${{startY}} C340 ${{startY}} 375 280 438 280 C535 280 630 ${{laneY.allowed}} 718 ${{laneY.allowed}}`;
          }}
          if (request.status === "blocked") {{
            return `M260 ${{startY}} C340 ${{startY}} 375 280 438 280 Q492 280 520 235 C568 188 634 185 718 ${{laneY.blocked}}`;
          }}
          if (request.status === "limited") {{
            return `M260 ${{startY}} C340 ${{startY}} 375 280 438 280 Q500 280 520 330 C566 350 640 292 718 ${{laneY.limited}}`;
          }}
          return `M260 ${{startY}} C340 ${{startY}} 375 280 438 280 C508 280 520 410 568 420 C624 430 660 ${{laneY.invalid}} 718 ${{laneY.invalid}}`;
        }}
        function showRequest(index) {{
          const request = requests[index];
          if (!request) return;
          const suffix = request.scenario === "repeated"
            ? ` · request ${{request.request_number}} of ${{requests.filter(item => item.scenario === "repeated").length}}`
            : "";
          document.getElementById("reason-title").textContent =
            `${{request.scenario_label}}${{suffix}} · ${{request.status.toUpperCase()}}`;
          document.getElementById("reason-text").textContent = request.reason;
          document.getElementById("prediction-text").textContent =
            request.prediction === null
              ? "Prediction · Not available"
              : `Prediction · ${{request.prediction}}`;
        }}
        function bindDetails(element, index) {{
          element.addEventListener("mouseenter", () => showRequest(index));
          element.addEventListener("focus", () => showRequest(index));
          element.addEventListener("click", () => showRequest(index));
          element.addEventListener("keydown", event => {{
            if (event.key === "Enter" || event.key === " ") {{
              event.preventDefault();
              showRequest(index);
            }}
          }});
        }}
        function addBurstItems() {{
          const group = document.getElementById("burst-items");
          requests.forEach((request, index) => {{
            if (request.scenario !== "repeated") return;
            const repeatedIndex = request.request_number - 1;
            const x = 48 + (repeatedIndex % 4) * 49;
            const y = 282 + Math.floor(repeatedIndex / 4) * 25;
            const dot = document.createElementNS(svgNamespace, "circle");
            dot.setAttribute("cx", String(x));
            dot.setAttribute("cy", String(y));
            dot.setAttribute("r", "8");
            dot.setAttribute("class", `burst-dot ${{request.status}}`);
            dot.setAttribute("tabindex", "0");
            dot.setAttribute("role", "button");
            dot.setAttribute("aria-label",
              `Repeated request ${{request.request_number}} · ${{request.status}}`);
            group.appendChild(dot);
            const number = document.createElementNS(svgNamespace, "text");
            number.setAttribute("x", String(x));
            number.setAttribute("y", String(y));
            number.setAttribute("class", "burst-number");
            number.textContent = String(request.request_number);
            group.appendChild(number);
            bindDetails(dot, index);
          }});
          document.getElementById("burst-count").textContent =
            `${{requests.filter(item => item.scenario === "repeated").length}} individual results · returned order`;
        }}
        function addPackets() {{
          requests.forEach((request, index) => {{
            const packet = document.createElementNS(svgNamespace, "circle");
            packet.setAttribute("r", request.scenario === "repeated" ? "4.5" : "6");
            packet.setAttribute("class", `request-packet ${{request.status}}`);
            packet.setAttribute("tabindex", "0");
            packet.setAttribute("role", "button");
            packet.setAttribute("aria-label",
              `${{request.scenario_label}} · ${{request.status}}`);
            const motion = document.createElementNS(svgNamespace, "animateMotion");
            motion.setAttribute("dur", "0.72s");
            motion.setAttribute("begin", `${{index * 0.78}}s`);
            motion.setAttribute("fill", "freeze");
            motion.setAttribute("path", packetPath(request, sourceY(request)));
            packet.appendChild(motion);
            packetLayer.appendChild(packet);
            bindDetails(packet, index);
          }});
        }}
        function setSourceStatuses() {{
          [
            [0, "source-normal", "source-status-0"],
            [1, "source-ddos", "source-status-1"],
            [requests.length - 1, "source-invalid", "source-status-invalid"],
          ].forEach(([index, sourceId, statusId]) => {{
            const element = document.getElementById(statusId);
            const request = requests[index];
            element.textContent = request.status.toUpperCase();
            element.classList.add(request.status);
            bindDetails(document.getElementById(sourceId), index);
          }});
        }}
        function setTallies() {{
          const strip = document.getElementById("tally-strip");
          outcomeNames.forEach(status => {{
            const item = document.createElement("div");
            item.className = `tally-item ${{status}}`;
            const label = document.createElement("span");
            label.textContent = status === "limited" ? "Rate-limited" :
              status.charAt(0).toUpperCase() + status.slice(1);
            const count = document.createElement("strong");
            count.textContent = String(demoData.counts[status]);
            item.append(label, count);
            strip.appendChild(item);
          }});
        }}
        function replay() {{
          if (document.hidden || motionPreference.matches) return;
          svg.pauseAnimations();
          svg.setCurrentTime(0);
          svg.unpauseAnimations();
        }}
        setSourceStatuses();
        addBurstItems();
        addPackets();
        setTallies();
        document.getElementById("replay-demo").addEventListener("click", replay);
        showRequest(0);
        document.addEventListener("visibilitychange", syncPacketMotion);
        if (motionPreference.addEventListener) {{
          motionPreference.addEventListener("change", syncPacketMotion);
        }}
        syncPacketMotion();
      </script>
    </div>
    """
    st.iframe(
        component_html,
        width="stretch",
        height="content",
        tab_index=0,
        alt="Interactive request security gateway showing supplied-record demo outcomes",
    )


results_path = RESULTS_DIR / "experiment_results.csv"
participation_path = WEEK3_RESULTS_DIR / "participation.csv"
round_metrics_path = WEEK3_RESULTS_DIR / "round_metrics.csv"
multi_seed_results_path = PROJECT_DIR / "multi_seed_results.csv"

results, results_error = load_saved_csv(results_path)
participation, participation_error = load_saved_csv(participation_path)
round_metrics, round_metrics_error = load_saved_csv(round_metrics_path)
multi_seed_results, multi_seed_results_error = load_saved_csv(
    multi_seed_results_path
)

participation_ready = participation is not None
if participation_ready:
    participation = participation.copy()
    participation["Participated"] = (
        participation["Participated"]
        .astype(str)
        .str.lower()
        .map({"true": True, "false": False})
    )
    if participation["Participated"].isna().any():
        participation_ready = False
        participation_error = (
            "Participation CSV contains invalid status values."
        )

results_available = results is not None
energy_data_available = (
    participation_ready and round_metrics is not None
)
standard = experiment_row(results, "Standard FedAvg")
energy_aware = experiment_row(results, "Energy-aware FedAvg")
seed_performance = {
    strategy: mean_seed_metrics(multi_seed_results, strategy)
    for strategy in ("Standard FedAvg", "Energy-aware FedAvg")
}
use_seed_performance = all(
    metrics is not None for metrics in seed_performance.values()
)

st.sidebar.markdown(
    """
    <div style="padding: 10px 0 16px;">
      <div class="research-kicker">Research console</div>
      <div style="color:#e8f0f7;font-size:1.05rem;font-weight:650;">
        IoT / Federated AI
      </div>
      <div style="color:#8495a8;font-size:0.78rem;margin-top:5px;">
        Security and energy evaluation
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

section = st.sidebar.radio(
    "Workspace",
    [
        "Overview",
        "Federated Learning + Energy Analysis",
        "IoT Client Network",
        "Threat Detection",
    ],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.caption("DATA STATUS")
if results_available and energy_data_available:
    st.sidebar.markdown("● Saved experiment files loaded")
else:
    st.sidebar.markdown("○ Some saved experiment files unavailable")
st.sidebar.caption("File-backed research dashboard · no live monitoring")

if section == "Overview":
    st.markdown(
        """
        <div class="research-hero">
          <div class="research-title">
            IoT Intrusion Detection with Federated Learning
          </div>
          <p class="research-description">
            Saved Standard FedAvg and energy-aware results, simulated client
            participation, and a supplied-record request-security demonstration.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    client_count = (
        participation["Client"].nunique()
        if participation_ready and "Client" in participation.columns
        else "—"
    )
    round_count = (
        int(participation["Round"].max())
        if participation_ready and "Round" in participation.columns
        else "—"
    )
    render_kpi_cards([
        {
            "label": "Standard FedAvg accuracy",
            "value": metric_value(standard, "Accuracy", percent=True),
        },
        {
            "label": "Energy-aware accuracy",
            "value": metric_value(energy_aware, "Accuracy", percent=True),
        },
        {"label": "Simulated clients", "value": client_count},
        {"label": "Recorded rounds", "value": round_count},
    ])

    st.markdown(
        '<div class="status-strip">'
        '<span class="status-strip-label">FLOW</span>'
        '<span class="status-strip-copy">Devices → MQTT → Security → Allow/Block</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    render_status_banner(
        "CAVEAT",
        "Saved results only; no live monitoring or training. "
        "Energy values are simulation estimates, not device measurements.",
    )

    if results_available:
        unavailable = (
            results[results["Status"] == "unavailable"]
            if "Status" in results.columns
            else pd.DataFrame()
        )
        if not unavailable.empty:
            st.warning(
                "Some security-defense experiments are marked unavailable "
                "in the saved results. Their metrics remain blank."
            )
    else:
        st.warning(results_error)

elif section == "Federated Learning + Energy Analysis":
    st.markdown(
        '<div class="section-heading">Federated learning + energy comparison</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-subtitle">Compare detection performance, simulated client selection, and simulated energy across the two federated strategies.</div>',
        unsafe_allow_html=True,
    )

    accuracy_source = (
        "mean of 5 seeds"
        if use_seed_performance
        else "saved single run"
    )
    standard_accuracy = (
        f"{seed_performance['Standard FedAvg']['Accuracy']:.2%}"
        if use_seed_performance
        else metric_value(standard, "Accuracy", percent=True)
    )
    energy_aware_accuracy = (
        f"{seed_performance['Energy-aware FedAvg']['Accuracy']:.2%}"
        if use_seed_performance
        else metric_value(energy_aware, "Accuracy", percent=True)
    )

    standard_energy = (
        pd.to_numeric(
            standard.get("Total_Simulated_Energy_Used"),
            errors="coerce",
        )
        if standard is not None
        else None
    )
    energy_aware_energy = (
        pd.to_numeric(
            energy_aware.get("Total_Simulated_Energy_Used"),
            errors="coerce",
        )
        if energy_aware is not None
        else None
    )
    simulated_reduction = "—"
    if (
        standard_energy is not None
        and energy_aware_energy is not None
        and pd.notna(standard_energy)
        and pd.notna(energy_aware_energy)
        and float(standard_energy) > 0
    ):
        simulated_reduction = (
            f"{(float(standard_energy) - float(energy_aware_energy)) / float(standard_energy) * 100:.2f}%"
        )

    render_kpi_cards([
        {
            "label": f"Standard accuracy · {accuracy_source}",
            "value": standard_accuracy,
        },
        {
            "label": f"Energy-aware accuracy · {accuracy_source}",
            "value": energy_aware_accuracy,
        },
        {
            "label": "Standard simulated energy",
            "value": metric_value(
                standard,
                "Total_Simulated_Energy_Used",
            ),
        },
        {
            "label": "Energy-aware simulated energy",
            "value": metric_value(
                energy_aware,
                "Total_Simulated_Energy_Used",
            ),
        },
        {
            "label": "Estimated simulated reduction",
            "value": simulated_reduction,
        },
    ], columns=5)
    if not use_seed_performance:
        seed_fallback_reason = (
            multi_seed_results_error
            or "the file does not contain five complete seed rows for both strategies"
        )
        st.caption(
            "Five-seed averages unavailable "
            f"({seed_fallback_reason}); accuracy uses the saved single-run "
            "experiment results."
        )
    render_status_banner(
        "SIMULATED ENERGY",
        "Energy values are simulation estimates, not physical measurements.",
    )
    if not results_available:
        st.warning(results_error)
    if not energy_data_available:
        st.warning(
            participation_error
            if not participation_ready
            else round_metrics_error
        )

    st.markdown("**Federated learning steps**")
    steps = [
        (
            "Select clients",
            "The strategy selects clients to contribute each round.",
        ),
        (
            "Train locally",
            "Each selected client trains on its local data for 3 epochs.",
        ),
        (
            "Check updates",
            "The defense checks update validity, norm, and peer direction.",
        ),
        (
            "Aggregate",
            "Accepted client models are weighted by dataset size.",
        ),
        (
            "Evaluate",
            "The final model is tested independently; saved metrics report results.",
        ),
    ]
    step_columns = st.columns(5)
    for step_column, (title, description) in zip(step_columns, steps):
        step_column.markdown(f"**{title}**")
        step_column.caption(description)

    st.subheader("Simulated per-client participation")
    participation_fields = {"Strategy", "Round", "Client", "Participated"}
    if (
        participation_ready
        and participation_fields.issubset(participation.columns)
    ):
        strategies = ("Standard FedAvg", "Energy-aware FedAvg")
        clients = sorted(
            participation["Client"].dropna().unique(),
            key=lambda value: str(value),
        )
        participation_rows = []
        zero_selection_by_strategy = {strategy: [] for strategy in strategies}
        complete_by_strategy = {strategy: True for strategy in strategies}

        def format_client_names(client_values):
            names = []
            for value in client_values:
                match = re.fullmatch(
                    r"(?:iot_)?client[_\s-]*0?([1-5])",
                    str(value).strip().lower(),
                )
                names.append(
                    f"Client {match.group(1)}"
                    if match
                    else str(value)
                )
            return ", ".join(names)

        for client in clients:
            table_row = {"Client": format_client_names([client])}
            for strategy in strategies:
                client_rows = participation.loc[
                    participation["Strategy"].eq(strategy)
                    & participation["Client"].eq(client)
                ]
                if client_rows.empty:
                    selected_rounds = None
                    complete_by_strategy[strategy] = False
                else:
                    selected = client_rows.loc[
                        client_rows["Participated"].eq(True)
                    ]
                    round_values = pd.to_numeric(
                        selected["Round"], errors="coerce"
                    ).dropna()
                    selected_rounds = sorted(
                        set(round_values.astype(int).tolist())
                    )
                    if (
                        client_rows["Participated"].notna().all()
                        and not selected_rounds
                    ):
                        zero_selection_by_strategy[strategy].append(
                            format_client_names([client])
                        )

                table_row[f"{strategy} selected rounds"] = (
                    "Not available"
                    if selected_rounds is None
                    else ", ".join(map(str, selected_rounds)) or "None"
                )
                table_row[f"{strategy} Total selections"] = (
                    "—"
                    if selected_rounds is None
                    else len(selected_rounds)
                )
            participation_rows.append(table_row)

        st.dataframe(
            pd.DataFrame(participation_rows),
            hide_index=True,
            width="stretch",
            height=260,
        )
        zero_selection_summary = "; ".join(
            "{}: {}".format(
                strategy,
                (
                    ", ".join(zero_selection_by_strategy[strategy]) or "none"
                    if complete_by_strategy[strategy]
                    else "not available"
                ),
            )
            for strategy in strategies
        )
        st.caption(
            "Simulated participation · clients selected zero times: "
            f"{zero_selection_summary}."
        )
    else:
        st.warning(
            participation_error
            or "Saved simulated participation records are unavailable."
        )

    st.subheader(
        "Strategy comparison"
        + (" · mean of 5 seeds" if use_seed_performance else " · saved results")
    )
    metric_fields = ["Accuracy", "Precision", "Recall", "F1_Score"]
    strategies = ("Standard FedAvg", "Energy-aware FedAvg")
    if use_seed_performance:
        performance_data = pd.DataFrame([
            {
                "Experiment": strategy,
                **seed_performance[strategy],
            }
            for strategy in strategies
        ])
    elif (
        results_available
        and "Experiment" in results.columns
        and all(field in results.columns for field in metric_fields)
    ):
        completed_results = results
        if "Status" in results.columns:
            completed_results = results.loc[
                results["Status"].eq("completed")
            ]
        performance_data = completed_results.loc[
            completed_results["Experiment"].isin(strategies),
            ["Experiment"] + metric_fields,
        ].copy()
    else:
        performance_data = pd.DataFrame()

    for field in metric_fields:
        if field in performance_data.columns:
            performance_data[field] = pd.to_numeric(
                performance_data[field], errors="coerce"
            )
    if not performance_data.empty:
        performance_data = performance_data.dropna(
            subset=metric_fields,
            how="all",
        )
    if not performance_data.empty:
        performance_long = performance_data.melt(
            id_vars="Experiment",
            var_name="Metric",
            value_name="Score",
        )
        performance_figure = (
            px.bar(
                performance_long,
                x="Experiment",
                y="Score",
                color="Metric",
                barmode="group",
                color_discrete_sequence=CHART_COLORS,
                labels={"Score": "Score (0–1)"},
            )
            if px is not None
            else None
        )
        render_chart(
            performance_figure,
            performance_data.set_index("Experiment"),
        )
    else:
        st.info("Saved strategy comparison metrics are unavailable.")

    st.subheader("Simulated energy by round")
    if (
        round_metrics is not None
        and not round_metrics.empty
        and {"Round", "Strategy", "Energy_Used"}.issubset(
            round_metrics.columns
        )
    ):
        energy_chart_data = round_metrics[
            ["Round", "Strategy", "Energy_Used"]
        ].copy()
        energy_chart_data["Round"] = pd.to_numeric(
            energy_chart_data["Round"], errors="coerce"
        )
        energy_chart_data["Energy_Used"] = pd.to_numeric(
            energy_chart_data["Energy_Used"], errors="coerce"
        )
        energy_chart_data = energy_chart_data.dropna(
            subset=["Round", "Energy_Used"]
        )
        energy_chart_data = (
            energy_chart_data.groupby(
                ["Round", "Strategy"], as_index=False
            )["Energy_Used"]
            .sum()
        )
        energy_chart_wide = energy_chart_data.pivot(
            index="Round",
            columns="Strategy",
            values="Energy_Used",
        )
        energy_round_figure = (
            px.line(
                energy_chart_data,
                x="Round",
                y="Energy_Used",
                color="Strategy",
                markers=True,
                color_discrete_sequence=CHART_COLORS,
                labels={
                    "Round": "Round",
                    "Energy_Used": "Simulated energy",
                },
            )
            if px is not None
            else None
        )
        render_chart(
            energy_round_figure,
            energy_chart_wide,
            chart_type="line",
        )
    else:
        st.info("Saved simulated energy-by-round data is unavailable.")

    with st.expander("Raw saved results", expanded=False):
        if results_available:
            st.subheader("Experiment results")
            st.dataframe(
                results,
                hide_index=True,
                width="stretch",
                height=320,
            )
        else:
            st.warning(results_error)

        if round_metrics is not None:
            st.subheader("Saved round metrics (simulated energy)")
            st.caption("Energy values in this table are simulated estimates.")
            st.dataframe(
                round_metrics,
                hide_index=True,
                width="stretch",
                height=320,
            )
        else:
            st.warning(round_metrics_error)

        if participation_ready:
            st.subheader("Saved participation (simulated)")
            st.caption(
                "Participation records are simulated; energy fields are "
                "simulation estimates."
            )
            st.dataframe(
                participation,
                hide_index=True,
                width="stretch",
                height=320,
            )
        else:
            st.warning(participation_error)

    if results_available and "Status" in results.columns:
        unavailable = results[results["Status"] == "unavailable"]
        if not unavailable.empty:
            st.warning(
                "Security-defense experiment rows are unavailable in the "
                "saved results and are not represented as metrics."
            )

elif section == "IoT Client Network":
    st.markdown(
        '<div class="section-heading">Which clients participated in this saved round?</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-subtitle">Saved participation for the selected strategy and round.</div>',
        unsafe_allow_html=True,
    )

    strategy_column, round_column = st.columns(2)
    with strategy_column:
        network_strategy = st.selectbox(
            "Strategy",
            ["Standard FedAvg", "Energy-aware FedAvg"],
            key="fl_journey_strategy",
        )
    with round_column:
        network_round = st.selectbox(
            "Historical round",
            [1, 2, 3, 4, 5],
            format_func=lambda value: f"Round {value}",
            key="fl_journey_round",
        )
    render_iot_network(
        participation if participation_ready else None,
        round_metrics,
        network_strategy,
        network_round,
    )

    if not participation_ready:
        st.warning(participation_error)

elif section == "Threat Detection":
    st.markdown(
        '<div class="section-heading">Recorded MQTT security decisions</div>',
        unsafe_allow_html=True,
    )

    mqtt_event_history = load_mqtt_security_events()
    mqtt_events = mqtt_event_history[-50:]

    if mqtt_events:
        burst_counts = {}
        for event in mqtt_events:
            if event.get("demo_type") != "rate_limit_burst":
                continue
            device_id = event.get("device_id") or "unknown device"
            counts = burst_counts.setdefault(
                device_id,
                {"allowed": 0, "limited": 0, "other": 0},
            )
            status = event.get("status")
            counts[status if status in ("allowed", "limited") else "other"] += 1
        if burst_counts:
            burst_summary = " · ".join(
                f"{device_id}: {counts['allowed']} allowed / "
                f"{counts['limited']} limited / {counts['other']} other"
                for device_id, counts in burst_counts.items()
            )
            st.caption(f"Rate-limit burst outcomes by device · {burst_summary}")

        blocked_ddos_count = sum(
            event.get("status") == "blocked"
            and event.get("reason") == "Predicted DDoS traffic"
            for event in mqtt_events
        )
        allowed_normal_count = sum(
            event.get("status") == "allowed"
            for event in mqtt_events
        )
        rate_limited_count = sum(
            event.get("status") == "limited"
            and str(event.get("reason", "")).startswith("Rate limit exceeded")
            for event in mqtt_events
        )
        summary_cards = [
            ("MQTT Events", len(mqtt_events), "#45d9e8"),
            ("Blocked · predicted DDoS", blocked_ddos_count, "#ff7886"),
            ("Allowed · normal", allowed_normal_count, "#70e6d5"),
            ("Limited · rate limit", rate_limited_count, "#f2c56b"),
        ]
        summary_html = [
            '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:12px 0;">'
        ]
        for label, count, color in summary_cards:
            summary_html.append(
                '<div style="border:1px solid rgba(126,181,207,.2);'
                'border-radius:14px;padding:13px 15px;'
                'background:rgba(15,27,43,.72);">'
                f'<div style="color:{color};font-size:.82rem;font-weight:650;">'
                f'{escape(label)}</div>'
                f'<div style="color:{color};font-size:1.55rem;'
                f'font-weight:750;margin-top:4px;">{count}</div></div>'
            )
        summary_html.append("</div>")
        st.markdown("".join(summary_html), unsafe_allow_html=True)
        st.caption(
            "Counts cover the latest 50 MQTT events across demo types; replay "
            "evaluation uses independent_test_replay events only."
        )

                # Evaluate only MQTT events that contain a valid reference label.
        replay_events = [
            event for event in mqtt_event_history
            if event.get("demo_type") == "independent_test_replay"
        ]
        labelled_events = [
            event for event in replay_events[-50:]
            if event.get("actual_label") in (0, 1)
            and event.get("prediction") in (0, 1)
        ]

        if labelled_events:
            st.markdown("**Dataset Replay Evaluation**")
            actual_labels = [
                event["actual_label"] for event in labelled_events
            ]
            predictions = [
                event["prediction"] for event in labelled_events
            ]
            matrix = confusion_matrix(
                actual_labels,
                predictions,
                labels=[0, 1],
            )
            true_negative, false_positive, false_negative, true_positive = (
                matrix.ravel()
            )
            accuracy = accuracy_score(actual_labels, predictions)
            precision = precision_score(
                actual_labels,
                predictions,
                zero_division=0,
            )
            recall = recall_score(
                actual_labels,
                predictions,
                zero_division=0,
            )
            f1 = f1_score(actual_labels, predictions, zero_division=0)
            false_positive_rate = (
                false_positive / (false_positive + true_negative)
                if false_positive + true_negative
                else 0.0
            )

            replay_metric_columns = st.columns(5)
            replay_metric_columns[0].metric("Accuracy", f"{accuracy:.2%}")
            replay_metric_columns[1].metric(
                "Precision · DDoS",
                f"{precision:.2%}",
            )
            replay_metric_columns[2].metric(
                "Recall · DDoS",
                f"{recall:.2%}",
            )
            replay_metric_columns[3].metric("F1-score", f"{f1:.2%}")
            replay_metric_columns[4].metric(
                "False-positive rate",
                f"{false_positive_rate:.2%}",
            )

            st.markdown(
                "**Confusion matrix · rows actual, columns predicted**"
            )
            confusion_table = pd.DataFrame(
                matrix,
                index=["Normal", "DDoS"],
                columns=["Predicted normal", "Predicted DDoS"],
            ).rename_axis("Actual").reset_index()
            st.dataframe(
                confusion_table,
                hide_index=True,
                width="stretch",
                height=160,
            )

            evaluation_table = pd.DataFrame([
                {
                    "Device": event["device_id"],
                    "Actual": "DDoS" if event["actual_label"] == 1 else "Normal",
                    "Predicted": "DDoS" if event["prediction"] == 1 else "Normal",
                    "Result": (
                        "Correct"
                        if event["actual_label"] == event["prediction"]
                        else "Incorrect"
                    ),
                }
                for event in labelled_events
            ])

            st.dataframe(
                evaluation_table.head(10),
                width="stretch",
                height=400,
                hide_index=True,
            )
            st.caption(
                f"Showing up to 10 of {len(evaluation_table)} labelled replay "
                "details; the complete table is in Raw saved results."
            )
            with st.expander("Raw saved results", expanded=False):
                st.dataframe(
                    evaluation_table,
                    width="stretch",
                    height=400,
                    hide_index=True,
                )
        else:
            st.info(
                "No labelled independent_test_replay events are available. "
                "From the project root, run `python mqtt_traffic_publisher.py` "
                "to publish replay examples, then refresh this page."
            )

        recent_events = pd.DataFrame([
            {
                "device_id": event.get("device_id") or "—",
                "fl_client_id": event.get("fl_client_id") or "—",
                "demo_type": event.get("demo_type") or "legacy (unspecified)",
                "status": event.get("status") or "—",
                "prediction": (
                    event["prediction"]
                    if event.get("prediction") is not None else "—"
                ),
                "actual_label": (
                    event["actual_label"]
                    if event.get("actual_label") is not None else "—"
                ),
            }
            for event in reversed(mqtt_events[-10:])
        ])
        st.subheader("Recent logged decisions")
        st.dataframe(
            recent_events,
            hide_index=True,
            width="stretch",
            height=240,
        )
    else:
        st.info(
            "No MQTT security events recorded yet. "
            "Send traffic from a Node-RED virtual device."
        )

    st.divider()
    st.markdown(
        '<div class="section-heading">Request security demo on supplied records</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-subtitle">Four supplied-record scenarios, with outcomes returned by the existing request-security demo.</div>',
        unsafe_allow_html=True,
    )

    if not TEST_FILE.exists():
        st.warning(
            "Request demonstration unavailable: "
            "data/independent_test.csv was not found."
        )
    else:
        try:
            demo_output = run_request_security_demo(str(TEST_FILE))
            if not demo_output:
                raise ValueError(
                    "The request security demo returned no results."
                )
            (
                normal_result,
                ddos_result,
                repeated_results,
                invalid_result,
                request_counts,
            ) = demo_output
        except (OSError, ValueError, pd.errors.ParserError) as error:
            st.warning(f"Request demonstration unavailable: {error}")
        else:
            render_request_security_gateway(
                normal_result,
                ddos_result,
                repeated_results,
                invalid_result,
                request_counts,
            )
            st.caption(
                "Supplied-record gateway demo; not MQTT device traffic or live "
                "monitoring. Animation timing is illustrative."
            )

            with st.expander("Request reasons"):
                st.write(normal_result["reason"])
                st.write(ddos_result["reason"])
                st.write(repeated_results[-1]["reason"])
                st.write(invalid_result["reason"])
