"""Same-origin API bridge for the existing live-demo frontend.

The bridge serves the static page and delegates predictions, rate limiting,
and federated training to the project's existing Python modules.
"""

from datetime import datetime, timezone
import copy
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import math
from pathlib import Path
import json
import re
import subprocess
import sys
import threading
import traceback
import uuid

import numpy as np
import pandas as pd

from energy_config import (
    CLIENT_CONFIG,
    ENERGY_UNIT,
    MINIMUM_ENERGY_THRESHOLD,
)
from federated_learning import (
    load_dataset,
    prepare_data,
    run_federated_experiment,
)
from security.baseline import (
    TEST_FILE,
    TRAIN_FILE,
    load_data,
)
from security.rate_limiter import reset_rate_limiter
from security.request_filter import (
    get_request_model_info,
    load_request_model,
    publish_federated_request_model,
    reset_federated_request_model,
)
from security.request_handler import handle_request
from security.temporary_device_block import TemporaryDeviceBlocklist


PROJECT_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = PROJECT_DIR / "ddos_live_demo"
DEMO_RUNS_DIR = PROJECT_DIR / "demo_runs"
MQTT_EVENT_LOG = PROJECT_DIR / "mqtt_security_events.jsonl"
HOST = "127.0.0.1"
PORT = 5050
MAX_REQUEST_BYTES = 64 * 1024
MAX_EVENT_COUNT = 500
LIVE_SIMULATION_EVENT_DELAY_SECONDS = 0.2
LIVE_SIMULATION_VISIBLE_STAGES = {
    "round_started",
    "client_selection",
    "local_training_started",
    "local_epoch_completed",
    "aggregation_completed",
    "client_inference_completed",
    "detection_completed",
    "energy_updated",
    "round_completed",
}
DEVICE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

_event_lock = threading.Lock()
_security_lock = threading.Lock()
_runtime_events = []
_runtime_event_sequence = 0
_sample_cursors = {0: 0, 1: 0}
_blocklist = TemporaryDeviceBlocklist()
_experiment_lock = threading.Lock()
_simulation_condition = threading.Condition(_experiment_lock)
_active_experiment = None
_active_simulation = None
_simulation_worker_active = False
_simulation_control = {}
_model_data_signature = None


class ApiError(Exception):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


class SimulationCancelled(Exception):
    """Raised when a reset requests cancellation at a safe simulation point."""


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _initial_simulation_state(status="idle", message="Ready to start a simulation."):
    clients = []
    for client_id, config in CLIENT_CONFIG.items():
        initial_energy = float(config["initial_energy"])
        remaining_energy = float(
            config.get("initial_remaining_energy", initial_energy)
        )
        clients.append(
            {
                "client_id": client_id,
                "name": f"Client {int(client_id[6:])}",
                "initial_energy": initial_energy,
                "energy_remaining": remaining_energy,
                "energy_used": initial_energy - remaining_energy,
                "training_energy_used": 0.0,
                "communication_energy_used": 0.0,
                "inference_energy_used": 0.0,
                "training_records": 0,
                "status": (
                    "low_energy"
                    if remaining_energy < MINIMUM_ENERGY_THRESHOLD
                    else "eligible"
                ),
                "training_progress": 0,
                "inference_records": 0,
                "predicted_benign": 0,
                "predicted_ddos": 0,
            }
        )
    return {
        "id": None,
        "status": status,
        "phase": "idle",
        "message": message,
        "progress": 0,
        "current_round": 0,
        "rounds": 0,
        "clients": clients,
        "round_history": [],
        "events": [],
        "event_counter": 0,
        "selection_details": [],
        "selected_client_rounds": 0,
        "selected_clients_unique": [],
        "total_energy_used": 0.0,
        "total_correct_predictions": 0,
        "energy_efficiency": None,
        "test_records": 0,
        "predicted_benign": 0,
        "predicted_ddos": 0,
        "final_metrics": None,
        "started_at": None,
        "completed_at": None,
        "energy_unit": ENERGY_UNIT,
    }


def _simulation_status():
    with _simulation_condition:
        state = _active_simulation
        # Return a fresh initial state only when no simulation has ever been started.
        # Preserve completed simulation results on the dashboard so final energy
        # values, LOW ENERGY status, and round history remain visible.
        if state is None:
            state = _initial_simulation_state()
        return copy.deepcopy(state)


def _simulation_client(state, client_id):
    return next(
        (client for client in state["clients"] if client["client_id"] == client_id),
        None,
    )


def _append_simulation_event(state, event):
    state["event_counter"] += 1
    entry = {
        "event_id": state["event_counter"],
        "timestamp": _utc_now(),
        "stage": event["stage"],
        "round": event.get("round"),
        "client_id": event.get("client_id"),
        "message": event.get("message", ""),
    }
    if "sample_predictions" in event:
        entry["sample_predictions"] = event["sample_predictions"]
    state["events"].append(entry)
    if len(state["events"]) > 60:
        del state["events"][:-60]


def _simulation_event_message(event):
    stage = event["stage"]
    round_number = event.get("round", 0)
    if stage == "simulation_initialized":
        return (
            f"Loaded {event['test_records']:,} independent test records "
            f"and {len(event['clients'])} training clients."
        )
    if stage == "round_started":
        return f"Round {round_number}/{event['rounds']} started."
    if stage == "client_selection":
        selected = ", ".join(event["selected_clients"]) or "none"
        return f"Round {round_number}: selected {selected}."
    if stage == "local_training_started":
        return (
            f"Round {round_number}: {event['client_id']} started local training "
            f"on {event['records']:,} records."
        )
    if stage == "local_epoch_completed":
        return (
            f"Round {round_number}: {event['client_id']} completed epoch "
            f"{event['epoch']}/{event['epochs']}."
        )
    if stage == "local_training_completed":
        return (
            f"Round {round_number}: {event['client_id']} training and update "
            f"communication used "
            f"{event['training_energy_used'] + event['communication_energy_used']:.3f} "
            f"{ENERGY_UNIT}."
        )
    if stage == "aggregation_started":
        return (
            f"Round {round_number}: aggregating "
            f"{event['updates_received']} client updates with FedAvg."
        )
    if stage == "aggregation_completed":
        return (
            f"Round {round_number}: FedAvg aggregated "
            f"{event['updates_aggregated']} defended updates."
        )
    if stage == "detection_started":
        return (
            f"Round {round_number}: evaluating "
            f"{event['test_records']:,} independent test records."
        )
    if stage == "client_inference_completed":
        return (
            f"Round {round_number}: {event['client_id']} classified "
            f"{event['records']:,} records; predicted "
            f"{event['predicted_ddos']:,} DDoS."
        )
    if stage == "detection_completed":
        return (
            f"Round {round_number}: accuracy "
            f"{event['metrics']['Accuracy'] * 100:.2f}%; "
            f"predicted {event['predicted_benign']:,} BENIGN and "
            f"{event['predicted_ddos']:,} DDoS."
        )
    if stage == "energy_updated":
        return (
            f"Round {round_number}: used {event['energy_used']:.3f} "
            f"{ENERGY_UNIT}; client energy balances updated."
        )
    if stage == "round_completed":
        return f"Round {round_number} completed."
    if stage == "round_stopped":
        return event["message"]
    if stage == "simulation_completed":
        return (
            f"Simulation completed after {event['rounds_completed']} rounds."
        )
    return stage.replace("_", " ").capitalize()


def _apply_simulation_event(job_id, event):
    global _active_simulation
    with _simulation_condition:
        if (
            _active_simulation is None
            or _active_simulation.get("id") != job_id
            or _simulation_control.get("cancel")
        ):
            raise SimulationCancelled()

        state = _active_simulation
        stage = event["stage"]
        message = _simulation_event_message(event)
        state["phase"] = stage
        state["message"] = message
        state["current_round"] = event.get(
            "round",
            state["current_round"],
        )
        _append_simulation_event(state, {**event, "message": message})

        if stage == "simulation_initialized":
            state["test_records"] = event["test_records"]
            state["phase"] = "initialization"
            for item in event["clients"]:
                client = _simulation_client(state, item["client_id"])
                if client:
                    client["training_records"] = item["training_records"]
        elif stage == "round_started":
            for client in state["clients"]:
                client["status"] = "waiting"
                client["training_progress"] = 0
                client["inference_records"] = 0
                client["predicted_benign"] = 0
                client["predicted_ddos"] = 0
            state["round_history"].append(
                {
                    "round": event["round"],
                    "status": "running",
                    "selected_clients": [],
                    "selection_details": [],
                    "clients": {
                        client["client_id"]: {
                            "energy_before": event["energy_before"].get(
                                client["client_id"],
                                client["energy_remaining"],
                            ),
                            "training": 0.0,
                            "communication": 0.0,
                            "inference": 0.0,
                            "energy_used": 0.0,
                            "energy_remaining": client["energy_remaining"],
                            "training_progress": 0,
                            "predicted_benign": 0,
                            "predicted_ddos": 0,
                        }
                        for client in state["clients"]
                    },
                    "accuracy": None,
                    "predicted_benign": None,
                    "predicted_ddos": None,
                    "correct_predictions": 0,
                    "energy_used": 0.0,
                    "training_progress": 0,
                    "detection_samples": [],
                }
            )
        elif stage == "client_selection":
            state["selection_details"] = event["selection_details"]
            round_state = state["round_history"][-1]
            round_state["selected_clients"] = event["selected_clients"]
            round_state["selection_details"] = event["selection_details"]
            state["selected_client_rounds"] += len(event["selected_clients"])
            state["selected_clients_unique"] = sorted(
                set(state["selected_clients_unique"])
                | set(event["selected_clients"])
            )
            for detail in event["selection_details"]:
                client = _simulation_client(state, detail["client_id"])
                if client:
                    if detail["selected"]:
                        client["status"] = "selected"
                    elif (
                        detail["available_energy"]
                        < detail["minimum_energy_threshold"]
                    ):
                        client["status"] = "low_energy"
                    elif detail["available_energy"] < detail["required_energy"]:
                        client["status"] = "insufficient_training_energy"
                    else:
                        client["status"] = "skipped"
        elif stage == "local_training_started":
            client = _simulation_client(state, event["client_id"])
            round_client = state["round_history"][-1]["clients"][event["client_id"]]
            if client:
                client["status"] = "training"
                client["training_progress"] = 0
            round_client["training_progress"] = 0
        elif stage == "local_epoch_completed":
            progress = event["progress"]
            client = _simulation_client(state, event["client_id"])
            round_client = state["round_history"][-1]["clients"][event["client_id"]]
            if client:
                client["training_progress"] = progress
            round_client["training_progress"] = progress
            selected_clients = set(
                state["round_history"][-1]["selected_clients"]
            )
            state["round_history"][-1]["training_progress"] = int(
                sum(
                    round_client_state["training_progress"]
                    for client_id, round_client_state
                    in state["round_history"][-1]["clients"].items()
                    if client_id in selected_clients
                )
                / max(1, len(selected_clients))
            )
        elif stage == "local_training_completed":
            client = _simulation_client(state, event["client_id"])
            round_client = state["round_history"][-1]["clients"][event["client_id"]]
            round_client["training"] = event["training_energy_used"]
            round_client["communication"] = event["communication_energy_used"]
            round_client["energy_used"] = (
                event["training_energy_used"]
                + event["communication_energy_used"]
            )
            round_client["energy_remaining"] = event["energy_remaining"]
            if client:
                client["training_energy_used"] += event["training_energy_used"]
                client["communication_energy_used"] += (
                    event["communication_energy_used"]
                )
                client["energy_used"] += (
                    event["training_energy_used"]
                    + event["communication_energy_used"]
                )
                if event["energy_remaining"] is not None:
                    client["energy_remaining"] = event["energy_remaining"]
                client["status"] = "trained"
        elif stage == "aggregation_started":
            state["phase"] = "aggregation"
        elif stage == "aggregation_completed":
            state["round_history"][-1]["aggregation"] = {
                "updates_received": event["updates_received"],
                "updates_aggregated": event["updates_aggregated"],
                "global_model_updated": event["global_model_updated"],
                "defense_decisions": event["defense_decisions"],
            }
        elif stage == "detection_started":
            state["phase"] = "detection"
        elif stage == "client_inference_completed":
            client = _simulation_client(state, event["client_id"])
            round_client = state["round_history"][-1]["clients"][event["client_id"]]
            round_client["inference"] = event["inference_energy_used"]
            round_client["energy_used"] = (
                round_client["training"]
                + round_client["communication"]
                + round_client["inference"]
            )
            round_client["predicted_benign"] = event["predicted_benign"]
            round_client["predicted_ddos"] = event["predicted_ddos"]
            round_client["energy_remaining"] = event["energy_remaining"]
            if client:
                client["inference_energy_used"] += (
                    event["inference_energy_used"]
                )
                client["energy_used"] += event["inference_energy_used"]
                client["energy_remaining"] = event["energy_remaining"]
                client["inference_records"] = event["records"]
                client["predicted_benign"] = event["predicted_benign"]
                client["predicted_ddos"] = event["predicted_ddos"]
                client["status"] = "inference complete"
            state["round_history"][-1]["detection_samples"].extend(
                {
                    **sample,
                    "client_id": event["client_id"],
                }
                for sample in event["sample_predictions"]
            )
        elif stage == "detection_completed":
            round_state = state["round_history"][-1]
            round_state["accuracy"] = event["metrics"]["Accuracy"]
            round_state["predicted_benign"] = event["predicted_benign"]
            round_state["predicted_ddos"] = event["predicted_ddos"]
            round_state["correct_predictions"] = event["correct_predictions"]
            state["predicted_benign"] = event["predicted_benign"]
            state["predicted_ddos"] = event["predicted_ddos"]
            state["total_correct_predictions"] += event["correct_predictions"]
        elif stage == "energy_updated":
            state["phase"] = "energy_update"
            round_state = state["round_history"][-1]
            round_state["energy_used"] = event["energy_used"]
            for client_id, energy in event["energy_remaining"].items():
                client = _simulation_client(state, client_id)
                round_client = round_state["clients"][client_id]
                round_client["energy_remaining"] = energy
                round_client["energy_used"] = (
                    round_client["training"]
                    + round_client["communication"]
                    + round_client["inference"]
                )
                if client:
                    client["energy_remaining"] = energy
                    if energy < MINIMUM_ENERGY_THRESHOLD:
                        client["status"] = "low_energy"
                    elif client["status"] == "low_energy":
                        client["status"] = "eligible"
            state["total_energy_used"] = sum(
                client["training_energy_used"]
                + client["communication_energy_used"]
                + client["inference_energy_used"]
                for client in state["clients"]
            )
            if state["total_energy_used"]:
                state["energy_efficiency"] = (
                    state["total_correct_predictions"]
                    / state["total_energy_used"]
                )
        elif stage == "round_completed":
            state["round_history"][-1]["status"] = "completed"
            state["progress"] = int(event["round"] * 100 / state["rounds"])
        elif stage == "round_stopped":
            state["round_history"][-1]["status"] = "stopped"
        elif stage == "simulation_completed":
            state["status"] = "completed"
            state["phase"] = "completed"
            state["progress"] = 100
            state["final_metrics"] = event["final_metrics"]
            state["predicted_benign"] = event["predicted_benign"]
            state["predicted_ddos"] = event["predicted_ddos"]
            state["completed_at"] = _utc_now()

        if (
            stage in LIVE_SIMULATION_VISIBLE_STAGES
            and not _simulation_control.get("pause_requested")
        ):
            _simulation_condition.wait(
                timeout=LIVE_SIMULATION_EVENT_DELAY_SECONDS
            )

        if stage == "round_completed" and _simulation_control.get(
            "pause_after_round"
        ):
            _simulation_control["pause_after_round"] = False
            _simulation_control["pause_requested"] = True

        while (
            _simulation_control.get("pause_requested")
            and stage != "simulation_completed"
        ):
            state["status"] = "paused"
            state["message"] = (
                f"Paused at {stage.replace('_', ' ')}. "
                "Resume or advance one round."
            )
            _simulation_condition.wait()
            if _simulation_control.get("cancel"):
                raise SimulationCancelled()
            if state["status"] not in ("resetting", "completed"):
                state["status"] = "running"


def _json_value(value):
    if value is None:
        return None
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


@lru_cache(maxsize=20)
def _load_client_data(path, modified_ns, file_size):
    return load_dataset(Path(path))


@lru_cache(maxsize=8)
def _load_labeled_data(path, modified_ns, file_size):
    return load_data(Path(path))


def _file_signature(path):
    stat = path.stat()
    return str(path), stat.st_mtime_ns, stat.st_size


def _load_client(client_number):
    path = PROJECT_DIR / "CLIENT_DATA" / f"iot_client_{client_number}.csv"
    return _load_client_data(*_file_signature(path))


def _load_training_data(path):
    return _load_labeled_data(*_file_signature(path))


def _get_test_data():
    return _load_training_data(TEST_FILE)


def _ensure_model_uses_current_training_data():
    global _model_data_signature
    signature = _file_signature(TRAIN_FILE)
    if _model_data_signature is None:
        _model_data_signature = signature
        return
    if signature != _model_data_signature:
        load_request_model.cache_clear()
        reset_federated_request_model()
        _model_data_signature = signature


def _class_counts(labels):
    values = np.asarray(labels, dtype=int)
    return {
        "benign": int(np.count_nonzero(values == 0)),
        "ddos": int(np.count_nonzero(values == 1)),
        "other": int(np.count_nonzero((values != 0) & (values != 1))),
    }


def _dataset_summary(path):
    features, labels = _load_training_data(path)
    return {
        "records": int(len(labels)),
        "classes": _class_counts(labels),
        "features": int(features.shape[1]),
    }


def _experiment_directories():
    candidates = []
    for path in PROJECT_DIR.glob("week3_*"):
        if path.is_dir():
            candidates.append(path)
    if DEMO_RUNS_DIR.is_dir():
        candidates.extend(path for path in DEMO_RUNS_DIR.iterdir() if path.is_dir())
    return [
        path for path in candidates
        if (path / "comparison_summary.csv").is_file()
    ]


def _read_summary(path):
    frame = pd.read_csv(path / "comparison_summary.csv")
    return [
        {str(key): _json_value(value) for key, value in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def _latest_experiment():
    candidates = _experiment_directories()
    if not candidates:
        return None
    latest = max(
        candidates,
        key=lambda path: (path / "comparison_summary.csv").stat().st_mtime_ns,
    )
    summary_path = latest / "comparison_summary.csv"
    return {
        "run": str(latest.relative_to(PROJECT_DIR)),
        "updated_at": datetime.fromtimestamp(
            summary_path.stat().st_mtime,
            timezone.utc,
        ).isoformat(timespec="seconds"),
        "directory": latest,
        "rows": _read_summary(latest),
    }


def _recent_runtime_events():
    with _event_lock:
        return [dict(event) for event in _runtime_events]


def _record_event(event):
    global _runtime_event_sequence
    with _event_lock:
        _runtime_event_sequence += 1
        recorded = {
            **event,
            "event_id": _runtime_event_sequence,
        }
        _runtime_events.append(recorded)
        if len(_runtime_events) > MAX_EVENT_COUNT:
            del _runtime_events[:-MAX_EVENT_COUNT]
        return dict(recorded)


def _expire_security_blocks_locked():
    active, expired = _blocklist.snapshot()
    for device_id, block in expired.items():
        _record_event(
            {
                "source": "Automatic block monitor",
                "event_type": "device_unblocked",
                "timestamp": block["unblock_at"],
                "device_id": device_id,
                "prediction": None,
                "status": "allowed",
                "reason": "Automatically unblocked after 60 seconds.",
                "block_started_at": block["blocked_at"],
                "unblock_at": block["unblock_at"],
                "remaining_seconds": 0,
            }
        )
    return active


def _security_block_snapshot():
    with _security_lock:
        return copy.deepcopy(_expire_security_blocks_locked())


def _event_type(event):
    event_type = event.get("event_type")
    if event_type:
        return event_type
    if event.get("prediction") == 1 and event.get("status") == "blocked":
        return "ddos_detected"
    if event.get("prediction") == 0 and event.get("status") == "allowed":
        return "benign_allowed"
    if event.get("status") == "blocked":
        return "blocked_traffic"
    if event.get("status") == "limited":
        return "rate_limited"
    return "invalid_traffic"


def _network_packet_totals(packet_events):
    def packet_count(event):
        return int(event.get("packet_count", 1))

    return {
        "packets_processed": sum(packet_count(event) for event in packet_events),
        "benign_packets": sum(
            packet_count(event)
            for event in packet_events
            if _event_type(event) == "benign_allowed"
        ),
        "ddos_packets": sum(
            packet_count(event)
            for event in packet_events
            if _event_type(event) == "ddos_detected"
        ),
        "blocked_packets": sum(
            packet_count(event)
            for event in packet_events
            if _event_type(event) in (
                "ddos_detected",
                "blocked_traffic",
                "low_energy",
            )
        ),
    }


def _all_events():
    events = _recent_runtime_events()
    if MQTT_EVENT_LOG.is_file():
        modified = datetime.fromtimestamp(
            MQTT_EVENT_LOG.stat().st_mtime,
            timezone.utc,
        ).isoformat(timespec="seconds")
        with MQTT_EVENT_LOG.open("r", encoding="utf-8") as event_file:
            for line_number, line in enumerate(event_file, start=1):
                if not line.strip():
                    continue
                try:
                    saved_event = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid MQTT event JSON on line {line_number}."
                    ) from error
                if not isinstance(saved_event, dict):
                    raise ValueError(
                        f"MQTT event on line {line_number} must be an object."
                    )
                events.append(
                    {
                        "event_id": saved_event.get(
                            "event_id",
                            f"mqtt-{line_number}",
                        ),
                        "event_type": _event_type(saved_event),
                        "source": "MQTT",
                        "timestamp": saved_event.get("timestamp", modified),
                        "device_id": saved_event.get("device_id", "unknown"),
                        "actual_label": saved_event.get("actual_label"),
                        "prediction": saved_event.get("prediction"),
                        "status": saved_event.get("status", "unknown"),
                        "reason": saved_event.get("reason", ""),
                        "sample_index": saved_event.get("sample_index"),
                        "block_started_at": saved_event.get(
                            "block_started_at"
                        ),
                        "unblock_at": saved_event.get("unblock_at"),
                        "remaining_seconds": saved_event.get(
                            "remaining_seconds"
                        ),
                    }
                )
    events.sort(key=lambda event: event.get("timestamp", ""), reverse=True)
    return events[:MAX_EVENT_COUNT]


def _active_mqtt_blocks(events):
    now = datetime.now(timezone.utc).timestamp()
    latest_by_device = {}
    for event in events:
        device_id = event.get("device_id")
        if (
            event.get("source") == "MQTT"
            and isinstance(device_id, str)
            and device_id not in latest_by_device
        ):
            latest_by_device[device_id] = event

    active = {}
    for device_id, event in latest_by_device.items():
        if event.get("event_type") not in ("device_blocked", "blocked_traffic"):
            continue
        unblock_at = event.get("unblock_at")
        if not isinstance(unblock_at, str):
            continue
        deadline = datetime.fromisoformat(unblock_at)
        if deadline.tzinfo is None:
            raise ValueError(
                f"MQTT block deadline for {device_id} has no timezone."
            )
        remaining = deadline.timestamp() - now
        if remaining <= 0:
            continue
        active[device_id] = {
            "device_id": device_id,
            "blocked_at": event.get("block_started_at"),
            "unblock_at": unblock_at,
            "remaining_seconds": math.ceil(remaining),
        }
    return active


def _health_data():
    required_files = [
        TRAIN_FILE,
        TEST_FILE,
        *(PROJECT_DIR / "CLIENT_DATA" / f"iot_client_{number}.csv"
          for number in range(1, 6)),
    ]
    missing = [
        str(path.relative_to(PROJECT_DIR))
        for path in required_files
        if not path.is_file()
    ]
    return {
        "status": "ok" if not missing else "error",
        "backend": "Python project modules",
        "streamlit_dashboard": "dashboard.py",
        "data_ready": not missing,
        "missing_files": missing,
        "timestamp": _utc_now(),
    }


def _experiment_status():
    with _experiment_lock:
        if _active_experiment is None:
            return {"status": "idle", "progress": 0}
        return dict(_active_experiment)


def _dashboard_data():
    health = _health_data()
    if not health["data_ready"]:
        raise ApiError(
            503,
            "Required project data is missing: "
            + ", ".join(health["missing_files"]),
        )

    training = _dataset_summary(TRAIN_FILE)
    test = _dataset_summary(TEST_FILE)
    experiment = _latest_experiment()
    simulation = _simulation_status()
    simulation_clients = {
        client["client_id"]: client
        for client in simulation["clients"]
    }
    events = _all_events()
    block_statuses = _security_block_snapshot()
    for device_id, block_status in _active_mqtt_blocks(events).items():
        block_statuses.setdefault(device_id, block_status)
    latest_by_client = {}
    for event in events:
        client_id = event.get("device_id")
        if client_id in CLIENT_CONFIG and client_id not in latest_by_client:
            latest_by_client[client_id] = event

    client_security_statuses = {}
    clients = []
    for number in range(1, 6):
        client_id = f"client{number}"
        _, labels = _load_client(number)
        counts = _class_counts(labels)
        records = int(len(labels))
        latest_event = latest_by_client.get(client_id)
        block_status = block_statuses.get(client_id)
        latest_event_type = (
            _event_type(latest_event) if latest_event is not None else None
        )
        if block_status is not None:
            security_status = "BLOCKED"
        elif simulation_clients[client_id]["energy_remaining"] < MINIMUM_ENERGY_THRESHOLD:
            security_status = "LOW ENERGY / INELIGIBLE"
        elif latest_event_type in ("ddos_detected", "device_blocked"):
            security_status = "DDoS DETECTED"
        elif latest_event_type in ("benign_allowed", "device_unblocked"):
            security_status = "ACTIVE / ALLOWED"
        else:
            security_status = "ACTIVE"
        client_security_statuses[client_id] = security_status
        clients.append(
            {
                "id": client_id,
                "name": f"Client {number}",
                "records": records,
                **counts,
                "benign_percent": (
                    round(counts["benign"] * 100 / records, 2)
                    if records else 0.0
                ),
                "ddos_percent": (
                    round(counts["ddos"] * 100 / records, 2)
                    if records else 0.0
                ),
                "energy_remaining": round(
                    simulation_clients[client_id]["energy_remaining"],
                    2,
                ),
                "initial_energy": float(
                    simulation_clients[client_id].get(
                        "initial_energy",
                        CLIENT_CONFIG[client_id]["initial_energy"],
                    )
                ),
                "energy_used": round(
                    simulation_clients[client_id]["energy_used"],
                    3,
                ),
                "energy_budget": float(
                    CLIENT_CONFIG[client_id]["initial_energy"]
                ),
                "energy_unit": ENERGY_UNIT,
                "minimum_energy_threshold": MINIMUM_ENERGY_THRESHOLD,
                "simulation_status": simulation_clients[client_id]["status"],
                "training_progress": simulation_clients[client_id][
                    "training_progress"
                ],
                "security_status": security_status,
                "block_status": block_status,
                "last_event": latest_event,
            }
        )

    packet_event_types = {
        "benign_allowed",
        "ddos_detected",
        "blocked_traffic",
        "low_energy",
        "rate_limited",
        "invalid_traffic",
    }
    packet_events = [
        event for event in events
        if _event_type(event) in packet_event_types
    ]
    benign_packets = sum(
        _event_type(event) == "benign_allowed"
        for event in packet_events
    )
    ddos_packets = sum(
        _event_type(event) == "ddos_detected"
        for event in packet_events
    )
    packet_totals = _network_packet_totals(packet_events)
    blocked = sorted(block_statuses)
    network_status = "MONITORING"
    return {
        "generated_at": _utc_now(),
        "health": health,
        "datasets": {
            "training_records": training["records"],
            "training_classes": training["classes"],
            "test_records": test["records"],
            "test_classes": test["classes"],
            "features": test["features"],
        },
        "clients": clients,
        "ids_model": get_request_model_info(),
        "comparison": (
            {
                "available": True,
                "run": experiment["run"],
                "updated_at": experiment["updated_at"],
                "rows": experiment["rows"],
            }
            if experiment is not None
            else {"available": False, "run": None, "rows": []}
        ),
        "runtime": {
            "checks": len(packet_events),
            "ddos_predictions": ddos_packets,
            "benign_packets": benign_packets,
            "rate_limited": sum(
                _event_type(event) == "rate_limited"
                for event in packet_events
            ),
            "blocked_packets": packet_totals["blocked_packets"],
            "blocked_devices": blocked,
        },
        "network": {
            "status": network_status,
            **packet_totals,
            "blocked_client_count": len(blocked),
            "blocked_devices": list(block_statuses.values()),
            "client_statuses": client_security_statuses,
        },
        "simulation": simulation,
        "active_experiment": _experiment_status(),
    }


def _network_energy_decision(device_id):
    """Check whether a configured IoT client may send network traffic."""
    if device_id not in CLIENT_CONFIG:
        return None

    simulation = _simulation_status()
    simulation_client = next(
        (
            client
            for client in simulation["clients"]
            if client["client_id"] == device_id
        ),
        None,
    )
    if simulation_client is None:
        return None

    available = float(simulation_client["energy_remaining"])
    if available < MINIMUM_ENERGY_THRESHOLD:
        return {
            "status": "low_energy",
            "reason": (
                f"LOW ENERGY / INELIGIBLE: {available:.2f} {ENERGY_UNIT} "
                f"available; minimum required is "
                f"{MINIMUM_ENERGY_THRESHOLD:.2f} {ENERGY_UNIT}."
            ),
            "available_energy": available,
            "minimum_energy": MINIMUM_ENERGY_THRESHOLD,
        }
    return {
        "status": "eligible",
        "reason": "Sufficient energy is available for network traffic.",
        "available_energy": available,
        "minimum_energy": MINIMUM_ENERGY_THRESHOLD,
    }


def _consume_network_energy(device_id):
    """Deduct one communication-cost charge for an eligible network request."""
    if device_id not in CLIENT_CONFIG:
        return None

    cost = float(CLIENT_CONFIG[device_id]["communication_cost"])
    with _simulation_condition:
        state = _active_simulation
        if state is None:
            state = _initial_simulation_state()
            globals()["_active_simulation"] = state
        client = next(
            (
                item
                for item in state["clients"]
                if item["client_id"] == device_id
            ),
            None,
        )
        if client is None:
            return None
        available = float(client["energy_remaining"])
        consumed = min(cost, available)
        remaining = max(0.0, available - consumed)
        client["energy_remaining"] = remaining
        client["communication_energy_used"] += consumed
        client["energy_used"] = max(
            0.0,
            float(client["initial_energy"]) - remaining,
        )
        if remaining < MINIMUM_ENERGY_THRESHOLD:
            client["status"] = "low_energy"
        return remaining


def _set_demo_client_energy(device_id, remaining_energy):
    if device_id not in CLIENT_CONFIG:
        raise ApiError(400, "Unknown IoT client.")
    if (
        isinstance(remaining_energy, bool)
        or not isinstance(remaining_energy, (int, float))
        or not math.isfinite(float(remaining_energy))
        or float(remaining_energy) < 0
    ):
        raise ApiError(400, "remaining_energy must be a non-negative number.")

    with _simulation_condition:
        state = _active_simulation or _initial_simulation_state()
        globals()["_active_simulation"] = state
        client = next(
            item for item in state["clients"]
            if item["client_id"] == device_id
        )
        remaining = min(
            float(remaining_energy),
            float(client["initial_energy"]),
        )
        client["energy_remaining"] = remaining
        client["energy_used"] = max(
            0.0,
            float(client["initial_energy"]) - remaining,
        )
        client["status"] = (
            "low_energy"
            if remaining < MINIMUM_ENERGY_THRESHOLD
            else "eligible"
        )
    return _simulation_status()


def _validate_device_id(value):
    if not isinstance(value, str) or not DEVICE_ID_PATTERN.fullmatch(value):
        raise ApiError(
            400,
            "device_id must be 1-64 letters, numbers, dots, underscores, or hyphens.",
        )
    return value


def _run_security_check(device_id, sample_index, source="Frontend security check"):
    with _security_lock:
        features, labels = _get_test_data()
        if not 0 <= sample_index < len(labels):
            raise ApiError(400, "sample_index is outside the independent test set.")

        _ensure_model_uses_current_training_data()
        actual_label = int(labels.iloc[sample_index])
        record = {
            str(name): float(value)
            for name, value in features.iloc[sample_index].items()
        }
        energy_decision = _network_energy_decision(device_id)
        active_blocks = _expire_security_blocks_locked()
        block_status = active_blocks.get(device_id)
        if energy_decision is not None and energy_decision["status"] == "low_energy":
            result = {
                "status": "low_energy",
                "prediction": None,
                "reason": energy_decision["reason"],
            }
        elif block_status is not None:
            result = {
                "status": "blocked",
                "prediction": None,
                "reason": "Device temporarily blocked after a DDoS prediction.",
            }
        else:
            _consume_network_energy(device_id)
            result = handle_request(record, source_id=device_id)
            if result["status"] == "blocked" and result["prediction"] == 1:
                block_status = _blocklist.block(device_id)

    if result["status"] == "low_energy":
        event_type = "low_energy"
    elif block_status is not None and result.get("prediction") == 1:
        event_type = "ddos_detected"
    elif block_status is not None:
        event_type = "blocked_traffic"
    elif result["status"] == "allowed" and result.get("prediction") == 0:
        event_type = "benign_allowed"
    elif result["status"] == "limited":
        event_type = "rate_limited"
    else:
        event_type = "invalid_traffic"
    event = {
        "source": source,
        "timestamp": _utc_now(),
        "event_type": event_type,
        "device_id": device_id,
        "sample_index": int(sample_index),
        "actual_label": actual_label,
        "prediction": result.get("prediction"),
        "status": result["status"],
        "reason": result["reason"],
        "message": (
            f"{device_id}: {result['reason']}."
            if event_type != "ddos_detected"
            else f"{device_id}: DDoS DETECTED by the request model."
        ),
    }
    if block_status is not None:
        event.update(
            block_started_at=block_status["blocked_at"],
            unblock_at=block_status["unblock_at"],
            remaining_seconds=block_status["remaining_seconds"],
        )
    recorded_event = _record_event(event)
    if event_type == "ddos_detected":
        _record_event(
            {
                "source": "Gateway security layer",
                "event_type": "device_blocked",
                "timestamp": _utc_now(),
                "device_id": device_id,
                "actual_label": actual_label,
                "prediction": 1,
                "status": "blocked",
                "reason": "Client blocked for 60 seconds.",
                "message": f"{device_id}: BLOCKED for 60 seconds.",
                "block_started_at": block_status["blocked_at"],
                "unblock_at": block_status["unblock_at"],
                "remaining_seconds": block_status["remaining_seconds"],
            }
        )
    return {
        **recorded_event,
        "features": record,
        "block_status": block_status,
    }


def _next_sample_index(label):
    _, labels = _get_test_data()
    available = np.flatnonzero(labels.to_numpy(dtype=int) == label)
    if available.size == 0:
        raise ApiError(
            503,
            f"The independent test set has no records with label {label}.",
        )
    with _event_lock:
        cursor = _sample_cursors[label]
        _sample_cursors[label] = cursor + 1
    return int(available[cursor % available.size])


def _experiment_history():
    history = []
    for path in _experiment_directories():
        summary_path = path / "comparison_summary.csv"
        history.append(
            {
                "run": str(path.relative_to(PROJECT_DIR)),
                "updated_at": datetime.fromtimestamp(
                    summary_path.stat().st_mtime,
                    timezone.utc,
                ).isoformat(timespec="seconds"),
                "rows": _read_summary(path),
            }
        )
    history.sort(key=lambda item: item["updated_at"], reverse=True)
    return {"runs": history[:20]}


def _update_experiment(job_id, **changes):
    global _active_experiment
    with _experiment_lock:
        if _active_experiment and _active_experiment["id"] == job_id:
            _active_experiment.update(changes)


def _run_experiment_worker(job_id, rounds, output_dir):
    command = [
        sys.executable,
        "-u",
        str(PROJECT_DIR / "federated_learning.py"),
        "--compare-energy",
        "--results-dir",
        str(output_dir),
        "--rounds",
        str(rounds),
    ]
    log_lines = []
    try:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        current_policy = 0
        round_pattern = re.compile(r"Round\s+(\d+)/(\d+)")
        for line in process.stdout:
            message = line.strip()
            if not message:
                continue
            log_lines.append(message)
            if len(log_lines) > 40:
                del log_lines[:-40]
            if "Starting Energy-aware FedAvg" in message:
                current_policy = 1
            round_match = round_pattern.search(message)
            if round_match:
                current_round = int(round_match.group(1))
                total_rounds = int(round_match.group(2))
                progress = int(
                    ((current_policy * total_rounds + current_round)
                     * 100) / (2 * total_rounds)
                )
                _update_experiment(
                    job_id,
                    progress=progress,
                    current_round=current_round,
                    rounds=total_rounds,
                    message=message,
                    log=list(log_lines),
                )
            elif "Starting " in message:
                _update_experiment(
                    job_id,
                    message=message,
                    log=list(log_lines),
                )
        return_code = process.wait()
        if return_code != 0:
            raise RuntimeError(
                "Federated experiment failed. "
                + "\n".join(log_lines[-10:])
            )
        _update_experiment(
            job_id,
            status="completed",
            progress=100,
            message="Comparison completed successfully.",
            completed_at=_utc_now(),
            result_dir=str(output_dir.relative_to(PROJECT_DIR)),
            log=list(log_lines),
        )
    except Exception as error:
        traceback.print_exc()
        _update_experiment(
            job_id,
            status="failed",
            message=str(error),
            completed_at=_utc_now(),
            log=list(log_lines),
        )


def _update_simulation(job_id, **changes):
    with _simulation_condition:
        if (
            _active_simulation
            and _active_simulation["id"] == job_id
            and not _simulation_control.get("cancel")
        ):
            _active_simulation.update(changes)


def _run_simulation_worker(job_id, rounds):
    global _active_simulation
    global _simulation_worker_active
    try:
        _update_simulation(
            job_id,
            phase="initialization",
            message="Loading the five client datasets and independent test set.",
        )
        client_data, X_test, y_test, scaler, feature_names = prepare_data(
            include_preprocessor=True
        )
        with _simulation_condition:
            if _simulation_control.get("cancel"):
                raise SimulationCancelled()
        _update_simulation(
            job_id,
            phase="initialization",
            test_records=int(len(y_test)),
            message=(
                f"Loaded {sum(len(labels) for _, labels in client_data):,} "
                f"training records and {len(y_test):,} independent test records."
            ),
        )
        result = run_federated_experiment(
            client_data,
            X_test,
            y_test,
            energy_aware=True,
            track_energy=True,
            rounds=rounds,
            event_callback=lambda event: _apply_simulation_event(job_id, event),
            model_callback=lambda model, round_number: (
                publish_federated_request_model(
                    model,
                    scaler,
                    feature_names,
                    round_number,
                )
            ),
        )
        _update_simulation(
            job_id,
            final_metrics=result["final_metrics"],
            round_metrics=result["round_metrics"],
            status="completed",
            phase="completed",
            message="Energy-aware FedAvg simulation completed.",
            completed_at=_utc_now(),
        )
    except SimulationCancelled:
        pass
    except Exception as error:
        traceback.print_exc()
        with _simulation_condition:
            if (
                _active_simulation
                and _active_simulation.get("id") == job_id
                and _active_simulation.get("status") != "resetting"
            ):
                _active_simulation.update(
                    status="failed",
                    phase="failed",
                    message=str(error),
                    error=str(error),
                    completed_at=_utc_now(),
                )
    finally:
        with _simulation_condition:
            _simulation_worker_active = False
            if (
                _active_simulation
                and _active_simulation.get("id") == job_id
                and _active_simulation.get("status") == "resetting"
            ):
                _active_simulation = _initial_simulation_state()
            _simulation_control.clear()
            _simulation_condition.notify_all()


def _start_simulation(payload):
    global _active_simulation
    global _simulation_worker_active
    rounds = payload.get("rounds", 5)
    if isinstance(rounds, bool) or not isinstance(rounds, int):
        raise ApiError(400, "rounds must be an integer.")
    if not 1 <= rounds <= 50:
        raise ApiError(400, "rounds must be between 1 and 50.")

    health = _health_data()
    if not health["data_ready"]:
        raise ApiError(
            503,
            "Required project data is missing: "
            + ", ".join(health["missing_files"]),
        )

    with _simulation_condition:
        if _simulation_worker_active:
            raise ApiError(409, "A live simulation is already active.")
        if _active_experiment and _active_experiment.get("status") == "running":
            raise ApiError(
                409,
                "The comparison experiment is running; wait for it to finish.",
            )
        job_id = uuid.uuid4().hex[:12]
        _active_simulation = _initial_simulation_state(
            status="running",
            message="Initializing an energy-aware FedAvg simulation.",
        )
        _active_simulation.update(
            id=job_id,
            rounds=rounds,
            started_at=_utc_now(),
        )
        _simulation_control.clear()
        _simulation_control.update(
            pause_requested=False,
            pause_after_round=False,
            cancel=False,
        )
        _simulation_worker_active = True

    worker = threading.Thread(
        target=_run_simulation_worker,
        args=(job_id, rounds),
        name=f"live-federated-simulation-{job_id}",
        daemon=True,
    )
    try:
        worker.start()
    except Exception:
        with _simulation_condition:
            _simulation_worker_active = False
            _simulation_control.clear()
            if _active_simulation and _active_simulation.get("id") == job_id:
                _active_simulation.update(
                    status="failed",
                    message="Could not start the simulation worker.",
                    error="Could not start the simulation worker.",
                )
        raise
    return _simulation_status()


def _control_simulation(action):
    with _simulation_condition:
        state = _active_simulation
        if not _simulation_worker_active or state is None:
            raise ApiError(409, "There is no active simulation.")

        if action == "pause":
            if state["status"] in ("paused", "pausing"):
                return copy.deepcopy(state)
            if state["status"] != "running":
                raise ApiError(409, "The simulation is not running.")
            _simulation_control["pause_requested"] = True
            state["status"] = "pausing"
            state["message"] = "Pausing at the next completed simulation step."
            _simulation_condition.notify_all()
        elif action == "resume":
            if state["status"] not in ("paused", "pausing"):
                raise ApiError(409, "Pause the simulation before resuming it.")
            _simulation_control["pause_requested"] = False
            _simulation_control["pause_after_round"] = False
            state["status"] = "running"
            state["message"] = "Simulation resumed."
            _simulation_condition.notify_all()
        elif action == "next-round":
            if state["status"] != "paused":
                raise ApiError(409, "Pause the simulation before advancing a round.")
            _simulation_control["pause_requested"] = False
            _simulation_control["pause_after_round"] = True
            state["status"] = "running"
            state["message"] = "Advancing one round."
            _simulation_condition.notify_all()
        else:
            raise ValueError(f"Unknown simulation action: {action}")
        return copy.deepcopy(state)


def _reset_simulation():
    global _active_simulation
    with _simulation_condition:
        if _simulation_worker_active:
            job_id = _active_simulation.get("id") if _active_simulation else None
            _simulation_control["cancel"] = True
            _simulation_control["pause_requested"] = False
            _simulation_control["pause_after_round"] = False
            _active_simulation = _initial_simulation_state(
                status="resetting",
                message="Stopping the active simulation and restoring initial energy.",
            )
            _active_simulation["id"] = job_id
            _simulation_condition.notify_all()
        else:
            _active_simulation = _initial_simulation_state(
                message="Simulation reset; initial client energy restored."
            )
            _simulation_control.clear()
        return copy.deepcopy(_active_simulation)


def _start_experiment(payload):
    global _active_experiment
    rounds = payload.get("rounds", 5)
    if isinstance(rounds, bool) or not isinstance(rounds, int):
        raise ApiError(400, "rounds must be an integer.")
    if not 1 <= rounds <= 50:
        raise ApiError(400, "rounds must be between 1 and 50.")

    health = _health_data()
    if not health["data_ready"]:
        raise ApiError(
            503,
            "Required project data is missing: "
            + ", ".join(health["missing_files"]),
        )

    with _experiment_lock:
        if _simulation_worker_active:
            raise ApiError(
                409,
                "A live simulation is running; wait for it to finish.",
            )
        if _active_experiment and _active_experiment["status"] == "running":
            raise ApiError(409, "A federated experiment is already running.")
        job_id = uuid.uuid4().hex[:12]
        run_name = (
            "week3_"
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            + "_"
            + job_id
        )
        output_dir = DEMO_RUNS_DIR / run_name
        DEMO_RUNS_DIR.mkdir(parents=True, exist_ok=True)
        _active_experiment = {
            "id": job_id,
            "status": "running",
            "progress": 0,
            "rounds": rounds,
            "current_round": 0,
            "message": "Starting standard FedAvg.",
            "started_at": _utc_now(),
            "result_dir": str(output_dir.relative_to(PROJECT_DIR)),
            "log": [],
        }

    worker = threading.Thread(
        target=_run_experiment_worker,
        args=(job_id, rounds, output_dir),
        name=f"federated-experiment-{job_id}",
        daemon=True,
    )
    worker.start()
    return _experiment_status()


class DemoRequestHandler(BaseHTTPRequestHandler):
    server_version = "SentinelFLDemo/1.0"

    def _send(self, status_code, body, content_type="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise ApiError(400, "Invalid Content-Length header.") from error
        if length <= 0 or length > MAX_REQUEST_BYTES:
            raise ApiError(400, "Request body is empty or too large.")
        try:
            payload = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ApiError(400, "Request body must be valid JSON.") from error
        if not isinstance(payload, dict):
            raise ApiError(400, "Request body must be a JSON object.")
        return payload

    def _handle_error(self, error):
        if isinstance(error, ApiError):
            self._send(error.status_code, {"error": str(error)})
            return
        traceback.print_exc()
        self._send(500, {"error": str(error)})

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        try:
            if path == "/":
                self._send(
                    200,
                    (FRONTEND_DIR / "index.html").read_bytes(),
                    "text/html; charset=utf-8",
                )
            elif path in ("/style.css", "/script.js"):
                asset = FRONTEND_DIR / path.lstrip("/")
                if not asset.is_file():
                    raise ApiError(404, "Frontend asset not found.")
                content_type = (
                    "text/css; charset=utf-8"
                    if path.endswith(".css")
                    else "application/javascript; charset=utf-8"
                )
                self._send(200, asset.read_bytes(), content_type)
            elif path == "/api/health":
                self._send(200, _health_data())
            elif path == "/api/dashboard":
                self._send(200, _dashboard_data())
            elif path == "/api/events":
                _security_block_snapshot()
                self._send(200, {"events": _all_events()})
            elif path == "/api/experiments/history":
                self._send(200, _experiment_history())
            elif path == "/api/experiments/status":
                self._send(200, _experiment_status())
            elif path == "/api/simulation/status":
                self._send(200, _simulation_status())
            elif path == "/api/results.csv":
                experiment = _latest_experiment()
                if experiment is None:
                    raise ApiError(404, "No saved federated comparison exists.")
                results = experiment["directory"] / "comparison_summary.csv"
                self._send(
                    200,
                    results.read_bytes(),
                    "text/csv; charset=utf-8",
                )
            else:
                raise ApiError(404, "Route not found.")
        except Exception as error:
            self._handle_error(error)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        try:
            payload = self._read_json()
            if path == "/api/check":
                device_id = _validate_device_id(payload.get("device_id"))
                sample_index = payload.get("sample_index")
                if isinstance(sample_index, bool) or not isinstance(sample_index, int):
                    raise ApiError(400, "sample_index must be an integer.")
                self._send(
                    200,
                    _run_security_check(device_id, sample_index),
                )
            elif path == "/api/replay":
                device_id = _validate_device_id(payload.get("device_id"))
                label = payload.get("label")
                if (
                    isinstance(label, bool)
                    or not isinstance(label, int)
                    or label not in (0, 1)
                ):
                    raise ApiError(400, "label must be 0 (BENIGN) or 1 (DDoS).")
                sample_index = _next_sample_index(label)
                self._send(
                    200,
                    _run_security_check(device_id, sample_index),
                )
            elif path == "/api/demo/reset":
                global _blocklist
                with _security_lock:
                    reset_rate_limiter()
                    _blocklist = TemporaryDeviceBlocklist()
                with _event_lock:
                    _runtime_events.clear()
                    _sample_cursors.update({0: 0, 1: 0})
                simulation = _reset_simulation()
                self._send(
                    200,
                    {
                        "status": "reset",
                        "message": (
                            "Request history, rate limits, and simulation energy "
                            "were reset."
                        ),
                        "timestamp": _utc_now(),
                        "simulation": simulation,
                    },
                )
            elif path == "/api/simulation/start":
                self._send(202, _start_simulation(payload))
            elif path == "/api/simulation/pause":
                self._send(200, _control_simulation("pause"))
            elif path == "/api/simulation/resume":
                self._send(200, _control_simulation("resume"))
            elif path == "/api/simulation/next-round":
                self._send(200, _control_simulation("next-round"))
            elif path == "/api/simulation/reset":
                self._send(200, _reset_simulation())
            elif path == "/api/simulation/set-energy":
                device_id = _validate_device_id(payload.get("device_id"))
                remaining_energy = payload.get("remaining_energy")
                self._send(
                    200,
                    _set_demo_client_energy(device_id, remaining_energy),
                )
            elif path == "/api/experiments/run":
                status = _start_experiment(payload)
                self._send(202, status)
            else:
                raise ApiError(404, "Route not found.")
        except Exception as error:
            self._handle_error(error)

    def log_message(self, format_string, *args):
        print(
            "%s - %s"
            % (self.address_string(), format_string % args),
            flush=True,
        )


def main():
    if not FRONTEND_DIR.is_dir():
        raise FileNotFoundError(f"Frontend directory not found: {FRONTEND_DIR}")
    server = ThreadingHTTPServer((HOST, PORT), DemoRequestHandler)
    server.daemon_threads = True
    print(f"Frontend and Python API available at http://{HOST}:{PORT}/")
    print("Streamlit research dashboard remains available on its own port.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping live-demo API.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()