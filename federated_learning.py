
import argparse
import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.preprocessing import StandardScaler

from energy_config import (
    CLIENT_CONFIG,
    MAX_CLIENTS_PER_ROUND,
    MINIMUM_ENERGY_THRESHOLD,
)
from energy_aware_selection import select_clients
from energy_simulator import (
    charge_energy_costs,
    create_energy_state,
    get_inference_cost,
    get_round_cost,
)
from security.defense import defend_update


PROJECT_DIR = Path(__file__).resolve().parent
CLIENT_DIR = PROJECT_DIR / "CLIENT_DATA"
TEST_FILE = PROJECT_DIR / "data" / "independent_test.csv"
ENERGY_LOG_FILE = PROJECT_DIR / "energy_federated_rounds.csv"
ENERGY_LOG_FIELDS = [
    "Round",
    "Client",
    "Participated",
    "Energy_Before",
    "Training_Energy_Used",
    "Communication_Energy_Used",
    "Inference_Energy_Used",
    "Energy_Used",
    "Energy_Remaining",
]

NUMBER_OF_CLIENTS = 5
ROUNDS = 5
LOCAL_EPOCHS = 3
RANDOM_SEED = 42
LABEL_COLUMN = "Label"


def build_energy_round_rows(
    round_number,
    energy_before,
    energy_state,
    selected_clients,
    energy_components,
):
    """Create one energy and participation record for each client."""
    return [
        _build_energy_round_row(
            round_number,
            client_id,
            energy_before,
            energy_state,
            selected_clients,
            energy_components,
        )
        for client_id in CLIENT_CONFIG
    ]


def _build_energy_round_row(
    round_number,
    client_id,
    energy_before,
    energy_state,
    selected_clients,
    energy_components,
):
    components = energy_components.get(client_id, {})
    training = components.get("training", 0.0)
    communication = components.get("communication", 0.0)
    inference = components.get("inference", 0.0)
    return {
        "Round": round_number,
        "Client": client_id,
        "Participated": client_id in selected_clients,
        "Energy_Before": energy_before[client_id],
        "Training_Energy_Used": training,
        "Communication_Energy_Used": communication,
        "Inference_Energy_Used": inference,
        "Energy_Used": training + communication + inference,
        "Energy_Remaining": energy_state[client_id],
    }


def save_energy_round_log(rows, output_path):
    """Write a new log file without replacing an earlier experiment."""
    with output_path.open("x", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=ENERGY_LOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def load_dataset(file_path):
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    df = pd.read_csv(file_path)

    if LABEL_COLUMN not in df.columns:
        raise ValueError(f"Missing '{LABEL_COLUMN}' in {file_path.name}")

    labels = pd.to_numeric(df[LABEL_COLUMN], errors="coerce")

    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError(
            f"{file_path.name} must contain only labels 0 and 1."
        )

    features = df.drop(columns=[LABEL_COLUMN]).apply(
        pd.to_numeric, errors="coerce"
    )
    features = features.replace([np.inf, -np.inf], np.nan)

    valid_rows = features.notna().all(axis=1)
    features = features.loc[valid_rows].reset_index(drop=True)
    labels = labels.loc[valid_rows].astype(int).reset_index(drop=True)

    if features.empty:
        raise ValueError(f"No valid rows in {file_path.name}")

    if features.shape[1] == 0:
        raise ValueError(f"No feature columns in {file_path.name}")

    return features, labels


def average_client_models(client_models, client_sizes):
    if not client_models or len(client_models) != len(client_sizes):
        raise ValueError("Client models and sizes must match.")

    total_size = sum(client_sizes)

    if total_size <= 0:
        raise ValueError("Total client training size must be positive.")

    coefficients = sum(
        model.coef_ * size
        for model, size in zip(client_models, client_sizes)
    ) / total_size

    intercepts = sum(
        model.intercept_ * size
        for model, size in zip(client_models, client_sizes)
    ) / total_size

    return coefficients, intercepts


def build_model_update(global_model, local_model):
    """Return the local model parameter change relative to the global model."""
    coefficient_delta = (
        local_model.coef_.copy() - global_model.coef_.copy()
    )
    intercept_delta = (
        local_model.intercept_.copy() - global_model.intercept_.copy()
    )
    return np.concatenate(
        (
            coefficient_delta.ravel(),
            intercept_delta.ravel(),
        )
    )


def apply_model_update(global_model, defended_update):
    """Apply a defended parameter change without changing the source update."""
    coefficient_size = global_model.coef_.size
    coefficient_delta = defended_update[:coefficient_size].reshape(
        global_model.coef_.shape
    )
    intercept_delta = defended_update[coefficient_size:].reshape(
        global_model.intercept_.shape
    )

    return (
        global_model.coef_.copy() + coefficient_delta,
        global_model.intercept_.copy() + intercept_delta,
    )


def prepare_data(include_preprocessor=False):
    client_frames = []
    feature_columns = None

    for client_id in range(1, NUMBER_OF_CLIENTS + 1):
        client_file = CLIENT_DIR / f"iot_client_{client_id}.csv"
        X, y = load_dataset(client_file)

        if feature_columns is None:
            feature_columns = list(X.columns)
        elif list(X.columns) != feature_columns:
            raise ValueError(
                f"Feature columns or order differ in "
                f"{client_file.name}."
            )

        if set(y.unique()) != {0, 1}:
            raise ValueError(
                f"{client_file.name} must contain both classes."
            )

        client_frames.append((X, y))

    X_test, y_test = load_dataset(TEST_FILE)

    if list(X_test.columns) != feature_columns:
        raise ValueError(
            "Independent test feature columns or order do not match "
            "the client training data."
        )

    # Fit preprocessing on training data only.
    X_all_train = pd.concat(
        [X for X, _ in client_frames],
        ignore_index=True,
    )

    scaler = StandardScaler()
    scaler.fit(X_all_train)

    scaled_clients = []

    for X, y in client_frames:
        scaled_clients.append(
            (scaler.transform(X), y.to_numpy(dtype=int))
        )

    X_test_scaled = scaler.transform(X_test)

    print("Training records:", len(X_all_train))
    print("Independent test records:", len(X_test))
    print("Scaler fitted on training records only.")

    print("\nIndependent test class counts:")
    print(y_test.value_counts().sort_index().rename(
        index={0: "Normal", 1: "DDoS"}
    ))

    prepared_data = (
        scaled_clients,
        X_test_scaled,
        y_test.to_numpy(dtype=int),
    )
    if include_preprocessor:
        return (
            *prepared_data,
            scaler,
            tuple(feature_columns),
        )
    return prepared_data


def create_poisoned_client_data(client_data, malicious_client, poison_rate):
    """Copy client data and flip a deterministic share of one client's labels."""
    if not 1 <= malicious_client <= len(client_data):
        raise ValueError("Malicious client must refer to a loaded client.")
    if not 0.0 <= poison_rate <= 1.0:
        raise ValueError("Poison rate must be between 0.0 and 1.0.")

    poisoned_data = [(X, y.copy()) for X, y in client_data]
    labels = poisoned_data[malicious_client - 1][1]
    flip_count = int(round(len(labels) * poison_rate))
    if flip_count:
        rng = np.random.default_rng(RANDOM_SEED + malicious_client)
        indices = rng.choice(len(labels), size=flip_count, replace=False)
        labels[indices] = 1 - labels[indices]
    return poisoned_data


ROUND_METRIC_FIELDS = [
    "Strategy",
    "Round",
    "Participating_Clients",
    "Energy_Used",
    "Predicted_Benign",
    "Predicted_DDoS",
    "Correct_Predictions",
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "False_Positive_Rate",
]
POISONING_ROUND_METRIC_FIELDS = [
    "Configuration",
    "Round",
    "Accuracy",
    "DDoS_Recall",
    "Malicious_Client",
    "Poison_Rate",
    "Malicious_Client_Selected",
    "Defense_Decision",
]
MULTI_SEED_RESULT_FIELDS = [
    "Seed",
    "Strategy",
    "Accuracy",
    "Precision",
    "DDoS_Recall",
    "F1_Score",
    "Total_Participations",
    "Total_Simulated_Energy_Used",
    "Normal_Precision",
    "Normal_Recall",
    "Normal_F1_Score",
    "DDoS_Precision",
    "DDoS_F1_Score",
    "Client_1_Participations",
    "Client_2_Participations",
    "Client_3_Participations",
    "Client_4_Participations",
    "Client_5_Participations",
]
PARTICIPATION_FIELDS = ["Strategy"] + ENERGY_LOG_FIELDS
COMPARISON_SUMMARY_FIELDS = [
    "Strategy",
    "Communication_Rounds",
    "Total_Participations",
    "Total_Simulated_Energy_Used",
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "False_Positive_Rate",
]


def calculate_metrics(y_true, predictions):
    """Calculate binary classification metrics with label 1 as positive."""
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (
        matrix.ravel()
    )
    false_positive_rate = (
        false_positive / (false_positive + true_negative)
        if false_positive + true_negative
        else 0.0
    )

    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1_Score": f1_score(y_true, predictions, zero_division=0),
        "False_Positive_Rate": false_positive_rate,
    }


def calculate_per_class_metrics(y_true, predictions):
    """Calculate precision, recall, and F1 for Normal and DDoS separately."""
    return {
        "Normal_Precision": precision_score(
            y_true, predictions, pos_label=0, zero_division=0
        ),
        "Normal_Recall": recall_score(
            y_true, predictions, pos_label=0, zero_division=0
        ),
        "Normal_F1_Score": f1_score(
            y_true, predictions, pos_label=0, zero_division=0
        ),
        "DDoS_Precision": precision_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),
        "DDoS_Recall": recall_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),
        "DDoS_F1_Score": f1_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),
    }


def _select_energy_aware_clients(
    energy_state,
    client_data,
    inference_records,
    round_number,
):
    """Select the largest affordable cohort including its inference workload."""
    client_limit = (
        MAX_CLIENTS_PER_ROUND
        if MAX_CLIENTS_PER_ROUND is not None
        else len(client_data)
    )
    max_selected = min(client_limit, len(client_data))
    last_projected_costs = {}

    for selected_count in range(max_selected, 0, -1):
        records_per_client = math.ceil(inference_records / selected_count)
        projected_inference_costs = {
            client_id: get_inference_cost(
                client_id,
                records_per_client,
                len(client_data[int(client_id[len("client"):]) - 1][1]),
            )
            for client_id in CLIENT_CONFIG
        }
        last_projected_costs = projected_inference_costs
        eligible = select_clients(
            energy_state,
            additional_costs=projected_inference_costs,
            round_number=round_number,
        )
        if len(eligible) >= selected_count:
            return (
                eligible[:selected_count],
                projected_inference_costs,
            )

    return [], last_projected_costs


def run_federated_experiment(
    client_data,
    X_test,
    y_test,
    energy_aware,
    track_energy,
    defense_enabled=True,
    configuration=None,
    malicious_client=None,
    poison_rate=0.0,
    seed=RANDOM_SEED,
    rounds=None,
    event_callback=None,
    model_callback=None,
):
    """Run one policy from the same deterministic initial model."""
    round_count = ROUNDS if rounds is None else rounds
    if not isinstance(round_count, int) or isinstance(round_count, bool):
        raise ValueError("Rounds must be an integer.")
    if not 1 <= round_count <= 50:
        raise ValueError("Rounds must be between 1 and 50.")

    first_X, first_y = client_data[0]
    global_model = SGDClassifier(
        loss="log_loss",
        random_state=seed,
        max_iter=1000,
        tol=1e-3,
    )
    initial_size = min(100, len(first_X))
    global_model.partial_fit(
        first_X[:initial_size],
        first_y[:initial_size],
        classes=np.array([0, 1]),
    )

    strategy = configuration or (
        "Energy-aware FedAvg" if energy_aware else "Standard FedAvg"
    )
    energy_state = create_energy_state() if track_energy else None
    client_numbers = {
        f"client{number}": number
        for number in range(1, len(client_data) + 1)
    }
    if track_energy and set(client_numbers) != set(CLIENT_CONFIG):
        raise ValueError(
            "Energy configuration must match the loaded training clients."
        )

    participation_rows = []
    round_metrics = []
    poisoning_round_metrics = []
    print(f"\nStarting {strategy}...")
    if event_callback is not None:
        event_callback(
            {
                "stage": "simulation_initialized",
                "strategy": strategy,
                "rounds": round_count,
                "clients": [
                    {
                        "client_id": f"client{index}",
                        "training_records": int(len(data[1])),
                        "initial_energy": (
                            float(CLIENT_CONFIG[f"client{index}"]["initial_energy"])
                            if track_energy
                            else None
                        ),
                    }
                    for index, data in enumerate(client_data, start=1)
                ],
                "test_records": int(len(y_test)),
                "features": int(X_test.shape[1]),
            }
        )

    for round_no in range(1, round_count + 1):
        client_models = []
        client_sizes = []
        energy_components = {
            client_id: {
                "training": 0.0,
                "communication": 0.0,
                "inference": 0.0,
            }
            for client_id in CLIENT_CONFIG
        } if track_energy else {}
        energy_before = energy_state.copy() if track_energy else {}
        if event_callback is not None:
            event_callback(
                {
                    "stage": "round_started",
                    "round": round_no,
                    "rounds": round_count,
                    "energy_before": dict(energy_before),
                }
            )

        projected_inference_costs = {}
        if energy_aware and track_energy:
            selected_clients, projected_inference_costs = (
                _select_energy_aware_clients(
                    energy_state,
                    client_data,
                    len(y_test),
                    round_no,
                )
            )
            selected_client_ids = [
                client_numbers[client_id]
                for client_id in selected_clients
            ]
        elif energy_aware:
            selected_clients = select_clients(
                energy_state,
                round_number=round_no,
            )
            selected_client_ids = [
                client_numbers[client_id]
                for client_id in selected_clients
            ]
        else:
            selected_client_ids = list(range(1, len(client_data) + 1))
            selected_clients = [
                f"client{client_id}"
                for client_id in selected_client_ids
            ]

        print(f"\nRound {round_no}/{round_count}")
        print("  Participating clients:", selected_client_ids)
        if event_callback is not None:
            selected_set = set(selected_clients)
            selection_details = []
            for client_id, available_energy in energy_before.items():
                base_cost = get_round_cost(client_id)
                inference_cost = projected_inference_costs.get(client_id, 0.0)
                required_energy = (
                    base_cost + inference_cost + MINIMUM_ENERGY_THRESHOLD
                )
                if client_id in selected_set:
                    reason = "Selected: eligible in the rotating round priority."
                elif available_energy < MINIMUM_ENERGY_THRESHOLD:
                    reason = (
                        f"Skipped - LOW ENERGY: {available_energy:.2f} available; "
                        f"minimum is {MINIMUM_ENERGY_THRESHOLD:.2f}."
                    )
                elif available_energy < required_energy:
                    reason = (
                        "Skipped - INSUFFICIENT TRAINING ENERGY: "
                        f"{available_energy:.2f} available; "
                        f"{required_energy:.2f} required including reserve."
                    )
                else:
                    reason = (
                        "Skipped - CLIENT LIMIT: eligible, but the per-round client limit "
                        "was reached."
                    )
                selection_details.append(
                    {
                        "client_id": client_id,
                        "available_energy": float(available_energy),
                        "training_communication_cost": float(base_cost),
                        "projected_inference_cost": float(inference_cost),
                        "minimum_energy_threshold": MINIMUM_ENERGY_THRESHOLD,
                        "required_energy": float(required_energy),
                        "selected": client_id in selected_set,
                        "reason": reason,
                    }
                )
            event_callback(
                {
                    "stage": "client_selection",
                    "round": round_no,
                    "selected_clients": list(selected_clients),
                    "selection_details": selection_details,
                }
            )
        malicious_client_selected = (
            malicious_client in selected_client_ids
            if malicious_client is not None
            else False
        )
        malicious_decision = (
            "Not selected" if malicious_client is not None else "No malicious client"
        )

        if not selected_client_ids:
            print("  No clients meet the energy threshold; stopping.")
            if track_energy:
                participation_rows.extend(
                    build_energy_round_rows(
                        round_no,
                        energy_before,
                        energy_state,
                        selected_clients,
                        energy_components,
                    )
                )
            if event_callback is not None:
                event_callback(
                    {
                        "stage": "round_stopped",
                        "round": round_no,
                        "message": "No clients can meet the energy threshold.",
                    }
                )
            break

        round_updates = []
        for client_id in selected_client_ids:
            X_client, y_client = client_data[client_id - 1]
            local_model = SGDClassifier(
                loss="log_loss",
                random_state=seed + client_id,
            )
            local_model.coef_ = global_model.coef_.copy()
            local_model.intercept_ = global_model.intercept_.copy()
            local_model.classes_ = global_model.classes_.copy()
            local_model.n_features_in_ = global_model.n_features_in_

            rng = np.random.default_rng(
                seed + round_no * 100 + client_id
            )
            if event_callback is not None:
                event_callback(
                    {
                        "stage": "local_training_started",
                        "round": round_no,
                        "client_id": f"client{client_id}",
                        "records": int(len(X_client)),
                        "epochs": LOCAL_EPOCHS,
                    }
                )
            for epoch in range(1, LOCAL_EPOCHS + 1):
                indices = rng.permutation(len(X_client))
                local_model.partial_fit(
                    X_client[indices],
                    y_client[indices],
                )
                if event_callback is not None:
                    event_callback(
                        {
                            "stage": "local_epoch_completed",
                            "round": round_no,
                            "client_id": f"client{client_id}",
                            "epoch": epoch,
                            "epochs": LOCAL_EPOCHS,
                            "progress": int(epoch * 100 / LOCAL_EPOCHS),
                        }
                    )

            model_update = build_model_update(global_model, local_model)
            if track_energy:
                training_cost = float(
                    CLIENT_CONFIG[f"client{client_id}"]["training_cost"]
                )
                charge_energy_costs(
                    {f"client{client_id}": training_cost},
                    energy_state,
                )
                energy_components[f"client{client_id}"]["training"] = (
                    training_cost
                )
            else:
                training_cost = 0.0

            round_updates.append({
                "client_id": f"client{client_id}",
                "client_number": client_id,
                "dataset_size": len(X_client),
                "model": local_model,
                "update": model_update,
            })

            if track_energy:
                communication_cost = float(
                    CLIENT_CONFIG[f"client{client_id}"]["communication_cost"]
                )
                charge_energy_costs(
                    {f"client{client_id}": communication_cost},
                    energy_state,
                )
                energy_components[f"client{client_id}"]["communication"] = (
                    communication_cost
                )
            else:
                communication_cost = 0.0
            if event_callback is not None:
                event_callback(
                    {
                        "stage": "local_training_completed",
                        "round": round_no,
                        "client_id": f"client{client_id}",
                        "records": int(len(X_client)),
                        "training_energy_used": training_cost,
                        "communication_energy_used": communication_cost,
                        "energy_remaining": (
                            float(energy_state[f"client{client_id}"])
                            if track_energy
                            else None
                        ),
                    }
                )

        if event_callback is not None:
            event_callback(
                {
                    "stage": "aggregation_started",
                    "round": round_no,
                    "updates_received": len(round_updates),
                }
            )

        peer_update_arrays = [
            entry["update"].copy()
            for entry in round_updates
        ]
        peer_norms = [
            float(np.linalg.norm(update))
            for update in peer_update_arrays
        ]
        median_peer_norm = (
            float(np.median(peer_norms))
            if peer_norms
            else 1.0
        )
        clipping_limit = max(1.0, median_peer_norm * 1.5)
        defense_decisions = []

        for entry_index, entry in enumerate(round_updates):
            if defense_enabled:
                result = defend_update(
                    entry["update"],
                    client_id=entry["client_id"],
                    round_number=round_no,
                    peer_updates=[
                        peer_entry["update"].copy()
                        for peer_index, peer_entry in enumerate(round_updates)
                        if peer_index != entry_index
                    ],
                    reference_update=None,
                    max_norm=clipping_limit,
                    suspicious_z_score=10000.0,
                    reject_z_score=10000.0,
                )
            else:
                result = {
                    "decision": "defense off",
                    "reason": "Defense disabled for poisoning comparison.",
                    "defended_update": entry["update"].copy(),
                }

            print(
                f"  Security {entry['client_id']}: "
                f"{result['decision']} - {result['reason']}"
            )
            defense_decisions.append(
                {
                    "client_id": entry["client_id"],
                    "decision": result["decision"],
                    "reason": result["reason"],
                }
            )

            if entry["client_number"] == malicious_client:
                malicious_decision = result["decision"].title()

            if result["decision"] == "rejected":
                continue

            defended_update = result["defended_update"]
            defended_coefficients, defended_intercept = apply_model_update(
                global_model,
                defended_update,
            )
            defended_model = SGDClassifier(
                loss="log_loss",
                random_state=seed + entry["client_number"],
            )
            defended_model.coef_ = defended_coefficients.copy()
            defended_model.intercept_ = defended_intercept.copy()
            defended_model.classes_ = global_model.classes_.copy()
            defended_model.n_features_in_ = global_model.n_features_in_

            client_models.append(defended_model)
            client_sizes.append(entry["dataset_size"])

        if client_models:
            global_model.coef_, global_model.intercept_ = (
                average_client_models(client_models, client_sizes)
            )
            if model_callback is not None:
                model_callback(global_model, round_no)
        else:
            print("  Security: no accepted or reduced updates; global model unchanged.")
        if event_callback is not None:
            event_callback(
                {
                    "stage": "aggregation_completed",
                    "round": round_no,
                    "updates_received": len(round_updates),
                    "updates_aggregated": len(client_models),
                    "defense_decisions": defense_decisions,
                    "global_model_updated": bool(client_models),
                }
            )

        if event_callback is not None:
            event_callback(
                {
                    "stage": "detection_started",
                    "round": round_no,
                    "test_records": int(len(y_test)),
                    "inference_clients": list(selected_clients),
                }
            )
        predictions = np.empty(len(y_test), dtype=int)
        inference_shards = np.array_split(
            np.arange(len(y_test)),
            len(selected_clients),
        )
        for client_id, indices in zip(selected_clients, inference_shards):
            client_number = client_numbers[client_id]
            client_predictions = global_model.predict(X_test[indices])
            predictions[indices] = client_predictions
            inference_cost = 0.0
            if track_energy:
                inference_cost = get_inference_cost(
                    client_id,
                    len(indices),
                    len(client_data[client_number - 1][1]),
                )
                charge_energy_costs(
                    {client_id: inference_cost},
                    energy_state,
                )
                energy_components[client_id]["inference"] = inference_cost
            if event_callback is not None:
                sample_predictions = [
                    {
                        "sample_index": int(sample_index),
                        "actual_label": int(y_test[sample_index]),
                        "prediction": int(prediction),
                    }
                    for sample_index, prediction in zip(
                        indices[:5],
                        client_predictions[:5],
                    )
                ]
                event_callback(
                    {
                        "stage": "client_inference_completed",
                        "round": round_no,
                        "client_id": client_id,
                        "records": int(len(indices)),
                        "inference_energy_used": float(inference_cost),
                        "energy_remaining": (
                            float(energy_state[client_id])
                            if track_energy
                            else None
                        ),
                        "predicted_benign": int(
                            np.count_nonzero(client_predictions == 0)
                        ),
                        "predicted_ddos": int(
                            np.count_nonzero(client_predictions == 1)
                        ),
                        "sample_predictions": sample_predictions,
                    }
                )

        metrics = calculate_metrics(y_test, predictions)
        predicted_benign = int(np.count_nonzero(predictions == 0))
        predicted_ddos = int(np.count_nonzero(predictions == 1))
        correct_predictions = int(np.count_nonzero(y_test == predictions))
        energy_used = sum(
            component["training"]
            + component["communication"]
            + component["inference"]
            for component in energy_components.values()
        )
        round_metrics.append(
            {
                "Strategy": strategy,
                "Round": round_no,
                "Participating_Clients": len(selected_client_ids),
                "Energy_Used": energy_used,
                "Predicted_Benign": predicted_benign,
                "Predicted_DDoS": predicted_ddos,
                "Correct_Predictions": correct_predictions,
                **metrics,
            }
        )
        if track_energy:
            participation_rows.extend(
                build_energy_round_rows(
                    round_no,
                    energy_before,
                    energy_state,
                    selected_clients,
                    energy_components,
                )
            )
        if event_callback is not None:
            event_callback(
                {
                    "stage": "detection_completed",
                    "round": round_no,
                    "metrics": metrics,
                    "predicted_benign": predicted_benign,
                    "predicted_ddos": predicted_ddos,
                    "actual_benign": int(np.count_nonzero(y_test == 0)),
                    "actual_ddos": int(np.count_nonzero(y_test == 1)),
                    "correct_predictions": correct_predictions,
                }
            )
            event_callback(
                {
                    "stage": "energy_updated",
                    "round": round_no,
                    "energy_used": energy_used,
                    "energy_remaining": (
                        {
                            client_id: float(remaining)
                            for client_id, remaining in energy_state.items()
                        }
                        if track_energy
                        else {}
                    ),
                    "energy_components": energy_components,
                }
            )
            event_callback(
                {
                    "stage": "round_completed",
                    "round": round_no,
                    "metrics": metrics,
                    "energy_used": energy_used,
                    "selected_clients": list(selected_clients),
                }
            )
        if configuration is not None:
            poisoning_round_metrics.append(
                {
                    "Configuration": configuration,
                    "Round": round_no,
                    "Accuracy": metrics["Accuracy"],
                    "DDoS_Recall": metrics["Recall"],
                    "Malicious_Client": malicious_client,
                    "Poison_Rate": poison_rate,
                    "Malicious_Client_Selected": malicious_client_selected,
                    "Defense_Decision": malicious_decision,
                }
            )

        print(f"  Accuracy:  {metrics['Accuracy']:.4f}")
        print(f"  Precision: {metrics['Precision']:.4f}")
        print(f"  Recall:    {metrics['Recall']:.4f}")
        print(f"  F1-score:  {metrics['F1_Score']:.4f}")
        print(f"  FPR:       {metrics['False_Positive_Rate']:.4f}")

    final_predictions = (
        predictions if round_metrics else global_model.predict(X_test)
    )
    final_metrics = calculate_metrics(y_test, final_predictions)
    final_per_class_metrics = calculate_per_class_metrics(
        y_test,
        final_predictions,
    )

    print(f"\nFinal {strategy} test results")
    for metric_name, metric_value in final_metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")
    print("\nConfusion matrix (rows=actual, columns=predicted):")
    print(confusion_matrix(y_test, final_predictions, labels=[0, 1]))
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            final_predictions,
            labels=[0, 1],
            target_names=["Normal", "DDoS"],
            zero_division=0,
        )
    )
    if event_callback is not None:
        event_callback(
            {
                "stage": "simulation_completed",
                "rounds_completed": len(round_metrics),
                "final_metrics": final_metrics,
                "final_per_class_metrics": final_per_class_metrics,
                "predicted_benign": int(
                    np.count_nonzero(final_predictions == 0)
                ),
                "predicted_ddos": int(
                    np.count_nonzero(final_predictions == 1)
                ),
                "correct_predictions": int(
                    np.count_nonzero(y_test == final_predictions)
                ),
                "energy_remaining": (
                    {
                        client_id: float(remaining)
                        for client_id, remaining in energy_state.items()
                    }
                    if track_energy
                    else {}
                ),
            }
        )

    return {
        "strategy": strategy,
        "participation_rows": participation_rows,
        "round_metrics": round_metrics,
        "poisoning_round_metrics": poisoning_round_metrics,
        "final_metrics": final_metrics,
        "final_per_class_metrics": final_per_class_metrics,
    }


def write_new_csv(output_path, fieldnames, rows):
    """Create a CSV without replacing an earlier result."""
    with output_path.open("x", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_comparison_results(results, results_dir):
    """Save participation, round metrics, and final policy summaries."""
    results_dir.mkdir(parents=True, exist_ok=False)

    participation_rows = []
    round_metrics = []
    summary_rows = []

    for result in results:
        strategy = result["strategy"]
        participation_rows.extend(
            {"Strategy": strategy, **row}
            for row in result["participation_rows"]
        )
        round_metrics.extend(result["round_metrics"])

        total_energy = sum(
            row["Energy_Used"] for row in result["participation_rows"]
        )
        total_participations = sum(
            row["Participated"] for row in result["participation_rows"]
        )
        summary_rows.append(
            {
                "Strategy": strategy,
                "Communication_Rounds": len(result["round_metrics"]),
                "Total_Participations": total_participations,
                "Total_Simulated_Energy_Used": total_energy,
                **result["final_metrics"],
            }
        )

    write_new_csv(
        results_dir / "participation.csv",
        PARTICIPATION_FIELDS,
        participation_rows,
    )
    write_new_csv(
        results_dir / "round_metrics.csv",
        ROUND_METRIC_FIELDS,
        round_metrics,
    )
    write_new_csv(
        results_dir / "comparison_summary.csv",
        COMPARISON_SUMMARY_FIELDS,
        summary_rows,
    )
    print("\nComparison summary:")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print("Comparison files saved in:", results_dir)


def save_poisoning_round_results(rows, output_path):
    """Save one read-friendly row per poisoning experiment round."""
    write_new_csv(output_path, POISONING_ROUND_METRIC_FIELDS, rows)
    print("Poisoning round results saved in:", output_path)


def build_multi_seed_result_row(seed, result):
    """Summarize one seeded run using existing metrics and participation logs."""
    client_counts = {
        f"Client_{client_id}_Participations": sum(
            row["Client"] == f"client{client_id}" and row["Participated"]
            for row in result["participation_rows"]
        )
        for client_id in range(1, NUMBER_OF_CLIENTS + 1)
    }
    return {
        "Seed": seed,
        "Strategy": result["strategy"],
        "Accuracy": result["final_metrics"]["Accuracy"],
        "Precision": result["final_metrics"]["Precision"],
        "DDoS_Recall": result["final_metrics"]["Recall"],
        "F1_Score": result["final_metrics"]["F1_Score"],
        "Total_Participations": sum(
            row["Participated"] for row in result["participation_rows"]
        ),
        "Total_Simulated_Energy_Used": sum(
            row["Energy_Used"] for row in result["participation_rows"]
        ),
        **result["final_per_class_metrics"],
        **client_counts,
    }


def save_multi_seed_results(rows, output_path):
    """Save seeded evaluations and print mean, spread, minimum, and maximum."""
    write_new_csv(output_path, MULTI_SEED_RESULT_FIELDS, rows)
    frame = pd.DataFrame(rows)
    summary_columns = [
        "Accuracy",
        "Precision",
        "DDoS_Recall",
        "F1_Score",
        "Total_Participations",
        "Total_Simulated_Energy_Used",
    ]
    summary = frame.groupby("Strategy")[summary_columns].agg(
        ["mean", "std", "min", "max"]
    )
    print("\nMulti-seed mean/std/min/max summary:")
    print(summary.to_string())

    energy_rows = frame[frame["Strategy"] == "Energy-aware FedAvg"]
    participation_columns = [
        f"Client_{client_id}_Participations"
        for client_id in range(1, NUMBER_OF_CLIENTS + 1)
    ]
    if all(energy_rows[column].nunique() == 1 for column in participation_columns):
        print(
            "Energy-aware client selection was deterministic across seeds; "
            "only stochastic training behavior varied."
        )
    else:
        print("Energy-aware client participation varied across seeds.")
    print("Multi-seed results saved in:", output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Train and compare standard and energy-aware FedAvg."
    )
    policy_group = parser.add_mutually_exclusive_group()
    policy_group.add_argument(
        "--energy-aware",
        action="store_true",
        help="Train using simulated energy-aware client selection.",
    )
    policy_group.add_argument(
        "--compare-energy",
        action="store_true",
        help="Run standard and energy-aware FedAvg with matched inputs.",
    )
    policy_group.add_argument(
        "--multi-seed-evaluation",
        action="store_true",
        help="Run standard and energy-aware FedAvg over seeds 1 through 5.",
    )
    parser.add_argument(
        "--energy-log",
        type=Path,
        default=ENERGY_LOG_FILE,
        help=(
            "New CSV path for an energy-aware run "
            f"(default: {ENERGY_LOG_FILE.name})."
        ),
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PROJECT_DIR / "week3_energy_comparison",
        help="New directory for comparison CSVs.",
    )
    parser.add_argument(
        "--poisoning-experiment",
        action="store_true",
        help=(
            "Run clean, poisoned-without-defense, and poisoned-with-defense "
            "standard-FedAvg configurations."
        ),
    )
    parser.add_argument(
        "--malicious-client",
        type=int,
        default=3,
        help="One-based client number used for the optional poisoning experiment.",
    )
    parser.add_argument(
        "--poison-rate",
        type=float,
        default=0.30,
        help="Share of malicious-client labels flipped during the poisoning experiment.",
    )
    parser.add_argument(
        "--poisoning-results",
        type=Path,
        default=PROJECT_DIR / "poisoning_round_results.csv",
        help="New CSV path for per-round poisoning experiment results.",
    )
    parser.add_argument(
        "--multi-seed-results",
        type=Path,
        default=PROJECT_DIR / "multi_seed_results.csv",
        help="New CSV path for multi-seed evaluation results.",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=ROUNDS,
        help="Communication rounds per policy (1-50).",
    )
    args = parser.parse_args()

    if not 1 <= args.rounds <= 50:
        parser.error("--rounds must be between 1 and 50.")

    energy_log_path = args.energy_log.resolve()
    results_dir = args.results_dir.resolve()
    poisoning_results_path = args.poisoning_results.resolve()
    multi_seed_results_path = args.multi_seed_results.resolve()

    if args.energy_aware and energy_log_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing energy log: {energy_log_path}. "
            "Choose a new path with --energy-log."
        )
    if args.compare_energy and results_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing results directory: {results_dir}. "
            "Choose a new path with --results-dir."
        )
    if args.poisoning_experiment and poisoning_results_path.exists():
        raise FileExistsError(
            "Refusing to overwrite existing poisoning results: "
            f"{poisoning_results_path}. Choose a new path with "
            "--poisoning-results."
        )
    if args.multi_seed_evaluation and multi_seed_results_path.exists():
        raise FileExistsError(
            "Refusing to overwrite existing multi-seed results: "
            f"{multi_seed_results_path}. Choose a new path with "
            "--multi-seed-results."
        )

    print("Loading client training data and independent test data...")
    client_data, X_test, y_test = prepare_data()

    print("\nClient training distributions:")
    for client_id, (_, y_client) in enumerate(client_data, start=1):
        print(
            f"Client {client_id}: "
            f"Normal={(y_client == 0).sum()}, "
            f"DDoS={(y_client == 1).sum()}, "
            f"Total={len(y_client)}"
        )

    if args.multi_seed_evaluation:
        multi_seed_rows = []
        for seed in range(1, 6):
            for energy_aware in (False, True):
                result = run_federated_experiment(
                    client_data,
                    X_test,
                    y_test,
                    energy_aware=energy_aware,
                    track_energy=True,
                    seed=seed,
                    rounds=args.rounds,
                )
                multi_seed_rows.append(build_multi_seed_result_row(seed, result))
        save_multi_seed_results(multi_seed_rows, multi_seed_results_path)
        return

    if args.poisoning_experiment:
        if not 1 <= args.malicious_client <= len(client_data):
            raise ValueError("--malicious-client must identify a loaded client.")
        if not 0.0 <= args.poison_rate <= 1.0:
            raise ValueError("--poison-rate must be between 0.0 and 1.0.")

        poisoned_client_data = create_poisoned_client_data(
            client_data,
            args.malicious_client,
            args.poison_rate,
        )
        experiments = [
            (
                "Clean (defense enabled)",
                client_data,
                True,
                0.0,
            ),
            (
                "Poisoned (defense off)",
                poisoned_client_data,
                False,
                args.poison_rate,
            ),
            (
                "Poisoned (defense enabled)",
                poisoned_client_data,
                True,
                args.poison_rate,
            ),
        ]
        poisoning_rows = []
        for configuration, experiment_data, defense_enabled, poison_rate in experiments:
            result = run_federated_experiment(
                experiment_data,
                X_test,
                y_test,
                energy_aware=False,
                track_energy=False,
                defense_enabled=defense_enabled,
                configuration=configuration,
                malicious_client=args.malicious_client,
                poison_rate=poison_rate,
                rounds=args.rounds,
            )
            poisoning_rows.extend(result["poisoning_round_metrics"])
        save_poisoning_round_results(poisoning_rows, poisoning_results_path)
        return

    if args.compare_energy:
        results = [
            run_federated_experiment(
                client_data,
                X_test,
                y_test,
                energy_aware=False,
                track_energy=True,
                rounds=args.rounds,
            ),
            run_federated_experiment(
                client_data,
                X_test,
                y_test,
                energy_aware=True,
                track_energy=True,
                rounds=args.rounds,
            ),
        ]
        save_comparison_results(results, results_dir)
        return

    result = run_federated_experiment(
        client_data,
        X_test,
        y_test,
        energy_aware=args.energy_aware,
        track_energy=args.energy_aware,
        rounds=args.rounds,
    )

    print("\nFederated learning completed.")
    print("Training source: CLIENT_DATA")
    print("Evaluation source: data/independent_test.csv")
    print("Clients:", NUMBER_OF_CLIENTS)
    print("Communication rounds:", args.rounds)
    print("Local epochs:", LOCAL_EPOCHS)

    if args.energy_aware:
        save_energy_round_log(
            result["participation_rows"],
            energy_log_path,
        )
        print("Energy round log:", energy_log_path)


if __name__ == "__main__":
    main()
