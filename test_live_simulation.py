import unittest
from unittest.mock import patch

import numpy as np

import federated_learning
from energy_config import CLIENT_CONFIG, MINIMUM_ENERGY_THRESHOLD
from energy_aware_selection import select_clients
from energy_simulator import (
    charge_energy_costs,
    create_energy_state,
    get_inference_cost,
)
from federated_learning import (
    _select_energy_aware_clients,
    run_federated_experiment,
)


class LiveSimulationEnergyTests(unittest.TestCase):
    def test_fresh_demo_has_all_clients_eligible_no_static_low_energy(self):
        energy_state = create_energy_state()
        self.assertEqual(
            energy_state,
            {
                "client1": 100.0,
                "client2": 100.0,
                "client3": 100.0,
                "client4": 100.0,
                "client5": 100.0,
            },
        )
        low_energy_clients = [
            client_id
            for client_id, available in energy_state.items()
            if available < MINIMUM_ENERGY_THRESHOLD
        ]
        client_data = [
            (
                np.zeros((20, 1)),
                np.tile(np.array([0, 1]), 10),
            )
            for _ in CLIENT_CONFIG
        ]

        _, projected_costs = _select_energy_aware_clients(
            energy_state,
            client_data,
            inference_records=20,
            round_number=1,
        )
        fl_eligible_clients = select_clients(
            energy_state,
            additional_costs=projected_costs,
            max_clients=None,
        )

        self.assertEqual(low_energy_clients, [])
        self.assertEqual(
            set(fl_eligible_clients),
            {"client1", "client2", "client3", "client4", "client5"},
        )

    def test_round_selection_distinguishes_low_energy_from_training_budget(self):
        energy_state = create_energy_state()
        energy_state["client4"] = 22.0
        energy_state["client5"] = 12.0
        client_data = [
            (
                np.zeros((20, 1)),
                np.tile(np.array([0, 1]), 10),
            )
            for _ in CLIENT_CONFIG
        ]
        X_test = np.zeros((20, 1))
        y_test = np.tile(np.array([0, 1]), 10)
        events = []

        with patch.object(
            federated_learning,
            "create_energy_state",
            return_value=energy_state.copy(),
        ):
            run_federated_experiment(
                client_data,
                X_test,
                y_test,
                energy_aware=True,
                track_energy=True,
                rounds=1,
                event_callback=events.append,
            )

        selection = next(
            event for event in events if event["stage"] == "client_selection"
        )
        details = {
            detail["client_id"]: detail
            for detail in selection["selection_details"]
        }
        self.assertNotIn("LOW ENERGY", details["client4"]["reason"])
        self.assertIn("LOW ENERGY", details["client5"]["reason"])
        self.assertTrue(details["client4"]["selected"])
        self.assertFalse(details["client5"]["selected"])

    def test_round_robin_selection_rotates_and_excludes_low_energy_clients(self):
        energy_state = create_energy_state()
        energy_state["client5"] = 40.0
        selected_by_round = [
            select_clients(energy_state, round_number=round_number)
            for round_number in range(1, 6)
        ]

        # All clients participate each round when energy is above threshold
        self.assertEqual(
            selected_by_round[0], ["client1", "client2", "client3", "client4", "client5"]
        )
        self.assertEqual(
            selected_by_round[1], ["client1", "client2", "client3", "client4", "client5"]
        )
        self.assertEqual(
            selected_by_round[2], ["client1", "client2", "client3", "client4", "client5"]
        )
        self.assertEqual(
            {client_id for selected in selected_by_round for client_id in selected},
            set(CLIENT_CONFIG),
        )
        self.assertTrue(all(len(selected) == 5 for selected in selected_by_round))

        energy_state["client5"] = 12.0
        self.assertNotIn(
            "client5",
            select_clients(energy_state, round_number=2),
        )

    def test_inference_cost_tracks_processed_records_and_is_charged(self):
        config = {
            "client1": {
                "initial_energy": 10.0,
                "training_cost": 3.0,
                "communication_cost": 1.0,
            }
        }
        cost = get_inference_cost("client1", 5, 10, config)
        energy_state = {"client1": 10.0}

        charged = charge_energy_costs({"client1": cost}, energy_state)

        self.assertAlmostEqual(cost, 1.5)
        self.assertEqual(charged, {"client1": 1.5})
        self.assertAlmostEqual(energy_state["client1"], 8.5)

    def test_selection_respects_additional_inference_budget(self):
        config = {
            "client1": {
                "initial_energy": 10.0,
                "training_cost": 2.0,
                "communication_cost": 1.0,
            }
        }
        energy_state = {"client1": 8.5}

        without_inference = select_clients(
            energy_state,
            max_clients=None,
            client_configs=config,
            minimum_energy_threshold=5.0,
        )
        with_inference = select_clients(
            energy_state,
            max_clients=None,
            client_configs=config,
            additional_costs={"client1": 0.6},
            minimum_energy_threshold=5.0,
        )

        self.assertEqual(without_inference, ["client1"])
        self.assertEqual(with_inference, ["client1"])

    def test_federated_round_reports_actual_inference_and_energy(self):
        client_data = []
        for client_number in range(5):
            features = np.array(
                [[float(index), float((index + client_number) % 3)] for index in range(20)]
            )
            labels = np.tile(np.array([0, 1]), 10)
            client_data.append((features, labels))

        X_test = np.array(
            [[float(index), float(index % 3)] for index in range(20)]
        )
        y_test = np.tile(np.array([0, 1]), 10)
        events = []
        model_updates = []

        result = run_federated_experiment(
            client_data,
            X_test,
            y_test,
            energy_aware=True,
            track_energy=True,
            rounds=1,
            event_callback=events.append,
            model_callback=lambda model, round_number: model_updates.append(
                (round_number, model.predict(X_test).copy())
            ),
        )

        rows = result["participation_rows"]
        metrics = result["round_metrics"][0]
        selected_rows = [row for row in rows if row["Participated"]]
        inferenced_records = sum(
            event["records"]
            for event in events
            if event["stage"] == "client_inference_completed"
        )

        self.assertEqual(len(selected_rows), 5)
        self.assertEqual(inferenced_records, len(y_test))
        self.assertAlmostEqual(
            sum(row["Energy_Used"] for row in rows),
            metrics["Energy_Used"],
        )
        for row in selected_rows:
            components = (
                row["Training_Energy_Used"]
                + row["Communication_Energy_Used"]
                + row["Inference_Energy_Used"]
            )
            self.assertAlmostEqual(row["Energy_Used"], components)
            self.assertAlmostEqual(
                row["Energy_Remaining"],
                row["Energy_Before"] - components,
            )
        self.assertEqual(
            metrics["Predicted_Benign"] + metrics["Predicted_DDoS"],
            len(y_test),
        )
        stages = [event["stage"] for event in events]
        self.assertIn("aggregation_completed", stages)
        self.assertIn("detection_completed", stages)
        self.assertIn("energy_updated", stages)
        self.assertEqual(stages[-1], "simulation_completed")
        self.assertEqual(len(model_updates), 1)
        self.assertEqual(model_updates[0][0], 1)
        self.assertEqual(len(model_updates[0][1]), len(X_test))


if __name__ == "__main__":
    unittest.main()
