import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch

import pandas as pd

import demo_api
from security.temporary_device_block import TemporaryDeviceBlocklist


class FakeClock:
    def __init__(self):
        self.now = 1_000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class DemoApiBlockTests(unittest.TestCase):
    def test_fresh_energy_all_clients_eligible_no_static_low_energy(self):
        state = demo_api._initial_simulation_state()

        with patch.object(demo_api, "_active_simulation", state):
            decisions = {
                f"client{number}": demo_api._network_energy_decision(
                    f"client{number}"
                )
                for number in range(1, 6)
            }

        low_energy_clients = [
            client_id
            for client_id, decision in decisions.items()
            if decision["status"] == "low_energy"
        ]
        self.assertEqual(low_energy_clients, [])
        self.assertTrue(
            all(
                decisions[f"client{number}"]["status"] == "eligible"
                for number in range(1, 6)
            )
        )
        self.assertEqual(
            [
                (
                    client["initial_energy"],
                    client["energy_remaining"],
                    client["energy_used"],
                )
                for client in state["clients"]
            ],
            [
                (100.0, 100.0, 0.0),
                (100.0, 100.0, 0.0),
                (100.0, 100.0, 0.0),
                (100.0, 100.0, 0.0),
                (100.0, 100.0, 0.0),
            ],
        )
        self.assertEqual(
            [client["status"] for client in state["clients"]],
            ["eligible", "eligible", "eligible", "eligible", "eligible"],
        )

    def test_reset_restores_energy_from_current_client_configuration(self):
        stale_state = demo_api._initial_simulation_state()
        for client in stale_state["clients"]:
            client["energy_remaining"] = 0.0
            client["energy_used"] = client["initial_energy"]

        with (
            patch.object(demo_api, "_active_simulation", stale_state),
            patch.object(demo_api, "_simulation_worker_active", False),
            patch.object(demo_api, "_simulation_control", {"cancel": True}),
        ):
            reset_state = demo_api._reset_simulation()

        self.assertEqual(
            [
                (
                    client["initial_energy"],
                    client["energy_remaining"],
                    client["energy_used"],
                )
                for client in reset_state["clients"]
            ],
            [
                (100.0, 100.0, 0.0),
                (100.0, 100.0, 0.0),
                (100.0, 100.0, 0.0),
                (100.0, 100.0, 0.0),
                (100.0, 100.0, 0.0),
            ],
        )

    def test_selection_status_separates_energy_floor_from_training_cost(self):
        state = demo_api._initial_simulation_state(status="running")
        state["id"] = "test-job"
        selected_clients = ["client1", "client2", "client3"]
        details = []
        for client in state["clients"]:
            client_id = client["client_id"]
            if client_id == "client4":
                available, required = 22.0, 23.0
                reason = "Skipped - INSUFFICIENT TRAINING ENERGY."
            elif client_id == "client5":
                available, required = 12.0, 25.0
                reason = "Skipped - LOW ENERGY."
            else:
                available = client["energy_remaining"]
                required = available
                reason = "Selected."
            details.append(
                {
                    "client_id": client_id,
                    "available_energy": available,
                    "minimum_energy_threshold": demo_api.MINIMUM_ENERGY_THRESHOLD,
                    "required_energy": required,
                    "selected": client_id in selected_clients,
                    "reason": reason,
                }
            )

        with (
            patch.object(demo_api, "_active_simulation", state),
            patch.object(demo_api, "_simulation_control", {}),
        ):
            demo_api._apply_simulation_event(
                "test-job",
                {
                    "stage": "round_started",
                    "round": 1,
                    "rounds": 1,
                    "energy_before": {
                        client["client_id"]: client["energy_remaining"]
                        for client in state["clients"]
                    },
                },
            )
            demo_api._apply_simulation_event(
                "test-job",
                {
                    "stage": "client_selection",
                    "round": 1,
                    "selected_clients": selected_clients,
                    "selection_details": details,
                },
            )

        statuses = {
            client["client_id"]: client["status"]
            for client in state["clients"]
        }
        self.assertEqual(statuses["client4"], "insufficient_training_energy")
        self.assertEqual(statuses["client5"], "low_energy")

    def test_network_packet_totals_separate_allowed_and_blocked_traffic(self):
        totals = demo_api._network_packet_totals(
            [
                {
                    "event_type": "benign_allowed",
                    "packet_count": 4,
                },
                {
                    "event_type": "ddos_detected",
                    "status": "blocked",
                    "packet_count": 3,
                },
                {
                    "event_type": "blocked_traffic",
                    "status": "blocked",
                    "packet_count": 2,
                },
            ]
        )

        self.assertEqual(totals["packets_processed"], 9)
        self.assertEqual(totals["benign_packets"], 4)
        self.assertEqual(totals["ddos_packets"], 3)
        self.assertEqual(totals["blocked_packets"], 5)

    def test_first_training_signature_check_keeps_deployed_model(self):
        signature = ("train.csv", 1, 2)

        with (
            patch.object(demo_api, "_model_data_signature", None),
            patch.object(demo_api, "_file_signature", return_value=signature),
            patch.object(demo_api, "reset_federated_request_model") as reset_model,
        ):
            demo_api._ensure_model_uses_current_training_data()

            self.assertEqual(demo_api._model_data_signature, signature)
            reset_model.assert_not_called()

    def test_dashboard_uses_mqtt_deadline_for_active_block_countdown(self):
        deadline = (datetime.now(timezone.utc) + timedelta(seconds=60)).isoformat()
        event = {
            "source": "MQTT",
            "event_type": "blocked_traffic",
            "device_id": "client1",
            "block_started_at": datetime.now(timezone.utc).isoformat(),
            "unblock_at": deadline,
        }

        blocks = demo_api._active_mqtt_blocks([event])

        self.assertIn("client1", blocks)
        self.assertGreater(blocks["client1"]["remaining_seconds"], 0)
        self.assertLessEqual(blocks["client1"]["remaining_seconds"], 60)

    def test_ddos_block_expires_and_is_logged_at_its_deadline(self):
        clock = FakeClock()
        blocklist = TemporaryDeviceBlocklist(clock=clock)
        events = []
        classifier = Mock(
            return_value={
                "status": "blocked",
                "prediction": 1,
                "reason": "Predicted DDoS traffic",
            }
        )
        test_data = (
            pd.DataFrame({"feature": [1.0]}),
            pd.Series([1]),
        )

        with (
            patch.object(demo_api, "_blocklist", blocklist),
            patch.object(demo_api, "_runtime_events", events),
            patch.object(demo_api, "_runtime_event_sequence", 0),
            patch.object(demo_api, "_get_test_data", return_value=test_data),
            patch.object(demo_api, "_ensure_model_uses_current_training_data"),
            patch.object(demo_api, "handle_request", classifier),
        ):
            detected = demo_api._run_security_check("client1", 0)
            self.assertEqual(detected["event_type"], "ddos_detected")
            self.assertEqual(detected["block_status"]["remaining_seconds"], 60)
            self.assertEqual(len(demo_api._security_block_snapshot()), 1)

            clock.advance(59.999)
            self.assertEqual(len(demo_api._security_block_snapshot()), 1)
            clock.advance(0.001)
            self.assertEqual(demo_api._security_block_snapshot(), {})

            unblock_events = [
                event for event in events
                if event["event_type"] == "device_unblocked"
            ]
            self.assertEqual(len(unblock_events), 1)
            self.assertEqual(
                unblock_events[0]["timestamp"],
                detected["block_status"]["unblock_at"],
            )
            self.assertEqual(
                unblock_events[0]["reason"],
                "Automatically unblocked after 60 seconds.",
            )

    def test_blocked_packets_skip_detection_and_reblock_after_expiry(self):
        clock = FakeClock()
        blocklist = TemporaryDeviceBlocklist(clock=clock)
        events = []
        classifier = Mock(
            side_effect=[
                {
                    "status": "blocked",
                    "prediction": 1,
                    "reason": "Predicted DDoS traffic",
                },
                {
                    "status": "blocked",
                    "prediction": 1,
                    "reason": "Predicted DDoS traffic",
                },
            ]
        )
        test_data = (
            pd.DataFrame({"feature": [1.0]}),
            pd.Series([1]),
        )

        with (
            patch.object(demo_api, "_blocklist", blocklist),
            patch.object(demo_api, "_runtime_events", events),
            patch.object(demo_api, "_runtime_event_sequence", 0),
            patch.object(demo_api, "_get_test_data", return_value=test_data),
            patch.object(demo_api, "_ensure_model_uses_current_training_data"),
            patch.object(demo_api, "handle_request", classifier),
        ):
            first = demo_api._run_security_check("client1", 0)
            first_deadline = first["block_status"]["unblock_at"]

            clock.advance(30)
            blocked = demo_api._run_security_check("client1", 0)
            self.assertEqual(blocked["event_type"], "blocked_traffic")
            classifier.assert_called_once()

            clock.advance(30)
            second = demo_api._run_security_check("client1", 0)
            self.assertEqual(second["event_type"], "ddos_detected")
            self.assertNotEqual(second["block_status"]["unblock_at"], first_deadline)
            self.assertEqual(classifier.call_count, 2)


if __name__ == "__main__":
    unittest.main()
