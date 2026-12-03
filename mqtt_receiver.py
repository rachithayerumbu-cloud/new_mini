
import json
import paho.mqtt.client as mqtt
import threading
from datetime import datetime, timezone
from pathlib import Path
from security.request_handler import handle_request
from security.temporary_device_block import TemporaryDeviceBlocklist

BROKER = "localhost"
PORT = 1883
TOPIC = "iot/+/telemetry"
EVENT_LOG = Path("mqtt_security_events.jsonl")
TEMPORARY_BLOCKS = TemporaryDeviceBlocklist()
_EVENT_LOG_LOCK = threading.Lock()


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def write_security_event(event):
    with _EVENT_LOG_LOCK:
        with EVENT_LOG.open("a", encoding="utf-8") as file:
            file.write(json.dumps(event) + "\n")


def expire_temporary_blocks():
    active_blocks, expired_blocks = TEMPORARY_BLOCKS.snapshot()
    for expired_id, block in expired_blocks.items():
        write_security_event(
            {
                "event_type": "device_unblocked",
                "timestamp": block["unblock_at"],
                "device_id": expired_id,
                "status": "allowed",
                "prediction": None,
                "reason": "Automatically unblocked after 60 seconds.",
                "block_started_at": block["blocked_at"],
                "unblock_at": block["unblock_at"],
                "remaining_seconds": 0,
            }
        )
    return active_blocks


def monitor_temporary_blocks(stop_event):
    while not stop_event.wait(0.25):
        expire_temporary_blocks()


def on_connect(client, userdata, flags, reason_code, properties):
    print("Connected to MQTT broker!")
    client.subscribe(TOPIC)



def on_message(client, userdata, message):
    try:
        data = json.loads(message.payload.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        print("Rejected: malformed JSON message")
        return

    if not isinstance(data, dict):
        print("Rejected: message must be a JSON object")
        return

    device_id = data.get("device_id")
    if not isinstance(device_id, str) or not device_id.strip():
        print("Rejected: device_id is missing or invalid")
        return

    active_blocks = expire_temporary_blocks()
    block_status = active_blocks.get(device_id)
    if block_status is not None:
        event = {
            "event_type": "blocked_traffic",
            "timestamp": utc_now(),
            "device_id": device_id,
            "fl_client_id": data.get("fl_client_id"),
            "status": "blocked",
            "prediction": None,
            "reason": "Device temporarily blocked after DDoS detection",
            "actual_label": data.get("dataset_label"),
            "demo_type": data.get("demo_type"),
            "block_started_at": block_status["blocked_at"],
            "unblock_at": block_status["unblock_at"],
            "remaining_seconds": block_status["remaining_seconds"],
        }
        write_security_event(event)
        print(f"Rejected: {event['reason']} ({device_id})")
        print("Dashboard event saved.")
        return

    # Network traffic message: send 37 features to the existing model.
       
    if "traffic_features" in data:
        result = handle_request(
            record=data["traffic_features"],
            source_id=device_id,
        )

        block_status = None
        if (
            result.get("status") == "blocked"
            and result.get("prediction") == 1
        ):
            block_status = TEMPORARY_BLOCKS.block(device_id)

        event = {
            "event_type": (
                "ddos_detected"
                if block_status is not None
                else "benign_allowed"
                if result.get("status") == "allowed"
                and result.get("prediction") == 0
                else "rate_limited"
                if result.get("status") == "limited"
                else "invalid_traffic"
            ),
            "timestamp": utc_now(),
            "device_id": device_id,
            "fl_client_id": data.get("fl_client_id"),
            "status": result["status"],
            "prediction": result["prediction"],
            "reason": result["reason"],
            "actual_label": data.get("dataset_label"),
            "demo_type": data.get("demo_type"),
        }
        if block_status is not None:
            event.update(
                block_started_at=block_status["blocked_at"],
                unblock_at=block_status["unblock_at"],
                remaining_seconds=block_status["remaining_seconds"],
            )
        write_security_event(event)
        if block_status is not None:
            write_security_event(
                {
                    "event_type": "device_blocked",
                    "timestamp": utc_now(),
                    "device_id": device_id,
                    "fl_client_id": data.get("fl_client_id"),
                    "status": "blocked",
                    "prediction": 1,
                    "reason": "Client blocked for 60 seconds.",
                    "block_started_at": block_status["blocked_at"],
                    "unblock_at": block_status["unblock_at"],
                    "remaining_seconds": block_status["remaining_seconds"],
                    "actual_label": data.get("dataset_label"),
                    "demo_type": data.get("demo_type"),
                }
            )

        print(f"\nTraffic received from {device_id}")
        print("Security decision:")
        print(result)
        print("Dashboard event saved.")
        return

    # Existing temperature sensor message validation.
    if "temperature" not in data:
        print("Rejected: temperature is missing")
        return

    temperature = data["temperature"]
    if isinstance(temperature, bool) or not isinstance(
        temperature, (int, float)
    ):
        print("Rejected: temperature must be a number")
        return

    if data.get("status") not in ("normal", "suspicious"):
        print("Rejected: invalid status")
        return

    print("\nIoT message received:")
    print(data)
    print("Telemetry validated. No DDoS prediction made.")


client = mqtt.Client(
    mqtt.CallbackAPIVersion.VERSION2,
    client_id="python_iot_receiver",
)

client.on_connect = on_connect
client.on_message = on_message

def main():
    client.connect(BROKER, PORT, 60)
    stop_monitor = threading.Event()
    expiry_monitor = threading.Thread(
        target=monitor_temporary_blocks,
        args=(stop_monitor,),
        daemon=True,
    )
    expiry_monitor.start()
    print("Waiting for sensor messages...")
    try:
        client.loop_forever()
    finally:
        stop_monitor.set()
        expiry_monitor.join(timeout=1)


if __name__ == "__main__":
    main()
