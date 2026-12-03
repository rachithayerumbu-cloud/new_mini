"""Publish a rapid MQTT burst using one benign independent-test record."""

import argparse
import json
from pathlib import Path

import pandas as pd
import paho.mqtt.client as mqtt


BROKER = "localhost"
PORT = 1883
PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "independent_test.csv"
LABEL_COLUMN = "Label"
MESSAGE_COUNT = 15
DEFAULT_DEVICE_ID = "virtual_device_rate_limit_demo"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Publish 15 normal-feature MQTT messages from one device."
    )
    parser.add_argument(
        "--device-id",
        default=DEFAULT_DEVICE_ID,
        help="Device ID to use for all messages in the burst.",
    )
    args = parser.parse_args()
    if not args.device_id.strip() or any(
        character in args.device_id for character in "/+#"
    ):
        parser.error("--device-id must be one non-empty MQTT topic segment.")
    return args


def load_normal_features():
    frame = pd.read_csv(DATA_FILE)
    if LABEL_COLUMN not in frame.columns:
        raise ValueError(f"{DATA_FILE} does not contain {LABEL_COLUMN!r}.")

    normal_rows = frame.loc[frame[LABEL_COLUMN].eq(0)]
    if normal_rows.empty:
        raise ValueError(f"{DATA_FILE} contains no normal (Label=0) rows.")

    row = normal_rows.iloc[0]
    return {
        column: float(row[column])
        for column in frame.columns
        if column != LABEL_COLUMN
    }


def main():
    args = parse_args()
    features = load_normal_features()
    topic = f"iot/{args.device_id}/telemetry"
    payload = json.dumps({
        "device_id": args.device_id,
        "traffic_features": features,
        "demo_type": "rate_limit_burst",
    })

    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        client_id="iot_rate_limit_burst_publisher",
    )
    client.connect(BROKER, PORT, 60)
    client.loop_start()

    published_count = 0
    try:
        for message_number in range(1, MESSAGE_COUNT + 1):
            client.publish(topic, payload, qos=1).wait_for_publish()
            published_count += 1
            print(
                f"Published message {message_number}/{MESSAGE_COUNT} "
                f"from {args.device_id}"
            )
    finally:
        client.loop_stop()
        client.disconnect()

    print(
        f"Summary: published {published_count}/{MESSAGE_COUNT} messages "
        f"to {topic} (demo_type=rate_limit_burst; dataset_label omitted)."
    )


if __name__ == "__main__":
    main()
