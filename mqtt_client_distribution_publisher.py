"""Publish a repeatable, labelled client-distribution MQTT demonstration."""

import json
import time
from pathlib import Path

import pandas as pd
import paho.mqtt.client as mqtt


BROKER = "localhost"
PORT = 1883
CLIENT_DIR = Path("CLIENT_DATA")
LABEL_COLUMN = "Label"
SAMPLE_SEED = 42


client = mqtt.Client(
    mqtt.CallbackAPIVersion.VERSION2,
    client_id="iot_client_distribution_publisher",
)
client.connect(BROKER, PORT, 60)
client.loop_start()

try:
    for client_number in range(1, 6):
        source_file = CLIENT_DIR / f"iot_client_{client_number}.csv"
        frame = pd.read_csv(source_file)
        examples = frame.sample(n=2, random_state=SAMPLE_SEED + client_number)
        device_id = f"virtual_device_{client_number:02d}"
        fl_client_id = f"client{client_number}"

        for record_number, (_, row) in enumerate(examples.iterrows(), start=1):
            actual_label = int(row[LABEL_COLUMN])
            features = {
                column: float(row[column])
                for column in frame.columns
                if column != LABEL_COLUMN
            }
            message = {
                "device_id": device_id,
                "fl_client_id": fl_client_id,
                "traffic_features": features,
                "dataset_label": actual_label,
                "demo_type": "client_distribution",
            }
            topic = f"iot/{device_id}/telemetry"
            client.publish(topic, json.dumps(message), qos=1).wait_for_publish()
            label_name = "DDoS" if actual_label == 1 else "Normal"
            print(
                f"Sent client-distribution record {record_number} from "
                f"{device_id} ({fl_client_id}, reference label: {label_name})"
            )
            time.sleep(1)
finally:
    client.loop_stop()
    client.disconnect()

print("Client-distribution simulation finished.")
