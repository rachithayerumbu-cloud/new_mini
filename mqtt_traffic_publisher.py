
import json
import time

import pandas as pd
import paho.mqtt.client as mqtt

BROKER = "localhost"
PORT = 1883
DATA_FILE = "data/independent_test.csv"
LABEL_COLUMN = "Label"

# Read a small, balanced set of traffic examples.
df = pd.read_csv(DATA_FILE)

normal_rows = df[df[LABEL_COLUMN] == 0].sample(
    n=3, random_state=42
)
ddos_rows = df[df[LABEL_COLUMN] == 1].sample(
    n=3, random_state=42
)

examples = pd.concat([normal_rows, ddos_rows])
examples = examples.sample(frac=1, random_state=42)

client = mqtt.Client(
    mqtt.CallbackAPIVersion.VERSION2,
    client_id="iot_traffic_publisher",
)

client.connect(BROKER, PORT, 60)
client.loop_start()

try:
    for index, (_, row) in enumerate(examples.iterrows(), start=1):
        device_id = f"virtual_device_{index:02d}"
        fl_client_id = f"client{((index - 1) % 5) + 1}"

        # Keep the dataset label separate from model features.
        actual_label = int(row[LABEL_COLUMN])

        features = {
            column: float(row[column])
            for column in df.columns
            if column != LABEL_COLUMN
        }

        message = {
            "device_id": device_id,
            "fl_client_id": fl_client_id,
            "traffic_features": features,
            "dataset_label": actual_label,
            "demo_type": "independent_test_replay",
        }

        topic = f"iot/{device_id}/telemetry"

        client.publish(
            topic,
            json.dumps(message),
            qos=1,
        ).wait_for_publish()

        label_name = "DDoS" if actual_label == 1 else "Normal"
        print(
            f"Sent record {index} from {device_id} "
            f"(reference label: {label_name})"
        )

        time.sleep(1)

finally:
    client.loop_stop()
    client.disconnect()

print("Traffic simulation finished.")
