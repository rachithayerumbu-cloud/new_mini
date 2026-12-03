# Security-Aware and Energy-Efficient Federated Learning for IoT Intrusion Detection

## Project overview

This project is a research prototype for detecting network traffic associated
with BENIGN/Normal activity or DDoS attacks. It combines:

- Five simulated IoT clients with intentionally different class distributions.
- Federated learning experiments comparing standard and energy-aware client
  participation.
- A held-out independent test set and preprocessing/data-leakage checks.
- Security demonstrations for federated model updates and incoming IoT
  requests.
- Optional MQTT traffic simulation and a Streamlit dashboard for saved
  experiment results.

The binary label mapping used by the training data is **0 = BENIGN/Normal** and
**1 = DDoS**. Energy values are illustrative simulation units, not measurements
from physical batteries or devices.

## Project layout

```text
miniproject/
├── CLIENT_DATA/                 # Five client training CSV files
├── MERGED_CSV/                  # Original per-client/source CSV files
├── data/                        # Prepared data, training pool, and test set
├── ddos_live_demo/              # Existing HTML/CSS/JavaScript demo frontend
├── security/                    # Update defense, request validation, and tests
├── results/                     # Dataset distribution charts
├── week3_energy_comparison/     # Federated comparison CSV outputs
├── week4_results/               # Comparison report and presentation graphs
├── federated_learning.py        # Main federated-learning experiments
├── energy_config.py             # Simulated energy budgets and costs
├── energy_simulator.py          # Energy accounting utilities/demo
├── energy_aware_selection.py    # Energy-aware client selection/demo
├── compare_results.py           # Week 4 result summary/report
├── visualize_results.py         # Week 4 comparison graphs
├── dashboard.py                 # Streamlit dashboard
├── demo_api.py                  # Same-origin HTTP bridge for the live frontend
├── mqtt_receiver.py             # Optional MQTT telemetry receiver
├── mqtt_*_publisher.py          # Optional MQTT demo publishers
├── requirements.txt             # Core Python dependencies
└── README.md                    # Original project notes
```

## Requirements and setup

Use Python 3.10 or later. In PowerShell, run these commands from the project
folder:

```powershell
cd "C:\Users\RACHITHA\OneDrive\Desktop\miniproject"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, you can invoke the environment's
Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The main dependencies are NumPy, pandas, scikit-learn, Matplotlib, Streamlit,
and Paho MQTT for the optional MQTT receiver/publishers.

## Run the Streamlit dashboard and live frontend

The HTML frontend and Streamlit dashboard are separate user interfaces. Start
them in two PowerShell terminals from the project root.

Terminal 1 starts the existing Streamlit research dashboard:

```powershell
streamlit run dashboard.py
```

Terminal 2 serves the existing HTML/CSS/JavaScript frontend and its local API:

```powershell
python demo_api.py
```

Open `http://127.0.0.1:5050/` for the live frontend and the Streamlit URL
printed in Terminal 1 (normally `http://localhost:8501/`) for the Streamlit
dashboard. Stop either service with **Ctrl+C** in its terminal.

The frontend and API are served from the same origin, so browser CORS
configuration is not needed. `demo_api.py` is a thin HTTP adapter that calls
the project's existing data loaders, request handler, rate limiter, temporary
device blocklist, and federated-learning command; it does not reimplement the
models. The Streamlit app remains available as a separate UI rather than
exposing a custom REST API.

The live frontend polls every three seconds while idle, once per second while
a device is blocked, and every quarter-second while the live simulation is
running. The backend briefly yields at real training, aggregation, inference,
and round events so the UI and controls can observe the work. Client counts
and label proportions come from project CSVs; current energy values come from
the active simulation and reset to configured initial budgets. Saved
comparison metrics and security decisions come from backend results.
“Check
BENIGN record”, “Launch attack”, and “Launch botnet attack” replay labelled
rows from the independent test set through the existing Python request
security pipeline; they do not generate or capture real network traffic.
“Test rate limiter” sends repeated BENIGN-labelled records through the
project's rate limiter. “Run FedAvg comparison” invokes the existing trainer
for five rounds and saves a new, non-overwriting result folder under
`demo_runs/`. Results and status are refreshed after the run.

“Start Simulation” runs the existing energy-aware FedAvg trainer for five
rounds in a background worker. It publishes actual initialization, client
selection, local epoch, FedAvg aggregation, test inference, and energy-update
events to the frontend. Pause and resume wait at backend event boundaries;
“Next Round” advances one complete round while paused. Reset cancels at the
next safe event boundary and restores each configured starting energy balance.
A comparison and live simulation cannot run at the same time.

Training and communication costs use the existing per-client configuration.
Inference cost is estimated deterministically as
`training_cost * inference_records / client_training_records`; selected
clients split the held-out test records, and the federated global model
classifies every record exactly once per round. Selection reserves energy for
training, communication, the projected inference workload, and the configured
minimum reserve. Energy is represented as a percentage of client capacity,
not measured hardware battery energy. The energy-aware selector determines
training participants; temporary network blocks are not currently an
additional federated-selection rule.

After each successful aggregation, the live request handler receives a
snapshot of the actual FedAvg global model and the training-fitted scaler.
Subsequent traffic checks use that model until the API process restarts or the
training data changes. Before the first successful aggregation, requests use
the centralized Random Forest. The held-out test predictions produced during
simulation remain offline evaluation and do not issue device-blocking actions.

The network topology animates only backend request events and actual FedAvg
round events. BENIGN request replays travel to the server; model-predicted
DDoS replays stop at the detection layer and activate a backend-managed
60-second block. The displayed deadline comes from the backend UTC timestamp,
so refreshing the page does not restart the block. When the deadline expires,
the backend records an automatic-unblock event and allows later traffic to be
classified again. Purple model-update paths show only clients selected by the
energy-aware policy; an accepted global update is then made available to the
live IDS. FedAvg held-out predictions remain offline evaluation samples, not
physical packets.

The Streamlit dashboard reads saved results from `week3_energy_comparison/`
and `week4_results/` and can show MQTT security events when the event log is
present.

## Rebuild the datasets

This step is optional when the prepared files in `data/` and `CLIENT_DATA/`
already exist. The scripts below use the 20 CSV files in `MERGED_CSV/` and
write generated data files into `data/` and `CLIENT_DATA/`. Back up existing
generated files first if you need to keep them.

```powershell
python create_independent_test.py
python distribute_iot_clients.py
```

`create_independent_test.py` combines and deduplicates the source records,
maps labels to binary values, then makes a stratified training/test split.
`distribute_iot_clients.py` divides the training pool among five clients with
different BENIGN/DDoS proportions.

The following checks and report commands are available:

```powershell
python validate_clients.py
python check_data_leakage.py
python verify_preprocessing.py
python generate_dataset_report.py
```

Preprocessing fits the feature scaler on training/client data only; the
independent test set is transformed with that scaler and is not used to fit it.

## Federated-learning experiments

Run commands from the project root.

### Standard FedAvg

```powershell
python federated_learning.py
```

Trains using standard all-client participation.

### Energy-aware FedAvg

```powershell
python federated_learning.py --energy-aware --energy-log energy_federated_rounds_run2.csv
```

Selects eligible clients according to the simulated energy budgets in
`energy_config.py` and saves a participation/energy log. Choose a new
`--energy-log` filename for each run; the program does not overwrite an
existing log.

### Compare standard and energy-aware policies

```powershell
python federated_learning.py --compare-energy --results-dir week3_energy_comparison_run2
python compare_results.py --week3-results week3_energy_comparison_run2 --results-dir week4_results_run2
python visualize_results.py --week3-results week3_energy_comparison_run2 --results-dir week4_results_run2
```

The first command creates matched standard-versus-energy-aware experiment
CSVs. The next command adds a centralized baseline comparison and report; the
last creates graphs. These commands use new output directories because the
project refuses to overwrite existing result directories. The dashboard uses
the default `week3_energy_comparison/` and `week4_results/` directories, not
the `run2` folders.

### Optional federated experiments

Label-poisoning experiment:

```powershell
python federated_learning.py --poisoning-experiment --poisoning-results poisoning_round_results_run2.csv
```

Multi-seed evaluation:

```powershell
python federated_learning.py --multi-seed-evaluation --multi-seed-results multi_seed_results_run2.csv
```

These are simulations. The poisoning experiment flips a selected share of one
client's labels to compare clean and defended training; it does not attack a
real device or network.

## Energy demonstrations

These scripts demonstrate energy accounting and client selection without
requiring a separate service:

```powershell
python energy_simulator.py
python energy_aware_selection.py
```

The configured simulated energy cost combines estimated local-training and
communication costs. The selection policy also retains a configured minimum
energy reserve and limits the number of participating clients per round.

## Security components

The `security/` package contains:

- **Federated update defense** (`security/defense.py`): validates and clips
  model updates and assesses unusual updates.
- **Request filtering** (`security/request_filter.py`): validates feature
  records and classifies traffic using a centralized Random Forest model.
- **Request handling and rate limiting**
  (`security/request_handler.py`, `security/rate_limiter.py`): validates
  requests, applies predictions, and limits requests per source.
- **Temporary device blocking**
  (`security/temporary_device_block.py`): tracks temporary blocks used by the
  frontend request-security API and MQTT receiver after DDoS predictions.
  Blocks retain a UTC start/deadline, cannot be extended by duplicate active
  detections, and expire after 60 seconds. The API records expiry when polled;
  the MQTT receiver has a background expiry monitor that records unblocking
  even when no further traffic arrives.
- **Tests** (`security/test_*.py`): focused checks for these components.

Run the focused automated tests with Python's built-in unittest runner:

```powershell
python -m unittest -v test_demo_api security.test_temporary_device_block test_live_simulation
```

## Optional MQTT demonstration

The MQTT scripts publish test telemetry to a broker at `localhost:1883`.
They require a separately installed and running MQTT broker (for example,
Mosquitto). The Python MQTT client is included in `requirements.txt`.

Start the broker first. In one terminal, start the receiver:

```powershell
python mqtt_receiver.py
```

In another terminal, publish test traffic:

```powershell
python mqtt_traffic_publisher.py
```

Other publishers in the repository demonstrate client distributions and
bursts. Check a script's options with `python <script-name> --help` where
supported. The receiver writes decisions to `mqtt_security_events.jsonl`.

## Outputs

- `week3_energy_comparison/`: participation, round metrics, and comparison
  summary for federated experiments.
- `week4_results/`: comparison report and `presentation_graphs/`.
- `energy_federated_rounds*.csv`: per-round client participation and simulated
  energy usage.
- `poisoning_round_results*.csv` and `multi_seed_results*.csv`: optional
  experiment outputs.
- `results/`: existing dataset distribution charts.
- `mqtt_security_events.jsonl`: optional MQTT request decisions.

Most experiment commands reject existing output paths instead of replacing
them. Use a new filename or directory for each run.

## Notes and limitations

- The five IoT clients and their energy budgets are simulations.
- The federated trainer uses scikit-learn's `SGDClassifier`; it is not a
  neural-network trainer.
- The independent test set is held out from scaler fitting and client training.
- `app.py` is a separate Flask entry point, but it imports modules that are not
  present in this project snapshot. Use `dashboard.py` for the supported
  dashboard workflow.
- MQTT execution requires a broker; it is not started by the Python scripts.

