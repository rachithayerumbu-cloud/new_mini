
from flask import Flask, jsonify, send_from_directory
from pathlib import Path
from research_api import research_bp

from security.iot_inference import get_traffic_sample, predict_traffic
from security.detection_logger import (
    get_recent_detections,
    get_detection_statistics
)
from security.model_manager import MODEL_FILE


# --------------------------------------------------
# FLASK CONFIGURATION
# --------------------------------------------------

app = Flask(__name__)
app.register_blueprint(research_bp)
BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"


# --------------------------------------------------
# FRONTEND
# --------------------------------------------------

@app.route("/")
def home():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/<path:filename>")
def frontend_files(filename):
    return send_from_directory(FRONTEND_DIR, filename)


# --------------------------------------------------
# GENERAL SYSTEM STATUS
# --------------------------------------------------

@app.route("/api/status")
def status():
    return jsonify({
        "project": "SentinelFL",
        "status": "running",
        "backend": "Python Flask",
        "modules": {
            "federated_learning": True,
            "energy_aware": True,
            "security": True,
            "iot": True
        }
    })


# --------------------------------------------------
# FEDERATED CLIENTS
# --------------------------------------------------

@app.route("/api/clients")
def clients():

    client_data = [
        {"client": "Client 1", "benign": 90.649, "ddos": 9.351},
        {"client": "Client 2", "benign": 76.3679, "ddos": 23.6321},
        {"client": "Client 3", "benign": 51.8557, "ddos": 48.1443},
        {"client": "Client 4", "benign": 26.4198, "ddos": 73.5802},
        {"client": "Client 5", "benign": 10.6928, "ddos": 89.3072}
    ]

    return jsonify(client_data)


# --------------------------------------------------
# ENERGY METRICS
# --------------------------------------------------

@app.route("/api/energy")
def energy():

    return jsonify({
        "standard_energy": 75.0,
        "energy_aware_energy": 50.7,
        "energy_saved_percent": 32.4,
        "standard_clients": 25,
        "selected_clients": 15
    })


# --------------------------------------------------
# SECURITY CONFIGURATION
# --------------------------------------------------

@app.route("/api/security")
def security():

    return jsonify({
        "defense": "Update Clipping",
        "max_norm": 0.5,
        "status": "Prototype",
        "malicious_update_simulation": True
    })


# --------------------------------------------------
# IOT ML PREDICTION
# --------------------------------------------------

@app.route("/api/iot/predict", methods=["GET"])
def iot_predict():

    try:
        sample = get_traffic_sample()
        result = predict_traffic(sample)

        return jsonify({
            "status": "success",
            "source": "independent_test_dataset_replay",
            "device": "IoT Simulator",
            "features": int(sample.shape[1]),
            **result
        })

    except Exception as e:
        app.logger.exception("IoT prediction failed")

        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


# --------------------------------------------------
# IOT DETECTION HISTORY
# --------------------------------------------------

@app.route("/api/iot/history", methods=["GET"])
def iot_history():

    try:
        limit = int(
            __import__("flask").request.args.get("limit", 20)
        )

        # Limit the requested records
        limit = max(1, min(limit, 100))

        records = get_recent_detections(limit)

        return jsonify({
            "status": "success",
            "count": len(records),
            "records": records
        })

    except Exception as e:
        app.logger.exception("IoT history retrieval failed")

        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


# --------------------------------------------------
# IOT DETECTION STATISTICS
# --------------------------------------------------

@app.route("/api/iot/statistics", methods=["GET"])
def iot_statistics():

    try:
        stats = get_detection_statistics()

        return jsonify({
            "status": "success",
            "statistics": stats
        })

    except Exception as e:
        app.logger.exception("IoT statistics retrieval failed")

        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


# --------------------------------------------------
# IOT ENGINE STATUS
# --------------------------------------------------

@app.route("/api/iot/status", methods=["GET"])
def iot_status():

    try:
        model_available = MODEL_FILE.exists()

        stats = get_detection_statistics()

        return jsonify({
            "status": "success",
            "iot_engine": "online",
            "model": "Random Forest",
            "model_available": model_available,
            "model_path": str(MODEL_FILE),
            "database": "SQLite",
            "detection_database_available": stats is not None,
            "traffic_source": "Dataset replay",
            "live_packet_capture": False
        })

    except Exception as e:
        app.logger.exception("IoT status retrieval failed")

        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


# --------------------------------------------------
# RUN SERVER
# --------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True, port=5000)
