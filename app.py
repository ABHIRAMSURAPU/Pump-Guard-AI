import csv
import io
import json
import logging
import os
import re
import sqlite3
import threading
import uuid
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

try:
    from flask_cors import CORS
except Exception:
    CORS = None


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_PATH = BASE_DIR / "models" / "pump_fault_model.joblib"
SETTINGS_PATH = DATA_DIR / "settings.json"
PROFILE_PATH = DATA_DIR / "profile.json"
HISTORY_PATH = DATA_DIR / "sensor_history.jsonl"
DB_PATH = DATA_DIR / "pumpguard.db"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"
LOG_DIR = BASE_DIR / "logs"

DATA_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

app = Flask(__name__, template_folder="templates")
app.secret_key = os.environ.get("PUMPGUARD_SECRET_KEY", "pumpguard-demo-session-key")
app.config["JSON_SORT_KEYS"] = False

if CORS:
    CORS(app, resources={r"/api/*": {"origins": "*"}})

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "app.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("pumpguard")

FAILURE_LABELS = {
    0: "NORMAL",
    1: "BEARING WEAR",
    2: "WINDING INSULATION DEGRADATION",
    3: "IMPELLER DAMAGE / CAVITATION",
    4: "MULTI-FAULT",
}

TRAINING_FEATURES = [
    "unit_id",
    "cycle",
    "Timestamp",
    "Phase1_Voltage",
    "Phase2_Voltage",
    "Phase3_Voltage",
    "Phase1_Current",
    "Phase2_Current",
    "Phase3_Current",
    "Active_Power",
    "Reactive_Power",
    "Power_Factor",
    "Frequency",
    "Stator_Temperature",
    "Bearing_Temperature",
    "Ambient_Temperature",
    "Inlet_Pressure",
    "Outlet_Pressure",
    "Flow_Rate",
    "Vibration_X",
    "Vibration_Y",
    "Vibration_Z",
    "Motor_Speed",
    "Torque",
    "Insulation_Resistance",
    "Oil_Level",
    "Current_Unbalance",
    "THD_Current",
    "Bearing_FFT_Harmonics",
]

# The checked-in split files are the authoritative training inputs in this
# checkout. Their feature order is also the live inference contract.
SPLIT_FEATURES = [
    "Phase1_Current",
    "Stator_Temperature",
    "Motor_Speed",
    "Vibration_X",
    "Vibration_Y",
    "Vibration_Z",
]

DEFAULT_SETTINGS = {
    "pump_size": "MEDIUM",
    "temperature_warning": 60,
    "temperature_critical": 75,
    "current_warning": 25,
    "current_critical": 35,
    "vibration_warning": 10,
    "vibration_critical": 15,
    "rpm_warning": 100,
    "offline_seconds": 20,
    "refresh_interval": 3000,
    "dark_mode": True,
    "machine_id": "PUMP-001",
    "rpm_critical": 25,
    "pump_control_mode": "ESP32_POLLING",
    "auto_turn_off": False,
    "relay_endpoint": "",
    "data_retention": 500,
}

PUMP_SIZE_PROFILES = {
    # Suggested starting points; tune against the installed pump and sensor.
    "MINI_9V": {"temperature_warning": 45, "temperature_critical": 55, "current_warning": 1.0, "current_critical": 1.5, "vibration_warning": 2.0, "vibration_critical": 4.0, "rpm_warning": 100, "rpm_critical": 25},
    "MEDIUM": {"temperature_warning": 60, "temperature_critical": 75, "current_warning": 5.0, "current_critical": 8.0, "vibration_warning": 4.0, "vibration_critical": 8.0, "rpm_warning": 100, "rpm_critical": 25},
    "LARGE": {"temperature_warning": 70, "temperature_critical": 85, "current_warning": 15.0, "current_critical": 25.0, "vibration_warning": 7.0, "vibration_critical": 12.0, "rpm_warning": 100, "rpm_critical": 25},
}

DEFAULT_PROFILE = {
    "name": "PumpGuard Admin",
    "username": "admin",
    "role": "Admin",
    "email": "admin@pumpguard.local",
    "status": "Online",
    "last_login": None,
}

FEATURE_DEFAULTS = {
    "unit_id": 1,
    "cycle": 1,
    "Timestamp": 0,
    "Phase1_Voltage": 230.0,
    "Phase2_Voltage": 230.0,
    "Phase3_Voltage": 230.0,
    "Active_Power": 0.0,
    "Reactive_Power": 0.0,
    "Power_Factor": 0.90,
    "Frequency": 50.0,
    "Ambient_Temperature": 25.0,
    "Inlet_Pressure": 0.0,
    "Outlet_Pressure": 0.0,
    "Flow_Rate": 0.0,
    "Torque": 0.0,
    "Insulation_Resistance": 100.0,
    "Oil_Level": 100.0,
    "Current_Unbalance": 0.0,
    "THD_Current": 0.0,
    "Failure_Code": 0,
}

state_lock = threading.RLock()
history = deque(maxlen=500)
alerts = deque(maxlen=300)
activity_log = deque(maxlen=500)
machines = {
    "PUMP-001": {
        "machine_id": "PUMP-001",
        "name": "Main Pump",
        "status": "WAITING",
        "connection": "DISCONNECTED",
        "last_update": None,
    }
}
latest_sensor = {
    "machine_id": "PUMP-001",
    "temperature": None,
    "current": None,
    "rpm": None,
    "vibration_x": None,
    "vibration_y": None,
    "vibration_z": None,
    "vibration_magnitude": None,
    "hall_pulses": None,
    "mpu_ok": False,
    "temperature_ok": False,
    "current_ok": False,
    "rpm_ok": False,
    "pump_running": False,
    "relay_state": False,
    "emergency_stop": False,
    "machine_state": "STOPPED",
    "timestamp": None,
    "last_seen": None,
    "source": None,
    "pump_status": "WAITING",
    "prediction": None,
    "health": {"score": None, "status": "WAITING", "contributors": []},
}
last_alert_times = {}
recording_enabled = False
pump_control = {
    "machine_id": "PUMP-001",
    "pump_command": None,
    "command_id": None,
    "delivered_command_id": None,
    "delivered_at": None,
    "pump_state": "STOPPED",
    "last_command": None,
    "command_timestamp": None,
    "control_mode": "ESP32_POLLING",
    "emergency_stop": False,
    "alarm_silenced": False,
}
training_lock = threading.Lock()
training_status = {"status": "IDLE", "message": "Model trainer ready", "started_at": None, "finished_at": None}

model = None
model_error = None
model_features = []
model_classes = []
model_metrics = {}
startup_lock = threading.Lock()
startup_complete = False


def utc_now():
    return datetime.now().isoformat(timespec="seconds")


def load_json(path, default):
    if not path.exists():
        return default.copy()
    try:
        with path.open("r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        merged = default.copy()
        merged.update(loaded)
        return merged
    except Exception:
        logger.exception("Could not read %s", path)
        return default.copy()


def save_json(path, data):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def public_settings():
    result = settings.copy()
    result["pump_profiles"] = PUMP_SIZE_PROFILES
    return result


settings = load_json(SETTINGS_PATH, DEFAULT_SETTINGS)
if any(float(settings[f"{name}_warning"]) >= float(settings[f"{name}_critical"]) for name in ("temperature", "current", "vibration", "rpm")):
    # Repair legacy/inconsistent settings using the selected preset, so the
    # dashboard starts with usable, ordered warning and critical thresholds.
    settings.update(PUMP_SIZE_PROFILES.get(settings.get("pump_size", "MEDIUM"), PUMP_SIZE_PROFILES["MEDIUM"]))
    save_json(SETTINGS_PATH, settings)
LEGACY_EMAIL_SETTINGS = {
    "email_alerts", "email_recipient", "email_sender", "smtp_host",
    "smtp_port", "smtp_username", "smtp_password",
}
if LEGACY_EMAIL_SETTINGS.intersection(settings):
    for legacy_key in LEGACY_EMAIL_SETTINGS:
        settings.pop(legacy_key, None)
    save_json(SETTINGS_PATH, settings)
# The physical controller is ESP32 -> GPIO26 relay -> pump.
# Migrate any older simulation setting automatically.
if str(settings.get("pump_control_mode", "")).upper() in {"SIMULATION", "", "RELAY_ENDPOINT"}:
    settings["pump_control_mode"] = "ESP32_POLLING"
    save_json(SETTINGS_PATH, settings)

profile = load_json(PROFILE_PATH, DEFAULT_PROFILE)
model_metrics = load_json(METRICS_PATH, {})


def get_db():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def init_database():
    conn = get_db()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS sensor_readings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            machine_id TEXT,
            temperature REAL,
            current REAL,
            rpm REAL,
            vibration_x REAL,
            vibration_y REAL,
            vibration_z REAL,
            vibration_magnitude REAL,
            hall_pulses INTEGER,
            mpu_ok INTEGER,
            health_score INTEGER,
            health_status TEXT,
            pump_status TEXT,
            source TEXT,
            acs_adc INTEGER,
            acs_voltage REAL,
            gyro_x REAL,
            gyro_y REAL,
            gyro_z REAL,
            fault INTEGER
        );
        CREATE TABLE IF NOT EXISTS alerts (
            id TEXT PRIMARY KEY,
            timestamp TEXT,
            machine_id TEXT,
            severity TEXT,
            type TEXT,
            sensor TEXT,
            message TEXT,
            value TEXT,
            status TEXT,
            acknowledged INTEGER DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS activity (
            id TEXT PRIMARY KEY,
            timestamp TEXT,
            type TEXT,
            message TEXT,
            metadata TEXT
        );
        CREATE TABLE IF NOT EXISTS training_history (
            id TEXT PRIMARY KEY,
            timestamp TEXT,
            algorithm TEXT,
            dataset_size INTEGER,
            accuracy REAL,
            precision REAL,
            recall REAL,
            f1 REAL,
            status TEXT,
            metrics TEXT
        );
        CREATE TABLE IF NOT EXISTS pump_commands (
            id TEXT PRIMARY KEY,
            timestamp TEXT,
            machine_id TEXT,
            action TEXT,
            mode TEXT,
            state TEXT,
            note TEXT
        );
        CREATE TABLE IF NOT EXISTS labeled_samples (
            id TEXT PRIMARY KEY,
            timestamp TEXT,
            label INTEGER,
            sample TEXT
        );
        """
    )
    conn.commit()
    conn.close()
    migrate_database()


def ensure_column(conn, table, column, definition):
    columns = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in columns:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def migrate_database():
    try:
        conn = get_db()
        for column, definition in {
            "sensor": "TEXT",
            "status": "TEXT DEFAULT 'OPEN'",
            "acknowledged": "INTEGER DEFAULT 0",
        }.items():
            ensure_column(conn, "alerts", column, definition)
        for column, definition in {
            "health_score": "INTEGER",
            "health_status": "TEXT",
            "pump_status": "TEXT",
            "source": "TEXT",
            "acs_adc": "INTEGER",
            "acs_voltage": "REAL",
            "gyro_x": "REAL",
            "gyro_y": "REAL",
            "gyro_z": "REAL",
            "fault": "INTEGER DEFAULT 0",
        }.items():
            ensure_column(conn, "sensor_readings", column, definition)
        conn.commit()
        conn.close()
    except Exception:
        logger.exception("Database migration failed")


def log_activity(event_type, message, metadata=None):
    entry = {
        "id": str(uuid.uuid4()),
        "timestamp": utc_now(),
        "type": event_type,
        "message": message,
        "metadata": metadata or {},
    }
    activity_log.appendleft(entry)
    try:
        conn = get_db()
        conn.execute(
            "INSERT INTO activity (id, timestamp, type, message, metadata) VALUES (?, ?, ?, ?, ?)",
            (entry["id"], entry["timestamp"], entry["type"], entry["message"], json.dumps(entry["metadata"])),
        )
        conn.commit()
        conn.close()
    except Exception:
        logger.exception("Could not store activity")
    return entry


def load_recent_history():
    if not HISTORY_PATH.exists():
        return
    try:
        lines = HISTORY_PATH.read_text(encoding="utf-8").splitlines()[-500:]
        with state_lock:
            for line in lines:
                if line.strip():
                    item = json.loads(line)
                    history.append(item)
                    update_machine_from_reading(item)
    except Exception:
        logger.exception("Could not load sensor history")


def load_recent_alerts():
    try:
        conn = get_db()
        rows = conn.execute("SELECT * FROM alerts WHERE status != 'DELETED' ORDER BY timestamp DESC LIMIT 300").fetchall()
        conn.close()
        with state_lock:
            for row in reversed(rows):
                alert = dict(row)
                alert["acknowledged"] = bool(alert.get("acknowledged"))
                alert["value"] = alert.get("value")
                alerts.appendleft(alert)
    except Exception:
        logger.exception("Could not load saved alerts")


def load_model():
    global model, model_error, model_features, model_classes
    try:
        if not MODEL_PATH.exists():
            model_error = f"Model not found: {MODEL_PATH}"
            logger.warning(model_error)
            return
        candidate = joblib.load(MODEL_PATH)
        model_features = list(getattr(candidate, "feature_names_in_", []))
        if not model_features and hasattr(candidate, "n_features_in_"):
            feature_count = int(candidate.n_features_in_)
            if feature_count != len(SPLIT_FEATURES):
                raise ValueError(f"Model has {feature_count} features and no feature names; expected {len(SPLIT_FEATURES)}")
            model_features = SPLIT_FEATURES.copy()
        if model_features != SPLIT_FEATURES:
            raise ValueError(f"Model feature schema does not match current dataset: expected {SPLIT_FEATURES}, got {model_features}")
        validate_model(candidate, model_features)
        model = candidate
        model_classes = [int(c) for c in getattr(model, "classes_", []) if str(c).lstrip("-").isdigit()]
        model_error = None
        logger.info("ML model loaded with %s features", len(model_features) or "unknown")
    except Exception as exc:
        model = None
        model_error = str(exc)
        logger.exception("ML model unavailable")


def alias(payload, names, default=None):
    for name in names:
        if name in payload:
            return payload[name]
    return default


def safe_float(value, field, required=False, default=None, allow_negative=True):
    if value is None or value == "":
        if required:
            raise ValueError(f"{field} is required")
        return default
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric") from exc
    if not np.isfinite(number):
        raise ValueError(f"{field} must be finite")
    if number < 0 and not allow_negative:
        raise ValueError(f"{field} must not be negative")
    return number


def safe_int(value, default=None):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def safe_bool(value, default=True):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "ok", "connected"}
    return bool(value)


def pump_is_running(sensor):
    """Use positive run/relay feedback before falling back to shaft RPM."""
    # RPM can briefly be zero while the pump starts or when the Hall sensor
    # misses pulses. Explicit ESP32 ON feedback should keep ML scoring active.
    if sensor.get("pump_running") is True or sensor.get("relay_state") is True:
        return True
    rpm = sensor.get("rpm")
    if rpm is not None:
        return float(rpm) > 0
    if sensor.get("pump_running") is not None:
        return bool(sensor.get("pump_running"))
    if sensor.get("relay_state") is not None:
        return bool(sensor.get("relay_state"))
    return False


def pump_actuator_on(sensor):
    return sensor.get("pump_running") is True or sensor.get("relay_state") is True


def high_stress_active(sensor, health=None):
    health = health or sensor.get("health") or {}
    prediction = sensor.get("prediction") or {}
    ml_critical = (
        pump_is_running(sensor)
        and prediction.get("failure_code") in {2, 3, 4}
        and float(prediction.get("confidence") or 0.0) >= 0.8
    )
    return (
        health.get("status") in {"POOR", "CRITICAL", "FAULT"}
        or ml_critical
        or (sensor.get("temperature") is not None and float(sensor["temperature"]) >= float(settings["temperature_critical"]))
        or (sensor.get("current") is not None and float(sensor["current"]) >= float(settings["current_critical"]))
        or (sensor.get("vibration_magnitude") is not None and float(sensor["vibration_magnitude"]) >= float(settings["vibration_critical"]))
        or safe_bool(sensor.get("fault"), False)
    )


def validate_probabilities(probabilities, expected_classes=None):
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 2 or values.shape[0] < 1:
        raise ValueError("predict_proba returned an invalid output shape")
    if expected_classes is not None and values.shape[1] != len(expected_classes):
        raise ValueError("predict_proba class count does not match model.classes_")
    if not np.isfinite(values).all():
        raise ValueError("predict_proba returned non-finite values")
    if np.any(values < 0) or np.any(values > 1):
        raise ValueError("predict_proba returned values outside [0, 1]")
    if not np.allclose(values.sum(axis=1), 1.0, atol=1e-6, rtol=0):
        raise ValueError("predict_proba rows do not sum to 1")
    return values


def validate_model(candidate, features):
    if candidate is None or not callable(getattr(candidate, "predict", None)):
        raise ValueError("Loaded model does not provide predict()")
    if not callable(getattr(candidate, "predict_proba", None)):
        raise ValueError("Loaded model does not provide predict_proba()")
    classes = list(getattr(candidate, "classes_", []))
    try:
        normalized_classes = {int(value) for value in classes}
    except (TypeError, ValueError) as exc:
        raise ValueError("Loaded model has invalid failure classes") from exc
    if normalized_classes != set(FAILURE_LABELS):
        raise ValueError(f"Model classes must exactly match supported failure codes {sorted(FAILURE_LABELS)}")
    sample = pd.DataFrame([{feature: 0.0 for feature in features}], columns=features)
    predicted = candidate.predict(sample)
    if len(predicted) != 1:
        raise ValueError("predict() returned an invalid output shape")
    validate_probabilities(candidate.predict_proba(sample), candidate.classes_)


def parse_sensor_request():
    payload = request.get_json(silent=True)
    if isinstance(payload, dict):
        return payload

    if request.form:
        if len(request.form) == 1:
            only_key = next(iter(request.form.keys()))
            if only_key.strip().startswith("{"):
                try:
                    return json.loads(only_key.replace("\\_", "_"))
                except json.JSONDecodeError:
                    pass
        return dict(request.form)

    raw = request.get_data(as_text=True) or ""
    raw = raw.strip()
    if not raw:
        raise ValueError("JSON body is required")
    try:
        return json.loads(raw.replace("\\_", "_"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON body: {exc.msg}") from exc


def normalize_sensor_payload(payload):
    temperature_raw = alias(payload, ["temperature", "temp", "Temperature"])
    temperature = safe_float(temperature_raw, "temperature", required=False)
    humidity_raw = alias(payload, ["humidity", "relative_humidity", "Humidity"])
    humidity = safe_float(humidity_raw, "humidity", required=False)
    humidity_ok = (
        humidity is not None
        and 0.0 <= humidity <= 100.0
        and safe_bool(payload.get("humidity_ok"), True)
    )
    if not humidity_ok:
        humidity = None
    temperature_error = None
    if temperature_raw is None or temperature_raw == "":
        temperature_error = "ESP32 packet did not include a temperature reading. Check the DHT sensor wiring, power, and data pin."
    # Reject impossible sensor values instead of treating them as real readings.
    if temperature is not None and (temperature <= -126.0 or temperature > 125.0):
        temperature_error = f"DHT sensor returned an invalid reading ({temperature:g} °C). Check sensor power, data wiring, and GPIO pin."
        temperature = None
    current = safe_float(alias(payload, ["current", "Current", "amps", "phase1_current"]), "current", required=False, default=None)
    rpm = safe_float(alias(payload, ["rpm", "RPM", "motor_speed", "Motor_Speed"]), "rpm", required=False, default=None, allow_negative=False)
    vx = safe_float(alias(payload, ["vibration_x", "Vibration_X", "accel_x", "x"]), "vibration_x")
    vy = safe_float(alias(payload, ["vibration_y", "Vibration_Y", "accel_y", "y"]), "vibration_y")
    vz = safe_float(alias(payload, ["vibration_z", "Vibration_Z", "accel_z", "z"]), "vibration_z")
    magnitude_value = alias(payload, ["vibration_magnitude", "vibration", "Vibration_Magnitude", "magnitude"])
    vibration_rms = None
    if None not in (vx, vy, vz):
        # Recent median estimates stationary gravity despite sensor orientation.
        # RMS residuals put live axes in the model's vibration feature range.
        recent = []
        for row in list(history)[-20:]:
            axes = [row.get("vibration_x"), row.get("vibration_y"), row.get("vibration_z")]
            if None not in axes:
                recent.append([float(value) for value in axes])
        samples = np.asarray(recent + [[vx, vy, vz]], dtype=float)
        if len(samples) >= 3:
            gravity = np.median(samples, axis=0)
        else:
            direction = np.mean(samples, axis=0)
            direction_norm = float(np.linalg.norm(direction))
            gravity = direction * (9.80665 / direction_norm) if direction_norm > 1e-6 else np.array([0.0, 0.0, 9.80665])
        residuals = samples - gravity
        vibration_rms = np.sqrt(np.mean(np.square(residuals), axis=0))
        magnitude = float(np.linalg.norm(vibration_rms))
    elif magnitude_value is not None:
        magnitude = safe_float(magnitude_value, "vibration_magnitude", allow_negative=False)
    else:
        magnitude = None

    machine_id = str(alias(payload, ["machine_id", "machine", "device_id"], settings.get("machine_id", "PUMP-001"))).strip() or "PUMP-001"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", machine_id):
        raise ValueError("machine_id contains unsupported characters")
    normalized = {
        "id": str(uuid.uuid4()),
        "timestamp": utc_now(),
        "last_seen": utc_now(),
        "machine_id": machine_id,
        "temperature": round(temperature, 4) if temperature is not None else None,
        "temperature_error": temperature_error,
        "humidity": round(humidity, 4) if humidity is not None else None,
        "humidity_ok": humidity_ok,
        "current": round(current, 4) if current is not None else None,
        "rpm": round(rpm, 4) if rpm is not None else None,
        "vibration_x": round(vx, 6) if vx is not None else None,
        "vibration_y": round(vy, 6) if vy is not None else None,
        "vibration_z": round(vz, 6) if vz is not None else None,
        "vibration_magnitude": round(magnitude, 6) if magnitude is not None else None,
        "vibration_rms_x": round(float(vibration_rms[0]), 6) if vibration_rms is not None else None,
        "vibration_rms_y": round(float(vibration_rms[1]), 6) if vibration_rms is not None else None,
        "vibration_rms_z": round(float(vibration_rms[2]), 6) if vibration_rms is not None else None,
        "hall_pulses": safe_int(alias(payload, ["hall_pulses", "pulses"], 0)),
        "mpu_ok": safe_bool(alias(payload, ["mpu_ok", "mpu6050_ok", "mpu_connected", "sensor_mpu_ok"], True)),
        "temperature_ok": temperature is not None and safe_bool(payload.get("temperature_ok"), True),
        "current_ok": current is not None and safe_bool(payload.get("current_ok"), True),
        "rpm_ok": rpm is not None,
        "pump_running": safe_bool(alias(payload, ["pump_running", "pump_on", "motor_running"], None), None),
        "relay_state": safe_bool(alias(payload, ["relay_state", "relay_on", "relay"], None), None),
        "machine_state": str(alias(payload, ["machine_state", "status"], "") or "").upper(),
        "source": str(alias(payload, ["source"], "ESP32")),
        "fault": safe_bool(alias(payload, ["fault", "emergency_stop"], False), False),
    }
    fault_reason = alias(payload, ["fault_reason", "fault_message"])
    if fault_reason not in (None, "", "NONE"):
        normalized["fault_reason"] = str(fault_reason)
    # Retain defined ESP32 diagnostics in the API/history payload, validating
    # them as finite numbers instead of silently dropping submitted telemetry.
    for field in ("acs_adc", "acs_voltage", "gyro_x", "gyro_y", "gyro_z"):
        value = safe_float(payload.get(field), field)
        if value is not None:
            normalized[field] = value
    return normalized


def build_model_features(sensor):
    now = datetime.now()
    mapped = FEATURE_DEFAULTS.copy()
    pump_stopped = not pump_is_running(sensor)
    current = sensor["current"] if sensor.get("current") is not None else 0.0
    temperature = sensor["temperature"] if sensor.get("temperature") is not None else 25.0
    rpm = sensor["rpm"] if sensor.get("rpm") is not None else 0.0
    vx = sensor.get("vibration_rms_x") if sensor.get("vibration_rms_x") is not None else (sensor["vibration_x"] if sensor.get("vibration_x") is not None else 0.0)
    vy = sensor.get("vibration_rms_y") if sensor.get("vibration_rms_y") is not None else (sensor["vibration_y"] if sensor.get("vibration_y") is not None else 0.0)
    vz = sensor.get("vibration_rms_z") if sensor.get("vibration_rms_z") is not None else (sensor["vibration_z"] if sensor.get("vibration_z") is not None else 0.0)
    magnitude = sensor["vibration_magnitude"] if sensor.get("vibration_magnitude") is not None else 0.0
    if pump_stopped and (sensor.get("vibration_magnitude") or 0.0) < float(settings["vibration_warning"]):
        # Idle telemetry is outside the model's running-pump training domain.
        # Return a representative normal idle point instead of classifying
        # gravity and zero speed/current as a mechanical multi-fault.
        current = 0.0
        rpm = 0.0
        vx = vy = vz = 0.0
        temperature = min(temperature, 40.0)
        magnitude = 0.0
    mapped.update(
        {
            "unit_id": 1,
            "cycle": max(1, len(history) + 1),
            "Timestamp": int(now.timestamp()),
            "Phase1_Current": current,
            "Phase2_Current": current,
            "Phase3_Current": current,
            "Stator_Temperature": temperature,
            "Bearing_Temperature": temperature,
            "Vibration_X": vx,
            "Vibration_Y": vy,
            "Vibration_Z": vz,
            "Motor_Speed": rpm,
            "Bearing_FFT_Harmonics": magnitude,
        }
    )
    if not model_features or model_features != SPLIT_FEATURES:
        raise ValueError("Model feature schema is unavailable or does not match the live sensor mapping")
    return pd.DataFrame([{column: mapped[column] for column in model_features}], columns=model_features)


def predict_fault(sensor):
    if model is None:
        return {
            "failure_code": None,
            "failure_name": "ML UNAVAILABLE",
            "confidence": None,
            "probabilities": {},
            "model_ready": False,
            "error": model_error,
        }
    if not pump_is_running(sensor):
        rpm_value = sensor.get("rpm")
        run_flag = sensor.get("pump_running")
        relay_flag = sensor.get("relay_state")
        reasons = []
        if rpm_value is not None and float(rpm_value) <= 0:
            reasons.append("RPM is 0")
        if run_flag is False:
            reasons.append("ESP32 pump_running is OFF")
        if relay_flag is False:
            reasons.append("ESP32 relay_state is OFF")
        reason = "Fault scoring is paused because the ESP32 reports the pump stopped" + (f" ({'; '.join(reasons)})." if reasons else ".")
        return {
            "failure_code": 0,
            "failure_name": "IDLE - ML NOT SCORED",
            "confidence": None,
            "probabilities": {},
            "model_ready": True,
            "state": "IDLE",
            "reason": reason,
        }
    try:
        frame = build_model_features(sensor)
        prediction = model.predict(frame)
        code = int(prediction[0])
        if not callable(getattr(model, "predict_proba", None)):
            raise ValueError("Loaded model does not provide predict_proba()")
        proba = validate_probabilities(model.predict_proba(frame), getattr(model, "classes_", []))[0]
        classes = list(model.classes_)
        probabilities = {FAILURE_LABELS.get(int(cls), f"FAILURE CODE {int(cls)}"): float(value) for cls, value in zip(classes, proba)}
        confidence = probabilities.get(FAILURE_LABELS.get(code, ""), float(np.max(proba)))

        return {
            "failure_code": code,
            "failure_name": FAILURE_LABELS.get(code, f"FAILURE CODE {code}"),
            "confidence": float(confidence),
            "probabilities": probabilities,
            "model_ready": True,
        }
    except Exception as exc:
        logger.exception("Prediction failed")
        return {
            "failure_code": None,
            "failure_name": "ML ERROR",
            "confidence": None,
            "probabilities": {},
            "model_ready": False,
            "error": str(exc),
        }


def calculate_health(sensor, prediction):
    score = 100.0
    contributors = []
    temp = sensor.get("temperature")
    current = sensor.get("current")
    vibration = sensor.get("vibration_magnitude")
    rpm = sensor.get("rpm")

    if temp is None:
        score -= 8
        contributors.append("Temperature unavailable")
    elif temp >= float(settings["temperature_critical"]):
        score -= 30
        contributors.append("Critical temperature")
    elif temp >= float(settings["temperature_warning"]):
        score -= 15
        contributors.append("Temperature above warning threshold")

    if current is None:
        score -= 8
        contributors.append("Current unavailable")
    elif current >= float(settings["current_critical"]):
        score -= 25
        contributors.append("Critical current")
    elif current >= float(settings["current_warning"]):
        score -= 12
        contributors.append("Current above normal")

    if vibration is None:
        score -= 8
        contributors.append("Vibration unavailable")
    elif vibration >= float(settings["vibration_critical"]):
        score -= 30
        contributors.append("Critical vibration")
    elif vibration >= float(settings["vibration_warning"]):
        score -= 15
        contributors.append("High vibration")

    if rpm is None:
        contributors.append("RPM unavailable")
    elif rpm > 0 and rpm < float(settings["rpm_critical"]):
        score -= 18
        contributors.append("Critically low running RPM")
    elif rpm > 0 and rpm < float(settings["rpm_warning"]):
        score -= 10
        contributors.append("Low running RPM")
    if not sensor["mpu_ok"]:
        score -= 20
        contributors.append("MPU6050 sensor error")

    fault_probability = 0.0
    probabilities = prediction.get("probabilities") or {}
    # A stopped pump is outside the model's running-state training domain;
    # its fault probability must not reduce health while idle.
    pump_stopped = not pump_is_running(sensor)
    if prediction.get("model_ready") and probabilities and not pump_stopped:
        normal_probability = float(probabilities.get("NORMAL", 0.0))
        if np.isfinite(normal_probability) and 0 <= normal_probability <= 1:
            fault_probability = 1.0 - normal_probability
            score -= min(35, fault_probability * 35)
            if fault_probability >= 0.25:
                contributors.append("ML fault probability increased")

    score = int(max(0, min(100, round(score))))
    if score >= 80:
        status = "GOOD" if score < 95 else "EXCELLENT"
    elif score >= 60:
        status = "WARNING"
    elif score >= 40:
        status = "POOR"
    else:
        status = "CRITICAL"
    if not contributors:
        contributors.append("No active derating factors")
    return {"score": score, "status": status, "contributors": contributors}


def determine_status(sensor, health):
    if health["status"] == "CRITICAL":
        return "FAULT"
    if health["status"] in {"WARNING", "POOR"}:
        return "WARNING"

    pump_running = sensor.get("pump_running")
    if pump_running is not None:
        return "RUNNING" if pump_running else "STOPPED"

    if sensor.get("rpm") is None:
        return "WAITING"
    if sensor["rpm"] <= 0:
        return "STOPPED"
    return "RUNNING"


def update_machine_from_reading(sensor):
    machine_id = sensor["machine_id"]
    machines.setdefault(
        machine_id,
        {"machine_id": machine_id, "name": machine_id, "status": "WAITING", "connection": "DISCONNECTED", "last_update": None},
    )
    machines[machine_id].update(
        {
            "last_update": sensor["timestamp"],
            "temperature": sensor["temperature"],
            "current": sensor["current"],
            "rpm": sensor["rpm"],
            "vibration": sensor["vibration_magnitude"],
            "pump_running": sensor.get("pump_running"),
            "relay_state": sensor.get("relay_state"),
            "machine_state": sensor.get("machine_state"),
        }
    )


def persist_reading(sensor):
    try:
        with HISTORY_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(sensor) + "\n")
        conn = get_db()
        conn.execute(
            """
            INSERT INTO sensor_readings (
                timestamp, machine_id, temperature, current, rpm,
                vibration_x, vibration_y, vibration_z, vibration_magnitude,
                hall_pulses, mpu_ok, health_score, health_status, pump_status, source,
                acs_adc, acs_voltage, gyro_x, gyro_y, gyro_z, fault
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sensor["timestamp"], sensor["machine_id"], sensor["temperature"], sensor["current"], sensor["rpm"],
                sensor["vibration_x"], sensor["vibration_y"], sensor["vibration_z"], sensor["vibration_magnitude"],
                sensor["hall_pulses"], int(sensor["mpu_ok"]), sensor.get("health_score"), sensor.get("health_status"),
                sensor.get("pump_status"), sensor.get("source"), sensor.get("acs_adc"), sensor.get("acs_voltage"),
                sensor.get("gyro_x"), sensor.get("gyro_y"), sensor.get("gyro_z"), int(sensor.get("fault", False)),
            ),
        )
        conn.commit()
        conn.close()
    except Exception:
        logger.exception("Could not persist sensor reading")


def alert_key(machine_id, alert_type):
    return f"{machine_id}:{alert_type}"


def should_emit_alert(machine_id, alert_type, cooldown_seconds=60):
    key = alert_key(machine_id, alert_type)
    now = datetime.now()
    previous = last_alert_times.get(key)
    if previous and now - previous < timedelta(seconds=cooldown_seconds):
        return False
    last_alert_times[key] = now
    return True


def create_alert(machine_id, severity, alert_type, message, value=None):
    # Keep one open alert per machine and condition. Repeated telemetry polls
    # should update the live view, not flood it with copies of the same event.
    if any(
        item.get("machine_id") == machine_id
        and item.get("type") == alert_type
        and item.get("status") not in {"RESOLVED", "DELETED"}
        for item in alerts
    ):
        return None
    if not should_emit_alert(machine_id, alert_type):
        return None
    alert = {
        "id": str(uuid.uuid4()),
        "timestamp": utc_now(),
        "machine_id": machine_id,
        "severity": severity,
        "type": alert_type,
        "sensor": alert_type,
        "message": message,
        "value": value,
        "status": "OPEN",
        "acknowledged": False,
    }
    alerts.appendleft(alert)
    try:
        conn = get_db()
        conn.execute(
            """
            INSERT OR REPLACE INTO alerts
            (id, timestamp, machine_id, severity, type, sensor, message, value, status, acknowledged)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                alert["id"], alert["timestamp"], alert["machine_id"], alert["severity"], alert["type"],
                alert["sensor"], alert["message"], str(alert["value"]), alert["status"], 0,
            ),
        )
        conn.commit()
        conn.close()
    except Exception:
        logger.exception("Could not store alert")
    log_activity("ALERT", f"{severity} {alert_type}: {message}", {"machine_id": machine_id, "value": value})
    return alert


def generate_alerts(sensor, prediction, health):
    mid = sensor["machine_id"]
    temperature = sensor.get("temperature")
    current = sensor.get("current")
    vibration = sensor.get("vibration_magnitude")
    rpm = sensor.get("rpm")
    if temperature is not None and temperature >= float(settings["temperature_critical"]):
        create_alert(mid, "CRITICAL", "HIGH_TEMPERATURE", "Severe temperature detected", sensor["temperature"])
    elif temperature is not None and temperature >= float(settings["temperature_warning"]):
        create_alert(mid, "WARNING", "HIGH_TEMPERATURE", "Temperature rising", sensor["temperature"])

    if current is not None and current >= float(settings["current_critical"]):
        create_alert(mid, "CRITICAL", "HIGH_CURRENT", "Severe current detected", sensor["current"])
    elif current is not None and current >= float(settings["current_warning"]):
        create_alert(mid, "WARNING", "HIGH_CURRENT", "Current above warning threshold", sensor["current"])

    if vibration is not None and vibration >= float(settings["vibration_critical"]):
        create_alert(mid, "CRITICAL", "ABNORMAL_VIBRATION", "Severe vibration detected", sensor["vibration_magnitude"])
    elif vibration is not None and vibration >= float(settings["vibration_warning"]):
        create_alert(mid, "WARNING", "ABNORMAL_VIBRATION", "Abnormal vibration detected", sensor["vibration_magnitude"])

    if rpm is not None and rpm > 0 and rpm < float(settings["rpm_warning"]):
        create_alert(mid, "WARNING", "ABNORMAL_RPM", "Low running RPM detected", sensor["rpm"])
    if not sensor["mpu_ok"]:
        create_alert(mid, "CRITICAL", "MPU6050_DISCONNECTED", "MPU6050 disconnected", False)
    if pump_is_running(sensor) and prediction.get("failure_code") not in (0, None):
        severity = "CRITICAL" if prediction["failure_code"] in {2, 3, 4} else "WARNING"
        create_alert(mid, severity, "ML_PREDICTED_FAULT", f"ML predicted {prediction['failure_name']}", prediction.get("confidence"))
    if health["status"] == "CRITICAL":
        create_alert(mid, "CRITICAL", "CRITICAL_HEALTH", "Critical health score", health["score"])


def active_alert_types(sensor, online=True):
    """Return alert types supported by the current sensor snapshot."""
    active = set()
    if not sensor or sensor.get("timestamp") is None:
        return active
    temp, current = sensor.get("temperature"), sensor.get("current")
    vibration, rpm = sensor.get("vibration_magnitude"), sensor.get("rpm")
    if temp is not None and temp >= float(settings["temperature_warning"]):
        active.add("HIGH_TEMPERATURE")
    if current is not None and current >= float(settings["current_warning"]):
        active.add("HIGH_CURRENT")
    if vibration is not None and vibration >= float(settings["vibration_warning"]):
        active.add("ABNORMAL_VIBRATION")
    if rpm is not None and 0 < rpm < float(settings["rpm_warning"]):
        active.add("ABNORMAL_RPM")
    if not sensor.get("mpu_ok", True):
        active.add("MPU6050_DISCONNECTED")
    if not online:
        active.add("SENSOR_COMMUNICATION_FAILURE")
    prediction = sensor.get("prediction") or {}
    if pump_is_running(sensor) and prediction.get("model_ready") and prediction.get("failure_code") not in (0, None):
        active.add("ML_PREDICTED_FAULT")
    health = sensor.get("health") or {}
    if health.get("status") == "CRITICAL":
        active.add("CRITICAL_HEALTH")
    return active


def visible_alert_rows(rows, sensor, online=True):
    active_types = active_alert_types(sensor, online)
    result = []
    seen_active = set()
    for source in rows:
        row = dict(source)
        row["active"] = (
            row.get("machine_id") == sensor.get("machine_id")
            and row.get("type") in active_types
            and row.get("status") not in {"RESOLVED", "DELETED"}
        )
        if row["active"]:
            key = (row.get("machine_id"), row.get("type"))
            if key in seen_active:
                continue
            seen_active.add(key)
        result.append(row)
    return result


def process_sensor_payload(payload, source="ESP32"):
    global latest_sensor
    payload = dict(payload)
    payload["source"] = source
    sensor = normalize_sensor_payload(payload)
    prediction = predict_fault(sensor)
    health = calculate_health(sensor, prediction)
    pump_status = determine_status(sensor, health)
    sensor["pump_status"] = pump_status
    sensor["health_score"] = health["score"]
    sensor["health_status"] = health["status"]
    sensor["prediction"] = prediction
    sensor["health"] = health

    with state_lock:
        latest_sensor.clear()
        latest_sensor.update(sensor)
        history.append(sensor)
        update_machine_from_reading(sensor)
        machines[sensor["machine_id"]].update(
            {
                "status": pump_status,
                "connection": "CONNECTED",
                "health": health["score"],
                "ml_status": "READY" if prediction.get("model_ready") else "UNAVAILABLE",
            }
        )
        pending_command = pump_control.get("pump_command")
        same_machine = pump_control.get("machine_id") == sensor.get("machine_id")
        auto_turn_off_active = safe_bool(settings.get("auto_turn_off", False), False)
        if auto_turn_off_active and high_stress_active(sensor, health) and pump_actuator_on(sensor) and not pump_control.get("emergency_stop"):
            if pending_command != "STOP":
                pump_control.update({
                    "machine_id": sensor["machine_id"],
                    "pump_command": "STOP",
                    "pump_state": "SAFETY STOP QUEUED",
                    "last_command": "STOP",
                    "command_timestamp": utc_now(),
                    "command_id": str(uuid.uuid4()),
                    "delivered_command_id": None,
                    "delivered_at": None,
                    "control_mode": "ESP32_POLLING",
                })
                pending_command = "STOP"
                log_activity("PUMP_SAFETY_STOP", "High stress detected; pump stop queued", {"machine_id": sensor["machine_id"], "health": health.get("status")})
        elif not high_stress_active(sensor, health) and not pump_control.get("emergency_stop"):
            pump_control["alarm_silenced"] = False
        pump_running = sensor.get("pump_running")
        relay_state = sensor.get("relay_state")
        command_delivered = (
            bool(pump_control.get("command_id"))
            and pump_control.get("delivered_command_id") == pump_control.get("command_id")
            and pump_control.get("delivered_at") is not None
            and sensor.get("timestamp", "") >= pump_control.get("delivered_at", "")
        )

        if same_machine and command_delivered and pending_command == "START":
            if pump_running is True or relay_state is True:
                pump_control["pump_state"] = "RUNNING"
                pump_control["pump_command"] = None
                logger.info("Pump START confirmed by ESP32 | machine=%s", sensor["machine_id"])
        elif same_machine and command_delivered and pending_command == "STOP":
            # A confirmed STOP needs explicit OFF feedback from both fields.
            # ESP32 firmware reports both from the relay output pin.
            if pump_running is False and relay_state is False:
                pump_control["pump_state"] = "STOPPED"
                pump_control["pump_command"] = None
                logger.info("Pump STOP confirmed by ESP32 | machine=%s", sensor["machine_id"])
            elif pump_running is True or relay_state is True:
                pump_control["pump_state"] = "STOP NOT CONFIRMED"
        elif (
            same_machine
            and pending_command not in {"START", "STOP"}
            and not pump_control.get("emergency_stop")
            and (pump_running is not None or relay_state is not None)
        ):
            if pump_running is True or relay_state is True:
                pump_control["pump_state"] = "RUNNING"
            elif pump_running is False and relay_state is False:
                pump_control["pump_state"] = "STOPPED"

    persist_reading(sensor)
    if len(history) == 1:
        log_activity("CONNECTION", f"ESP32 connected for {sensor['machine_id']}", {"machine_id": sensor["machine_id"]})
    log_activity("SENSOR_PACKET", "ESP32 sensor packet received", {"machine_id": sensor["machine_id"]})
    generate_alerts(sensor, prediction, health)
    return sensor, prediction, health


def rebuild_latest_from_history():
    if not history:
        return
    sensor = dict(history[-1])
    prediction = sensor.get("prediction") or predict_fault(sensor)
    health = sensor.get("health") or calculate_health(sensor, prediction)
    sensor["prediction"] = prediction
    sensor["health"] = health
    sensor["health_score"] = health.get("score")
    sensor["health_status"] = health.get("status")
    with state_lock:
        latest_sensor.clear()
        latest_sensor.update(sensor)


def connection_state():
    with state_lock:
        sensor = latest_sensor.copy()
    if not sensor.get("last_seen"):
        return {"esp32": False, "mpu6050": False, "status": "WAITING", "last_seen_seconds": None}
    try:
        age = (datetime.now() - datetime.fromisoformat(sensor["last_seen"])).total_seconds()
    except Exception:
        age = 999999
    online = age <= float(settings.get("offline_seconds", 20))
    if not online:
        create_alert(sensor["machine_id"], "WARNING", "SENSOR_COMMUNICATION_FAILURE", "Sensor communication timeout", round(age, 1))
    return {
        "esp32": online,
        "mpu6050": bool(sensor.get("mpu_ok")) and online,
        "status": "CONNECTED" if online else "DISCONNECTED",
        "last_seen_seconds": round(age, 1),
    }


def slope_status(values, inverse=False):
    values = [float(value) for value in values if value is not None]
    if len(values) < 5:
        return {"status": "STABLE", "direction": "→"}
    recent = float(np.mean(values[-5:]))
    earlier = float(np.mean(values[:5]))
    delta = recent - earlier
    if abs(delta) < max(0.05, abs(earlier) * 0.02):
        return {"status": "STABLE", "direction": "→"}
    deteriorating = delta < 0 if inverse else delta > 0
    return {"status": "DETERIORATING" if deteriorating else "IMPROVING", "direction": "↑" if delta > 0 else "↓"}


def detect_trends(rows):
    return {
        "temperature": slope_status([r.get("temperature") for r in rows]),
        "current": slope_status([r.get("current") for r in rows]),
        "vibration": slope_status([r.get("vibration_magnitude") for r in rows]),
        "rpm": slope_status([r.get("rpm") for r in rows], inverse=True),
    }


def vibration_analytics(rows):
    vx = np.array([float(r.get("vibration_x")) for r in rows if r.get("vibration_x") is not None])
    vy = np.array([float(r.get("vibration_y")) for r in rows if r.get("vibration_y") is not None])
    vz = np.array([float(r.get("vibration_z")) for r in rows if r.get("vibration_z") is not None])
    mag = np.array([float(r.get("vibration_magnitude")) for r in rows if r.get("vibration_magnitude") is not None])
    latest = rows[-1]
    latest_magnitude = latest.get("vibration_magnitude")
    if latest_magnitude is not None and latest_magnitude >= float(settings["vibration_critical"]):
        status = "CRITICAL"
    elif latest_magnitude is not None and latest_magnitude >= float(settings["vibration_warning"]):
        status = "WARNING"
    elif latest_magnitude is None:
        status = "WAITING"
    else:
        status = "NORMAL"
    return {
        "x": latest.get("vibration_x"),
        "y": latest.get("vibration_y"),
        "z": latest.get("vibration_z"),
        "magnitude": latest_magnitude,
        "rms": round(float(np.sqrt(np.mean(mag ** 2))), 4) if len(mag) else None,
        "peak": round(float(np.max(mag)), 4) if len(mag) else None,
        "average": round(float(np.mean(mag)), 4) if len(mag) else None,
        "axis_rms": {
            "x": round(float(np.sqrt(np.mean(vx ** 2))), 4) if len(vx) else None,
            "y": round(float(np.sqrt(np.mean(vy ** 2))), 4) if len(vy) else None,
            "z": round(float(np.sqrt(np.mean(vz ** 2))), 4) if len(vz) else None,
        },
        "status": status,
        "trend": slope_status(list(mag)),
    }


def maintenance_prediction(rows, alert_rows):
    latest = rows[-1]
    active = [
        a for a in alert_rows
        if a.get("status") not in {"RESOLVED", "DELETED", "ACKNOWLEDGED"}
        and a.get("type") != "SENSOR_COMMUNICATION_FAILURE"
    ]
    criticals = [a for a in active if str(a.get("severity", "")).upper() == "CRITICAL"]
    warnings = [a for a in active if str(a.get("severity", "")).upper() == "WARNING"]
    score_value = latest.get("health_score")
    score = float(score_value) if score_value is not None else None
    reasons = []
    for label, key, warning_key, critical_key, unit in (
        ("Temperature", "temperature", "temperature_warning", "temperature_critical", "°C"),
        ("Current", "current", "current_warning", "current_critical", "A"),
        ("Vibration", "vibration_magnitude", "vibration_warning", "vibration_critical", "m/s²"),
    ):
        value = latest.get(key)
        if value is None:
            continue
        value = float(value)
        warning_limit = float(settings.get(warning_key, float("inf")))
        critical_limit = float(settings.get(critical_key, float("inf")))
        if value >= critical_limit:
            reasons.append(f"{label} {value:g} {unit} is at/above critical limit {critical_limit:g} {unit}")
        elif value >= warning_limit:
            reasons.append(f"{label} {value:g} {unit} is at/above warning limit {warning_limit:g} {unit}")
    rpm = latest.get("rpm")
    rpm_limit = float(settings.get("rpm_warning", 0))
    if rpm is not None and 0 < float(rpm) < rpm_limit:
        reasons.append(f"RPM {float(rpm):g} is below warning limit {rpm_limit:g}")
    reasons.extend(a.get("message", a.get("type", "Active alert")) for a in active)
    reasons = list(dict.fromkeys(reasons))
    if score is not None and score < 40 or criticals:
        risk = "HIGH"
        days = 0
        action = "Arrange an immediate inspection. Check the affected sensor and verify the pump condition before extended operation."
    elif (score is not None and score < 70) or warnings:
        risk = "MEDIUM"
        days = 7
        action = "Schedule an inspection within 7 days and monitor the affected readings and their trends."
    else:
        risk = "LOW"
        days = 30
        action = "Continue routine monitoring and follow the normal preventive maintenance schedule."
    if not reasons:
        reasons.append("No active equipment warning or critical condition; risk is based on the latest health score." if score is not None else "Insufficient sensor history to assess equipment condition.")
    return {
        "status": "ATTENTION REQUIRED" if risk != "LOW" else "NORMAL",
        "estimated_risk": risk,
        "recommended_action": action,
        "reason_breakdown": reasons,
        "health_score": score,
        "active_critical_alerts": len(criticals),
        "active_warnings": len(warnings),
        "estimated_days": days,
        "machine": latest.get("machine_id", settings.get("machine_id", "PUMP-001")),
        "as_of": latest.get("timestamp"),
    }


def latest_response():
    with state_lock:
        sensor = latest_sensor.copy()
        prediction = (sensor.get("prediction") or None)
        health = (sensor.get("health") or {"score": None, "status": "WAITING", "contributors": []})
        pump_control_snapshot = dict(pump_control)
    conn = connection_state()
    has_data = sensor.get("timestamp") is not None
    public_sensor = dict(sensor)
    public_sensor.pop("prediction", None)
    public_sensor.pop("health", None)
    return {
        "success": True,
        "has_data": has_data,
        "connected": conn["esp32"],
        "machine_id": sensor.get("machine_id", "PUMP-001"),
        "sensor": public_sensor if has_data else None,
        "data": public_sensor if has_data else None,
        "connection": conn,
        "prediction": prediction,
        "health": health,
        "alerts": visible_alert_rows(list(alerts), sensor, conn["esp32"])[:10],
        "health_contributors": health.get("contributors", []),
        "settings": public_settings(),
        "pump_control": pump_control_snapshot,
        "pump_state": pump_control_snapshot.get("pump_state", "WAITING"),
        "ml": {
            "ready": model is not None,
            "error": model_error,
            "features": model_features,
        },
    }


@app.route("/")
@app.route("/dashboard")
@app.route("/monitoring")
@app.route("/machines")
@app.route("/alerts")
@app.route("/analytics")
@app.route("/reports")
@app.route("/model-training")
@app.route("/settings")
@app.route("/profile")
def spa():
    if not session.get("logged_in"):
        return redirect(url_for("login_page", next=request.full_path.rstrip("?") or "/dashboard"))
    return render_template("index.html")


@app.route("/login", methods=["GET"])
def login_page():
    if session.get("logged_in"):
        return redirect("/dashboard")
    next_path = request.args.get("next", "/dashboard")
    # Only allow local application paths to prevent an external redirect after login.
    if not next_path.startswith("/") or next_path.startswith("//"):
        next_path = "/dashboard"
    return render_template("login.html", next_path=next_path)


@app.route("/api/sensor-data", methods=["POST", "OPTIONS"])
@app.route("/api/readings", methods=["POST", "OPTIONS"])
def api_sensor_data():
    if request.method == "OPTIONS":
        return jsonify({"success": True})
    try:
        payload = parse_sensor_request()
    except ValueError as exc:
        logger.warning("Malformed ESP32 request from %s: %s", request.remote_addr, exc)
        return jsonify({"success": False, "error": str(exc)}), 400
    if not isinstance(payload, dict):
        return jsonify({"success": False, "error": "JSON object required"}), 400
    try:
        sensor, prediction, health = process_sensor_payload(payload, source="ESP32")
        logger.info(
            "ESP32 data accepted from %s | machine=%s temp=%s current=%s rpm=%s vibration=%s mpu_ok=%s",
            request.remote_addr,
            sensor["machine_id"],
            sensor.get("temperature"),
            sensor.get("current"),
            sensor.get("rpm"),
            sensor.get("vibration_magnitude"),
            sensor.get("mpu_ok"),
        )
        return jsonify(
            {
                "success": True,
                "message": "Sensor data accepted",
                "sensor": sensor,
                "data": sensor,
                "prediction": prediction,
                "health": health,
                "connection": connection_state(),
            }
        )
    except ValueError as exc:
        logger.warning("Rejected sensor payload: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception as exc:
        logger.exception("Sensor ingest failed")
        return jsonify({"success": False, "error": str(exc)}), 500


@app.route("/api/latest")
def api_latest():
    response = latest_response()
    response["settings"] = public_settings()
    return jsonify(response)


@app.route("/api/history")
def api_history():
    limit = max(1, min(int(request.args.get("limit", 200)), 500))
    with state_lock:
        rows = list(history)[-limit:]
    return jsonify({"success": True, "count": len(rows), "data": rows, "history": rows})


@app.route("/api/prediction")
def api_prediction():
    with state_lock:
        prediction = (latest_sensor.get("prediction") or None)
    return jsonify(
        {
            "success": True,
            "has_data": prediction is not None,
            "prediction": prediction,
            "ml": {"ready": model is not None, "error": model_error, "features": model_features},
        }
    )


@app.route("/api/alerts")
def api_alerts():
    limit = max(1, min(int(request.args.get("limit", 100)), 300))
    with state_lock:
        rows = list(alerts)[:limit]
        sensor = latest_sensor.copy()
    rows = visible_alert_rows(rows, sensor, connection_state().get("esp32", False))
    return jsonify({"success": True, "count": len(rows), "data": rows, "alerts": rows})


@app.route("/api/alerts/acknowledge", methods=["POST"])
def api_alerts_acknowledge():
    payload = request.get_json(silent=True) or {}
    alert_id = payload.get("id")
    action = str(payload.get("action", "ACKNOWLEDGE")).upper()
    with state_lock:
        for alert in alerts:
            if not alert_id or alert["id"] == alert_id:
                if action == "DELETE":
                    alert["status"] = "DELETED"
                elif action == "RESOLVE":
                    alert["status"] = "RESOLVED"
                    alert["acknowledged"] = True
                else:
                    alert["status"] = "ACKNOWLEDGED"
                    alert["acknowledged"] = True
                if alert_id:
                    break
    try:
        conn = get_db()
        if alert_id:
            if action == "DELETE":
                conn.execute("UPDATE alerts SET status = 'DELETED' WHERE id = ?", (alert_id,))
            elif action == "RESOLVE":
                conn.execute("UPDATE alerts SET status = 'RESOLVED', acknowledged = 1 WHERE id = ?", (alert_id,))
            else:
                conn.execute("UPDATE alerts SET status = 'ACKNOWLEDGED', acknowledged = 1 WHERE id = ?", (alert_id,))
        conn.commit()
        conn.close()
    except Exception:
        logger.exception("Alert action failed")
    log_activity("ALERT_ACTION", f"Alert {action.lower()} requested", {"alert_id": alert_id})
    return jsonify({"success": True})


@app.route("/api/machines")
def api_machines():
    conn = connection_state()
    with state_lock:
        rows = []
        for machine in machines.values():
            item = machine.copy()
            if item["machine_id"] == latest_sensor.get("machine_id"):
                item["connection"] = conn["status"]
            rows.append(item)
    return jsonify({"success": True, "data": rows})


@app.route("/api/pump/control", methods=["POST"])
def api_pump_control():
    """
    Dashboard -> Flask command queue -> ESP32.

    The ESP32 polls:
        GET /api/pump/control?machine_id=PUMP-001

    Physical path:
        Flask -> ESP32 -> GPIO26 -> relay -> pump
    """
    payload = request.get_json(silent=True) or {}

    machine_id = str(
        payload.get("machine_id")
        or settings.get("machine_id")
        or "PUMP-001"
    ).strip() or "PUMP-001"

    action = str(
        payload.get("action")
        or payload.get("command")
        or ""
    ).upper().strip()

    if action not in {"START", "STOP", "EMERGENCY_STOP"}:
        return jsonify({
            "success": False,
            "error": "action must be START, STOP, or EMERGENCY_STOP"
        }), 400

    if machine_id not in machines:
        return jsonify({"success": False, "error": "Unknown machine_id"}), 404

    with state_lock:
        live_sensor = latest_sensor.copy()
        health_status = (live_sensor.get("health") or {}).get("status")
        current_machine = live_sensor.get("machine_id") or machine_id

    # Safety conditions always take precedence over START. STOP and emergency
    # stop remain accepted even when telemetry is stale or the machine faults.
    connection = connection_state()
    safety_fault = (
        health_status in {"POOR", "CRITICAL", "FAULT"}
        or safe_bool(live_sensor.get("fault"), False)
        or not safe_bool(live_sensor.get("mpu_ok"), False)
        or (live_sensor.get("temperature") is not None and live_sensor["temperature"] >= float(settings["temperature_critical"]))
        or (live_sensor.get("current") is not None and live_sensor["current"] >= float(settings["current_critical"]))
        or (live_sensor.get("vibration_magnitude") is not None and live_sensor["vibration_magnitude"] >= float(settings["vibration_critical"]))
    )
    if action == "START" and not connection.get("esp32"):
        return jsonify({
            "success": False,
            "error": "Cannot start: ESP32 telemetry is offline or stale. Reconnect the ESP32 and wait for a fresh sensor reading.",
            "last_seen_seconds": connection.get("last_seen_seconds"),
            "control": dict(pump_control),
        }), 409
    if action == "START" and current_machine != machine_id:
        return jsonify({
            "success": False,
            "error": "Cannot start: selected machine does not match the latest ESP32 telemetry.",
            "control": dict(pump_control),
        }), 409
    if action == "START" and safety_fault:
        return jsonify({
            "success": False,
            "error": "Cannot start: an active sensor fault or critical condition must be cleared first.",
            "control": dict(pump_control),
        }), 409
    if action == "START" and pump_control.get("pump_command") == "STOP":
        return jsonify({
            "success": False,
            "error": "Cannot start yet: waiting for ESP32 to confirm the safety stop.",
            "control": dict(pump_control),
        }), 409
    if health_status == "CRITICAL" and action == "STOP" and not safe_bool(payload.get("confirmed"), False):
        return jsonify({
            "success": False,
            "confirmation_required": True,
            "error": "Critical condition requires confirmation",
            "control": dict(pump_control),
        }), 409

    now = utc_now()

    with state_lock:
        # Emergency stop must be cleared before START.
        if action == "START" and pump_control.get("emergency_stop"):
            return jsonify({
                "success": False,
                "error": "Emergency stop is active. Send STOP before START.",
                "control": dict(pump_control),
            }), 409

        pump_control.update({
            "machine_id": machine_id,
            "pump_command": action,
            "command_id": str(uuid.uuid4()),
            "delivered_command_id": None,
            "delivered_at": None,
            "last_command": action,
            "command_timestamp": now,
            "control_mode": "ESP32_POLLING",
        })

        if action == "EMERGENCY_STOP":
            pump_control["pump_state"] = "EMERGENCY STOP"
            pump_control["emergency_stop"] = True
            pump_control["alarm_silenced"] = False
            create_alert(machine_id, "CRITICAL", "SOS_EMERGENCY_STOP", "SOS activated: pump emergency stop requested", "EMERGENCY_STOP")

        elif action == "START":
            pump_control["pump_state"] = "START COMMAND QUEUED"

        elif action == "STOP":
            pump_control["pump_state"] = "STOP COMMAND QUEUED"
            # STOP clears the Flask-side latch. ESP32 also stops the relay.
            pump_control["emergency_stop"] = False
            pump_control["alarm_silenced"] = False

        control_snapshot = dict(pump_control)

    logger.info("%s command queued for %s", action, machine_id)

    note = (
        f"{action} queued for ESP32 polling; waiting for relay state confirmation"
    )

    try:
        conn = get_db()
        conn.execute(
            """
            INSERT INTO pump_commands
            (id, timestamp, machine_id, action, mode, state, note)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                now,
                machine_id,
                action,
                "ESP32_POLLING",
                control_snapshot["pump_state"],
                note,
            ),
        )
        conn.commit()
        conn.close()
    except Exception:
        logger.exception("Could not store pump command")

    log_activity(
        "PUMP_CONTROL",
        f"{action} command queued for ESP32",
        {
            "machine_id": machine_id,
            "mode": "ESP32_POLLING",
        },
    )

    return jsonify({
        "success": True,
        "COMMAND": control_snapshot.get("pump_command"),
        "command": control_snapshot.get("pump_command"),
        "machine_id": control_snapshot.get("machine_id"),
        "pump_state": control_snapshot.get("pump_state"),
        "control_mode": control_snapshot.get("control_mode", "ESP32_POLLING"),
        "emergency_stop": bool(control_snapshot.get("emergency_stop")),
        "last_command": control_snapshot.get("last_command"),
        "command_id": control_snapshot.get("command_id"),
        "timestamp": control_snapshot.get("command_timestamp"),
        "control": control_snapshot,
        "simulation": False,
        "physical_control": True,
        "relay_gpio": 26,
        "message": note,
    })


@app.route("/api/pump/control", methods=["GET"])
def api_pump_control_poll():
    """
    ESP32 -> Flask command polling endpoint.

    The firmware expects the uppercase COMMAND field:
      START
      STOP
      EMERGENCY_STOP
      NONE

    IMPORTANT:
    START/STOP commands are not consumed here. They are cleared only
    after ESP32 telemetry confirms the relay/pump reached the target
    state.
    """
    machine_id = str(
        request.args.get("machine_id")
        or settings.get("machine_id")
        or "PUMP-001"
    ).strip() or "PUMP-001"

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", machine_id):
        return jsonify({"success": False, "error": "Invalid machine_id"}), 400

    with state_lock:
        control = dict(pump_control)
        sensor = latest_sensor.copy()

        if control.get("emergency_stop"):
            command = "EMERGENCY_STOP"
        elif control.get("machine_id") != machine_id:
            command = "NONE"
        else:
            command = str(
                control.get("pump_command") or "NONE"
            ).upper()
        if command != "NONE" and control.get("command_id"):
            delivered_at = utc_now()
            pump_control["delivered_command_id"] = control["command_id"]
            pump_control["delivered_at"] = delivered_at
            control = dict(pump_control)

    logger.info("ESP32 command poll | machine=%s command=%s", machine_id, command)

    return jsonify({
        "success": True,
        "COMMAND": command,
        "command": command,
        "machine_id": machine_id,
        "control_mode": "ESP32_POLLING",
        "physical_control": True,
        "relay_gpio": 26,
        "emergency_stop": bool(control.get("emergency_stop")),
        "pump_state": control.get("pump_state", "STOPPED"),
        "alarm_active": (bool(control.get("emergency_stop")) or high_stress_active(sensor)) and not bool(control.get("alarm_silenced")),
        "last_command": control.get("last_command"),
        "command_id": control.get("command_id"),
        "timestamp": control.get("command_timestamp"),
        "vibration_warning": float(settings["vibration_warning"]),
        "vibration_critical": float(settings["vibration_critical"]),
        "temperature_critical": float(settings["temperature_critical"]),
        "pump_size": settings.get("pump_size", "MEDIUM"),
    })


@app.route("/api/pump/alarm/silence", methods=["POST"])
def api_pump_alarm_silence():
    with state_lock:
        pump_control["alarm_silenced"] = True
    return jsonify({"success": True, "alarm_silenced": True})


@app.route("/api/pump/status", methods=["GET"])
def api_pump_status():
    with state_lock:
        control = dict(pump_control)
        sensor = latest_sensor.copy()

    conn = connection_state()
    has_seen = sensor.get("last_seen") is not None

    return jsonify({
        "success": True,
        "machine_id": control.get("machine_id") or sensor.get("machine_id", "PUMP-001"),
        "control_mode": control.get("control_mode", "ESP32_POLLING"),
        "physical_control": True,
        "relay_gpio": 26,
        "emergency_stop": bool(control.get("emergency_stop")),
        "pump_state": control.get("pump_state"),
        "command_queued": control.get("pump_command") in {"START", "STOP", "EMERGENCY_STOP"},
        "pump_running": sensor.get("pump_running") if has_seen else None,
        "relay_state": sensor.get("relay_state") if has_seen else None,
        "machine_state": sensor.get("machine_state") if has_seen else None,
        "last_command": control.get("last_command"),
        "command_timestamp": control.get("command_timestamp"),
        "timestamp": control.get("command_timestamp"),
        "last_seen": sensor.get("last_seen"),
        "connected": bool(conn["esp32"]),
    })


@app.route("/api/pump/start", methods=["POST"])
def api_pump_start():
    payload = request.get_json(silent=True) or {}
    payload["action"] = "START"
    with app.test_request_context(json=payload):
        return api_pump_control()


@app.route("/api/pump/stop", methods=["POST"])
def api_pump_stop():
    payload = request.get_json(silent=True) or {}
    payload["action"] = "STOP"
    with app.test_request_context(json=payload):
        return api_pump_control()


@app.route("/api/pump/emergency-stop", methods=["POST"])
def api_pump_emergency_stop():
    payload = request.get_json(silent=True) or {}
    payload["action"] = "EMERGENCY_STOP"
    with app.test_request_context(json=payload):
        return api_pump_control()


@app.route("/api/health")
def api_health():
    return jsonify({"success": True, "health": latest_response()["health"], "connection": connection_state()})


@app.route("/api/status")
def api_status():
    response = latest_response()
    response.update(
        {
            "app": "PumpGuard AI",
            "ml": {"ready": model is not None, "error": model_error, "features": model_features, "classes": model_classes},
            "settings": public_settings(),
            "timestamp": utc_now(),
        }
    )
    return jsonify(response)


@app.route("/api/analytics")
def api_analytics():
    with state_lock:
        rows = list(history)
        alert_rows = list(alerts)
    if not rows:
        return jsonify({"success": True, "has_data": False, "message": "Waiting for sensor data"})
    def values(key):
        vals = [float(row.get(key)) for row in rows if row.get(key) is not None]
        return vals or [0.0]
    first = datetime.fromisoformat(rows[0]["timestamp"])
    last = datetime.fromisoformat(rows[-1]["timestamp"])
    health_values = values("health_score")
    data = {
        "average_temperature": round(float(np.mean(values("temperature"))), 2),
        "maximum_temperature": round(float(np.max(values("temperature"))), 2),
        "minimum_temperature": round(float(np.min(values("temperature"))), 2),
        "average_current": round(float(np.mean(values("current"))), 2),
        "maximum_current": round(float(np.max(values("current"))), 2),
        "average_rpm": round(float(np.mean(values("rpm"))), 2),
        "maximum_rpm": round(float(np.max(values("rpm"))), 2),
        "average_vibration": round(float(np.mean(values("vibration_magnitude"))), 3),
        "maximum_vibration": round(float(np.max(values("vibration_magnitude"))), 3),
        "average_health_score": round(float(np.mean(health_values)), 1),
        "fault_count": len([a for a in alert_rows if a.get("severity") == "CRITICAL"]),
        "warning_count": len([a for a in alert_rows if a.get("severity") == "WARNING"]),
        "operating_time_seconds": round((last - first).total_seconds(), 1),
        "trends": detect_trends(rows),
        "maintenance": maintenance_prediction(rows, alert_rows),
        "vibration": vibration_analytics(rows),
    }
    return jsonify({"success": True, "has_data": True, "data": data})


@app.route("/api/activity")
def api_activity():
    limit = max(1, min(int(request.args.get("limit", 100)), 500))
    with state_lock:
        rows = list(activity_log)[:limit]
    if not rows:
        try:
            conn = get_db()
            db_rows = conn.execute("SELECT * FROM activity ORDER BY timestamp DESC LIMIT ?", (limit,)).fetchall()
            conn.close()
            rows = [{**dict(row), "metadata": json.loads(row["metadata"] or "{}")} for row in db_rows]
        except Exception:
            rows = []
    return jsonify({"success": True, "data": rows})


@app.route("/api/settings", methods=["GET", "POST"])
def api_settings():
    global settings
    if request.method == "GET":
        return jsonify({"success": True, "data": public_settings()})
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"success": False, "error": "JSON object required"}), 400
    allowed = DEFAULT_SETTINGS.keys()
    incoming_size = str(payload.get("pump_size", settings.get("pump_size", "MEDIUM"))).upper()
    if incoming_size not in PUMP_SIZE_PROFILES:
        return jsonify({"success": False, "error": "pump_size must be MINI_9V, MEDIUM, or LARGE"}), 400
    candidate = settings.copy()
    size_changed = incoming_size != settings.get("pump_size", "MEDIUM")
    candidate["pump_size"] = incoming_size
    if size_changed:
        candidate.update(PUMP_SIZE_PROFILES[incoming_size])
    for key, value in payload.items():
        if key in allowed and key != "pump_size":
            candidate[key] = value
    # High readings are risky for temperature/current/vibration. RPM is the
    # inverse: falling below the critical limit is worse than the warning band.
    for key in ("temperature", "current", "vibration"):
        warning, critical = float(candidate[f"{key}_warning"]), float(candidate[f"{key}_critical"])
        if warning >= critical:
            return jsonify({"success": False, "error": f"{key.title()} warning must be below critical"}), 400
    rpm_warning, rpm_critical = float(candidate["rpm_warning"]), float(candidate["rpm_critical"])
    if rpm_warning <= rpm_critical:
        return jsonify({"success": False, "error": "RPM warning must be above critical because low RPM indicates higher risk"}), 400
    settings = candidate
    save_json(SETTINGS_PATH, settings)
    log_activity("SETTINGS", "Settings updated")
    return jsonify({"success": True, "message": "Settings saved", "data": public_settings()})


@app.route("/api/test-alert", methods=["POST"])
def api_test_alert():
    alert = create_alert(settings.get("machine_id", "PUMP-001"), "INFO", "TEST_ALERT", "Test alert generated from dashboard", "manual")
    return jsonify({"success": True, "alert": alert})


@app.route("/api/login", methods=["POST"])
def api_login():
    global profile
    payload = request.get_json(silent=True) or {}
    username = str(payload.get("username", "")).strip()
    password = str(payload.get("password", ""))
    if username == "admin" and password == "admin123":
        session["logged_in"] = True
        session["username"] = "admin"
        profile["last_login"] = utc_now()
        profile["status"] = "Online"
        save_json(PROFILE_PATH, profile)
        return jsonify({"success": True, "profile": profile})
    return jsonify({"success": False, "error": "Invalid username or password"}), 401


@app.route("/api/logout", methods=["POST"])
def api_logout():
    session.clear()
    return jsonify({"success": True, "message": "Logged out"})


@app.route("/api/profile", methods=["GET", "POST"])
def api_profile():
    global profile
    if request.method == "GET":
        data = profile.copy()
        data["authenticated"] = bool(session.get("logged_in"))
        return jsonify({"success": True, "data": data})
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"success": False, "error": "JSON object required"}), 400
    for key in ["name", "email", "role", "status"]:
        if key in payload:
            profile[key] = str(payload[key])
    save_json(PROFILE_PATH, profile)
    return jsonify({"success": True, "message": "Profile saved", "data": profile})


@app.route("/api/export/sensor-data")
def api_export_sensor_data():
    with state_lock:
        rows = list(history)
    start_raw, end_raw = request.args.get("start"), request.args.get("end")
    if start_raw or end_raw:
        try:
            if not (start_raw and end_raw):
                raise ValueError("Choose both a start and end date")
            start_date = datetime.strptime(start_raw, "%Y-%m-%d")
            end_date = datetime.strptime(end_raw, "%Y-%m-%d") + timedelta(days=1) - timedelta(microseconds=1)
            if start_date > end_date:
                raise ValueError("Start date must be before end date")
            filtered = []
            for row in rows:
                try:
                    stamp = datetime.fromisoformat(str(row.get("timestamp", "")).replace("Z", "+00:00"))
                    if stamp.tzinfo is not None:
                        stamp = stamp.replace(tzinfo=None)
                    if start_date <= stamp <= end_date:
                        filtered.append(row)
                except (TypeError, ValueError):
                    continue
            rows = filtered
        except ValueError as exc:
            return jsonify({"success": False, "error": str(exc)}), 400
    if not rows:
        return jsonify({"success": False, "error": "No sensor data is available for the selected dates"}), 404
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=pumpguard_sensor_history.csv"},
    )


@app.route("/api/report")
def api_report():
    period = str(request.args.get("period", "day")).lower()
    period_days = {"day": 1, "week": 7, "month": 30}
    start_raw, end_raw = request.args.get("start"), request.args.get("end")
    if period not in period_days and not (start_raw and end_raw):
        return jsonify({"success": False, "error": "Period must be day, week, or month"}), 400
    try:
        if start_raw or end_raw:
            if not (start_raw and end_raw):
                raise ValueError("Choose both a start and end date")
            start_date = datetime.strptime(start_raw, "%Y-%m-%d")
            end_date = datetime.strptime(end_raw, "%Y-%m-%d") + timedelta(days=1) - timedelta(microseconds=1)
            if start_date > end_date:
                raise ValueError("Start date must be before end date")
            if (end_date - start_date).days > 3660:
                raise ValueError("Report date range cannot exceed 10 years")
            if period not in period_days:
                period = "custom"
                period_days[period] = max(1, (end_date.date() - start_date.date()).days + 1)
        else:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=period_days[period])
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc) or "Dates must use YYYY-MM-DD"}), 400
    report_label = str(request.args.get("label", period)).lower()
    report_label = {"day": "Daily", "week": "Weekly", "month": "Monthly", "custom": "Custom"}.get(report_label, period.title())
    allowed_sections = {"sensor", "health", "prediction", "alerts", "maintenance"}
    include_raw = request.args.get("include")
    included = set(include_raw.split(",")) & allowed_sections if include_raw is not None else allowed_sections
    with state_lock:
        all_rows = list(history)
        all_alerts = list(alerts)
        current_prediction = dict(latest_sensor.get("prediction") or {})
    rows = []
    for row in all_rows:
        try:
            stamp = datetime.fromisoformat(str(row.get("timestamp", "")).replace("Z", "+00:00"))
            if stamp.tzinfo is not None:
                stamp = stamp.replace(tzinfo=None)
            if start_date <= stamp <= end_date:
                rows.append(row)
        except (TypeError, ValueError):
            continue
    alert_rows = []
    for alert in all_alerts:
        try:
            stamp = datetime.fromisoformat(str(alert.get("timestamp", "")).replace("Z", "+00:00"))
            if stamp.tzinfo is not None:
                stamp = stamp.replace(tzinfo=None)
            if start_date <= stamp <= end_date:
                alert_rows.append(alert)
        except (TypeError, ValueError):
            continue
    wants_pdf = request.args.get("format", "json").lower() == "pdf"
    if not rows and not wants_pdf:
        return jsonify({"success": True, "has_data": False, "message": f"No sensor readings from {start_date:%Y-%m-%d} to {end_date:%Y-%m-%d}", "period": period})
    temps = [float(r["temperature"]) for r in rows if r.get("temperature") is not None]
    currents = [float(r["current"]) for r in rows if r.get("current") is not None]
    vibrations = [float(r["vibration_magnitude"]) for r in rows if r.get("vibration_magnitude") is not None]
    health_scores = [r["health_score"] for r in rows if r.get("health_score") is not None]
    summary = {
        "date": datetime.now().strftime("%Y-%m-%d"),
        "period": period,
        "period_days": period_days[period],
        "reading_count": len(rows),
        "machine": rows[-1].get("machine_id", "PUMP-001") if rows else settings.get("machine_id", "PUMP-001"),
        "average_temperature": round(float(np.mean(temps)), 2) if temps else None,
        "average_current": round(float(np.mean(currents)), 2) if currents else None,
        "average_vibration": round(float(np.mean(vibrations)), 3) if vibrations else None,
        "average_rpm": round(float(np.mean([float(r["rpm"]) for r in rows if r.get("rpm") is not None])), 1) if any(r.get("rpm") is not None for r in rows) else None,
        "fault_count": len([a for a in alert_rows if a["severity"] == "CRITICAL"]),
        "warning_count": len([a for a in alert_rows if a["severity"] == "WARNING"]),
        "health_score": round(float(np.mean(health_scores)), 1) if health_scores else None,
    }
    if wants_pdf:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
        from xml.sax.saxutils import escape

        pdf_buffer = io.BytesIO()
        doc = SimpleDocTemplate(pdf_buffer, pagesize=letter, title=f"PumpGuard {report_label} Report", rightMargin=.55*inch, leftMargin=.55*inch)
        styles = getSampleStyleSheet()
        story = [Paragraph("PumpGuard AI — Predictive Maintenance Report", styles["Title"]), Spacer(1, .12*inch), Paragraph(f"{report_label} report · {start_date:%Y-%m-%d} to {end_date:%Y-%m-%d} · Machine {escape(summary['machine'])}", styles["Normal"]), Spacer(1, .2*inch)]

        def add_section(title, table_rows, widths=None):
            story.extend([Paragraph(escape(title), styles["Heading2"]), Spacer(1, .06*inch)])
            wrapped = [[Paragraph(escape(str(cell)), styles["BodyText"]) for cell in row] for row in table_rows]
            table = Table(wrapped, colWidths=widths or [2.45*inch, 4.05*inch], repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#08264a")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.45,colors.HexColor("#b7c9d8")),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#eff5fa")]),("VALIGN",(0,0),(-1,-1),"TOP"),("PADDING",(0,0),(-1,-1),6)]))
            story.extend([table, Spacer(1, .16*inch)])

        if "sensor" in included:
            add_section("Sensor Data Summary", [["Metric", "Period result"], ["Readings analyzed", summary["reading_count"]], ["Average temperature", f"{summary['average_temperature']} °C" if summary["average_temperature"] is not None else "Unavailable"], ["Average current", f"{summary['average_current']} A" if summary["average_current"] is not None else "Unavailable"], ["Average vibration", f"{summary['average_vibration']} m/s²" if summary["average_vibration"] is not None else "Unavailable"], ["Average RPM", f"{summary['average_rpm']} RPM" if summary["average_rpm"] is not None else "Unavailable"]])
            if rows:
                reading_rows = [["Timestamp", "Temp °C", "Current A", "Vibration m/s²", "RPM"]]
                for row in rows[-25:]:
                    reading_rows.append([row.get("timestamp", ""), row.get("temperature", "—"), row.get("current", "—"), row.get("vibration_magnitude", "—"), row.get("rpm", "—")])
                add_section("Sensor Readings (latest 25 in period)", reading_rows, [1.65*inch, .95*inch, .95*inch, 1.45*inch, .9*inch])
        if "health" in included:
            add_section("Health Score", [["Metric", "Period result"], ["Average health score", f"{summary['health_score']}%" if summary["health_score"] is not None else "Unavailable"], ["Latest health status", rows[-1].get("health_status", "Unavailable") if rows else "Unavailable"]])
        if "prediction" in included:
            prediction_rows = [["Current live AI result", current_prediction.get("failure_name", "No current prediction")], ["Current model confidence", f"{float(current_prediction['confidence'])*100:.2f}%" if isinstance(current_prediction.get("confidence"), (float, int)) else "Unavailable"]]
            failure = str(current_prediction.get("failure_name", "")).upper()
            likely_causes = {
                "NORMAL": "No fault class currently indicated by the model; continue monitoring.",
                "BEARING WEAR": "Inspect bearings, shaft alignment, mounting looseness, and vibration.",
                "WINDING INSULATION DEGRADATION": "Inspect motor winding insulation, cooling, and sustained overload/current.",
                "IMPELLER DAMAGE / CAVITATION": "Check flow restriction, cavitation, impeller damage, and speed stability.",
                "MULTI-FAULT": "Review the sensor signals together and verify with a physical inspection.",
            }
            prediction_rows.append(["Typical causes to inspect", likely_causes.get(failure, "Model classification is an indicator, not a confirmed physical diagnosis.")])
            for label, probability in (current_prediction.get("probabilities") or {}).items():
                try:
                    prediction_rows.append([f"{label} probability", f"{float(probability)*100:.2f}%"])
                except (TypeError, ValueError):
                    continue
            if rows:
                last = rows[-1]
                for label, key, warning_key, critical_key, unit in (
                    ("Temperature", "temperature", "temperature_warning", "temperature_critical", "°C"),
                    ("Current", "current", "current_warning", "current_critical", "A"),
                    ("Vibration", "vibration_magnitude", "vibration_warning", "vibration_critical", "m/s²"),
                ):
                    value = last.get(key)
                    if value is None:
                        status = "Unavailable"
                    else:
                        warning_limit, critical_limit = float(settings[warning_key]), float(settings[critical_key])
                        status = f"{float(value):g} {unit}; warning {warning_limit:g}, critical {critical_limit:g} {unit}"
                    prediction_rows.append([f"Latest recorded {label} in period", status])
            add_section("AI Fault Prediction Breakdown", [["Finding", "Result"]] + prediction_rows)
            story.append(Paragraph("The AI result and probabilities come from current live telemetry; past predictions are not reconstructed. Sensor values above are the latest recorded values within the selected period. Model scores are indicators, not a confirmed physical diagnosis.", styles["BodyText"]))
            story.append(Spacer(1, .14*inch))
        if "alerts" in included:
            alert_table = [["Severity", "Event", "Time"]]
            alert_table.extend([[a.get("severity", ""), a.get("message", a.get("type", "")), a.get("timestamp", "")] for a in alert_rows[-50:]])
            if len(alert_table) == 1:
                alert_table.append(["—", "No alerts recorded in this period", "—"])
            add_section(f"Alerts ({summary['fault_count']} critical · {summary['warning_count']} warnings)", alert_table, [1.0*inch, 3.4*inch, 1.5*inch])
        if "maintenance" in included:
            maintenance = maintenance_prediction(rows, alert_rows) if rows else {"estimated_risk": "UNAVAILABLE", "recommended_action": "No sensor readings were recorded in this period.", "reason_breakdown": ["Maintenance estimate requires sensor history."]}
            maintenance_rows = [["Estimated risk", maintenance["estimated_risk"]], ["Recommended action", maintenance["recommended_action"]]]
            maintenance_rows.extend([["Reason", reason] for reason in maintenance.get("reason_breakdown", [])])
            add_section("Maintenance Assessment", [["Item", "Assessment"]] + maintenance_rows)
        if not included:
            add_section("Report contents", [["Result", "Select at least one report section to include."]])
        story.append(Paragraph("Report values are calculated from recorded sensor readings and alerts in the selected date range. AI probabilities are model estimates and must be interpreted alongside sensor evidence.", styles["BodyText"]))
        doc.build(story)
        pdf_buffer.seek(0)
        return Response(pdf_buffer.getvalue(), mimetype="application/pdf", headers={"Content-Disposition": f"attachment; filename=pumpguard_{period}_report.pdf"})
    return jsonify({"success": True, "has_data": bool(rows), "data": summary})


def dataset_info():
    info = {}
    for name, x_name, y_name in (
        ("training", "X_train.csv", "y_train.csv"),
        ("validation", "X_val.csv", "y_val.csv"),
    ):
        x_path, y_path = DATA_DIR / x_name, DATA_DIR / y_name
        if not x_path.exists() or not y_path.exists():
            info[name] = {"exists": False, "path": f"{x_path.name} + {y_path.name}"}
            continue
        try:
            X, y = pd.read_csv(x_path), pd.read_csv(y_path)
            if list(X.columns) != SPLIT_FEATURES:
                raise ValueError(f"Unexpected feature schema in {x_path.name}: {list(X.columns)}")
            if list(y.columns) != ["Failure_Code"] or len(X) != len(y):
                raise ValueError(f"Feature/target files do not align for {name}")
            target = pd.to_numeric(y["Failure_Code"], errors="raise")
            if target.isna().any() or not np.isfinite(target.to_numpy(dtype=float)).all():
                raise ValueError(f"{name} targets contain missing or non-finite labels")
            if not np.equal(target.to_numpy(dtype=float), np.floor(target.to_numpy(dtype=float))).all():
                raise ValueError(f"{name} targets must be integer failure codes")
            unsupported = sorted(set(target.astype(int).unique()) - set(FAILURE_LABELS))
            if unsupported:
                raise ValueError(f"{name} targets contain unsupported classes: {unsupported}")
            missing_classes = sorted(set(FAILURE_LABELS) - set(target.astype(int).unique()))
            if missing_classes:
                raise ValueError(f"{name} is missing failure classes: {missing_classes}")
            numeric_X = X.apply(pd.to_numeric, errors="raise")
            if not np.isfinite(numeric_X.to_numpy(dtype=float)).all():
                raise ValueError(f"{name} features contain missing or non-finite values")
            distribution = {
                FAILURE_LABELS.get(int(k), str(k)): int(v)
                for k, v in y["Failure_Code"].value_counts().sort_index().items()
            }
            info[name] = {
                "exists": True,
                "path": f"{x_path.name} + {y_path.name}",
                "rows": int(len(X)),
                "columns": int(X.shape[1] + y.shape[1]),
                "features": int(X.shape[1]),
                "missing": int(X.isna().sum().sum() + y.isna().sum().sum()),
                "missing_values": int(X.isna().sum().sum() + y.isna().sum().sum()),
                "class_distribution": distribution,
            }
        except Exception as exc:
            info[name] = {"exists": True, "path": f"{x_path.name} + {y_path.name}", "error": str(exc)}
    info["schema"] = {"features": SPLIT_FEATURES, "feature_count": len(SPLIT_FEATURES), "target": "Failure_Code"}
    return info


def prepare_training_frame(df, reference_columns=None):
    if "Failure_Code" not in df.columns:
        raise ValueError("Failure_Code target column is required")
    target = pd.to_numeric(df["Failure_Code"], errors="raise")
    if target.isna().any() or not np.isfinite(target.to_numpy(dtype=float)).all():
        raise ValueError("Failure_Code contains missing or non-finite labels")
    if not np.equal(target.to_numpy(dtype=float), np.floor(target.to_numpy(dtype=float))).all():
        raise ValueError("Failure_Code labels must be integers")
    y = target.astype(int)
    unsupported = sorted(set(y.unique()) - set(FAILURE_LABELS))
    if unsupported:
        raise ValueError(f"Failure_Code contains unsupported classes: {unsupported}")
    X = df[SPLIT_FEATURES].copy()
    X = X.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Training features contain non-finite values")
    if reference_columns is not None:
        X = X.reindex(columns=reference_columns, fill_value=0)
    return X, y


def train_model_job(algorithm):
    global model, model_features, model_classes, model_error, model_metrics, training_status
    training_status = {"status": "TRAINING", "message": f"Training {algorithm}", "started_at": utc_now(), "finished_at": None}
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        from sklearn.tree import DecisionTreeClassifier

        train_x, train_y = DATA_DIR / "X_train.csv", DATA_DIR / "y_train.csv"
        val_x, val_y = DATA_DIR / "X_val.csv", DATA_DIR / "y_val.csv"
        if not all(path.exists() for path in (train_x, train_y, val_x, val_y)):
            raise FileNotFoundError("data/X_train.csv, y_train.csv, X_val.csv, and y_val.csv are required")
        train_df = pd.concat([pd.read_csv(train_x), pd.read_csv(train_y)], axis=1)
        val_df = pd.concat([pd.read_csv(val_x), pd.read_csv(val_y)], axis=1)
        if set(train_df["Failure_Code"].unique()) - set(range(5)):
            raise ValueError("Failure_Code contains unsupported classes")
        if list(pd.read_csv(train_x).columns) != list(pd.read_csv(val_x).columns):
            raise ValueError("Training and validation feature order differs")
        X_train, y_train = prepare_training_frame(train_df)
        X_val, y_val = prepare_training_frame(val_df, X_train.columns)
        expected_classes = set(FAILURE_LABELS)
        if set(y_train.unique()) != expected_classes:
            raise ValueError("Training data must contain all five supported failure classes")
        if set(y_val.unique()) != expected_classes:
            raise ValueError("Validation data must contain all five supported failure classes")

        alg = algorithm.upper()
        if alg == "DECISION_TREE":
            estimator = DecisionTreeClassifier(random_state=42, class_weight="balanced")
        elif alg == "LOGISTIC_REGRESSION":
            estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
        elif alg == "SVM":
            # Kernel SVC with probability=True is impractical on this large split.
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.svm import LinearSVC
            estimator = make_pipeline(StandardScaler(), CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=42), method="sigmoid", cv=3, n_jobs=-1))
        elif alg == "RANDOM_FOREST":
            estimator = RandomForestClassifier(n_estimators=200, max_depth=20, class_weight="balanced", random_state=42, n_jobs=-1)
        else:
            raise ValueError("algorithm must be RANDOM_FOREST, DECISION_TREE, LOGISTIC_REGRESSION, or SVM")

        estimator.fit(X_train, y_train)
        y_pred = estimator.predict(X_val)
        labels = sorted(list(set(y_train.tolist()) | set(y_val.tolist()) | set(y_pred.tolist())))
        metrics = {
            "id": str(uuid.uuid4()),
            "algorithm": alg,
            "training_date": utc_now(),
            "training_samples": int(len(X_train)),
            "validation_samples": int(len(X_val)),
            "features": list(X_train.columns),
            "model_metadata": {
                "estimator": type(estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator).__name__,
                "sklearn_version": __import__("sklearn").__version__,
                "feature_order": list(X_train.columns),
                "target": "Failure_Code",
                "train_file": "data/X_train.csv + data/y_train.csv",
                "validation_file": "data/X_val.csv + data/y_val.csv",
            },
            "classes": {str(k): FAILURE_LABELS.get(int(k), str(k)) for k in labels},
            "accuracy": round(float(accuracy_score(y_val, y_pred)), 4),
            "precision": round(float(precision_score(y_val, y_pred, average="weighted", zero_division=0)), 4),
            "recall": round(float(recall_score(y_val, y_pred, average="weighted", zero_division=0)), 4),
            "f1": round(float(f1_score(y_val, y_pred, average="weighted", zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(y_val, y_pred, labels=labels).tolist(),
            "confusion_labels": [FAILURE_LABELS.get(int(k), str(k)) for k in labels],
            "dataset": dataset_info(),
            "evaluation": "held-out validation split; estimator fitted only on X_train.csv/y_train.csv",
        }
        base_model = estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator
        importances = getattr(base_model, "feature_importances_", None)
        if importances is not None:
            pairs = sorted(zip(X_train.columns, importances), key=lambda item: float(item[1]), reverse=True)[:20]
            metrics["feature_importance"] = [{"feature": f, "importance": round(float(v), 6)} for f, v in pairs]
        else:
            metrics["feature_importance"] = []

        validate_model(estimator, list(X_train.columns))
        MODEL_PATH.parent.mkdir(exist_ok=True)
        temporary_model = MODEL_PATH.with_suffix(".joblib.tmp")
        joblib.dump(estimator, temporary_model)
        reloaded = joblib.load(temporary_model)
        validate_model(reloaded, list(X_train.columns))
        temporary_model.replace(MODEL_PATH)
        save_json(METRICS_PATH, metrics)
        with state_lock:
            model = reloaded
            model_features = list(X_train.columns)
            model_classes = labels
            model_metrics = metrics
            model_error = None
        conn = get_db()
        conn.execute(
            "INSERT INTO training_history (id, timestamp, algorithm, dataset_size, accuracy, precision, recall, f1, status, metrics) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (metrics["id"], metrics["training_date"], alg, int(len(X_train) + len(X_val)), metrics["accuracy"], metrics["precision"], metrics["recall"], metrics["f1"], "SUCCESS", json.dumps(metrics)),
        )
        conn.commit()
        conn.close()
        training_status = {"status": "SUCCESS", "message": "Training complete", "started_at": training_status["started_at"], "finished_at": utc_now()}
        log_activity("MODEL_TRAINED", f"{alg} trained successfully", {"accuracy": metrics["accuracy"], "f1": metrics["f1"]})
    except Exception as exc:
        training_status = {"status": "ERROR", "message": str(exc), "started_at": training_status.get("started_at"), "finished_at": utc_now()}
        logger.exception("Training failed")
        try:
            conn = get_db()
            conn.execute(
                "INSERT INTO training_history (id, timestamp, algorithm, dataset_size, accuracy, precision, recall, f1, status, metrics) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (str(uuid.uuid4()), training_status["finished_at"], algorithm, 0, None, None, None, None, "ERROR", json.dumps({"error": str(exc)})),
            )
            conn.commit()
            conn.close()
        except Exception:
            logger.exception("Could not persist failed training run")
        log_activity("MODEL_TRAINING_ERROR", "Model training failed", {"error": str(exc)})


@app.route("/api/train", methods=["POST"])
@app.route("/api/model-training", methods=["POST"])
def api_train():
    payload = request.get_json(silent=True) or {}
    algorithm = str(payload.get("algorithm", "RANDOM_FOREST")).upper().replace(" ", "_")
    if algorithm not in {"RANDOM_FOREST", "DECISION_TREE", "LOGISTIC_REGRESSION", "SVM"}:
        return jsonify({"success": False, "error": "Unsupported training algorithm"}), 400
    if not training_lock.acquire(blocking=False):
        return jsonify({"success": False, "error": "Training already in progress", "status": training_status}), 409
    training_status.update({"status": "TRAINING", "message": f"Training {algorithm}", "started_at": utc_now(), "finished_at": None})

    def runner():
        try:
            train_model_job(algorithm)
        finally:
            training_lock.release()

    threading.Thread(target=runner, daemon=True).start()
    return jsonify({"success": True, "message": "Training started", "status": training_status})


@app.route("/api/model-metrics")
def api_model_metrics():
    return jsonify({"success": True, "metrics": model_metrics, "training_status": training_status})


@app.route("/api/model-info")
def api_model_info():
    return jsonify(
        {
            "success": True,
            "ready": model is not None,
            "error": model_error,
            "model_name": type(model).__name__ if model is not None else None,
            "features": model_features,
            "classes": FAILURE_LABELS,
            "metrics": model_metrics if model is not None else {},
            "dataset": dataset_info(),
            "training_status": training_status,
            "training_error": training_status.get("message") if training_status.get("status") == "ERROR" else None,
        }
    )


@app.route("/api/feature-importance")
def api_feature_importance():
    importance = model_metrics.get("feature_importance", [])
    if not importance and model is not None and hasattr(model, "feature_importances_"):
        importance = [
            {"feature": f, "importance": round(float(v), 6)}
            for f, v in sorted(zip(model_features, model.feature_importances_), key=lambda item: float(item[1]), reverse=True)[:20]
        ]
    return jsonify({"success": True, "data": importance})


@app.route("/api/training-history")
def api_training_history():
    try:
        conn = get_db()
        rows = conn.execute("SELECT * FROM training_history ORDER BY timestamp DESC LIMIT 50").fetchall()
        conn.close()
        data = [dict(row) for row in rows]
        for row in data:
            row["metrics"] = json.loads(row.get("metrics") or "{}")
        return jsonify({"success": True, "data": data})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc), "data": []}), 500


@app.route("/api/dataset-info")
def api_dataset_info():
    return jsonify({"success": True, "data": dataset_info()})


@app.errorhandler(404)
def not_found(error):
    if request.path.startswith("/api/"):
        return jsonify({"success": False, "error": "API endpoint not found"}), 404
    return render_template("index.html"), 404


@app.errorhandler(500)
def server_error(error):
    logger.exception("Unhandled server error")
    if request.path.startswith("/api/"):
        return jsonify({"success": False, "error": "Internal server error"}), 500
    return render_template("index.html"), 500


def startup():
    global startup_complete
    if startup_complete:
        return
    with startup_lock:
        if startup_complete:
            return
        init_database()
        load_model()
        load_recent_history()
        rebuild_latest_from_history()
        load_recent_alerts()
        log_activity(
            "STARTUP",
            "PumpGuard AI server started",
            {
                "port": 5001,
                "pump_control_mode": settings.get("pump_control_mode", "ESP32_POLLING"),
            },
        )
        logger.info(
            "PumpGuard AI running on http://0.0.0.0:5001 | Pump control: %s",
            settings.get("pump_control_mode", "ESP32_POLLING"),
        )
        startup_complete = True


@app.before_request
def ensure_startup():
    startup()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
