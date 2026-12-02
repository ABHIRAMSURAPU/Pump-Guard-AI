import joblib
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_FILE = "models/pump_fault_model.joblib"


# ============================================================
# FAILURE CODE NAMES
# ============================================================

FAILURE_NAMES = {
    0: "NORMAL",
    1: "BEARING WEAR",
    2: "WINDING INSULATION DEGRADATION",
    3: "IMPELLER DAMAGE / CAVITATION",
    4: "MULTI-FAULT"
}


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading ML model...")

model = joblib.load(MODEL_FILE)

EXPECTED_FEATURES = [
    "Phase1_Current", "Stator_Temperature", "Motor_Speed",
    "Vibration_X", "Vibration_Y", "Vibration_Z",
]
actual_features = list(getattr(model, "feature_names_in_", []))
if actual_features != EXPECTED_FEATURES:
    raise RuntimeError(
        f"Model feature schema mismatch: expected {EXPECTED_FEATURES}, got {actual_features}"
    )

print("Model loaded successfully.")


# ============================================================
# GET SENSOR VALUES
# ============================================================

print("\n==========================================")
print("       ESP32 PUMP SENSOR INPUT")
print("==========================================")

temperature = float(
    input("Temperature (°C): ")
)

current = float(
    input("Current (A): ")
)

rpm = float(
    input("RPM: ")
)

vibration_x = float(
    input("Vibration X: ")
)

vibration_y = float(
    input("Vibration Y: ")
)

vibration_z = float(
    input("Vibration Z: ")
)


# ============================================================
# CREATE INPUT DATAFRAME
# ============================================================

input_data = pd.DataFrame([
    {
        "Phase1_Current": current,
        "Stator_Temperature": temperature,
        "Motor_Speed": rpm,
        "Vibration_X": vibration_x,
        "Vibration_Y": vibration_y,
        "Vibration_Z": vibration_z
    }
])


# ============================================================
# PREDICTION
# ============================================================

prediction = model.predict(input_data)[0]

probabilities = model.predict_proba(input_data)[0]
if (
    not np.isfinite(probabilities).all()
    or np.any(probabilities < 0)
    or np.any(probabilities > 1)
    or not np.isclose(probabilities.sum(), 1.0, atol=1e-6, rtol=0)
):
    raise RuntimeError("Model returned invalid predict_proba() values")


# ============================================================
# GET PREDICTED NAME
# ============================================================

status = FAILURE_NAMES.get(
    int(prediction),
    "UNKNOWN"
)


# ============================================================
# DISPLAY SENSOR DATA
# ============================================================

print("\n==========================================")
print("             SENSOR VALUES")
print("==========================================")

print(
    f"Temperature : {temperature:.2f} °C"
)

print(
    f"Current     : {current:.3f} A"
)

print(
    f"RPM         : {rpm:.2f}"
)

print(
    f"Vibration X : {vibration_x:.4f}"
)

print(
    f"Vibration Y : {vibration_y:.4f}"
)

print(
    f"Vibration Z : {vibration_z:.4f}"
)


# ============================================================
# DISPLAY PREDICTION
# ============================================================

print("\n==========================================")
print("           PUMP HEALTH RESULT")
print("==========================================")

print(
    f"Failure Code : {prediction}"
)

print(
    f"Condition    : {status}"
)


# ============================================================
# CONFIDENCE
# ============================================================

confidence = max(probabilities) * 100

print(
    f"Confidence   : {confidence:.2f}%"
)


# ============================================================
# ALL PROBABILITIES
# ============================================================

print("\n==========================================")
print("       PREDICTION PROBABILITIES")
print("==========================================")

for class_id, probability in zip(
    model.classes_,
    probabilities
):

    class_name = FAILURE_NAMES.get(
        int(class_id),
        "UNKNOWN"
    )

    print(
        f"{int(class_id)} - "
        f"{class_name:35s}: "
        f"{probability * 100:.2f}%"
    )


print("\n==========================================")
