import os
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier


# ==========================================
# FILES
# ==========================================

X_TRAIN_FILE = "data/X_train.csv"
Y_TRAIN_FILE = "data/y_train.csv"

MODEL_FILE = "models/pump_fault_model.joblib"


# ==========================================
# FEATURES
# ==========================================

FEATURES = [
    "Phase1_Current",
    "Stator_Temperature",
    "Motor_Speed",
    "Vibration_X",
    "Vibration_Y",
    "Vibration_Z"
]

TARGET = "Failure_Code"


# ==========================================
# LOAD TRAINING DATA
# ==========================================

print("Loading training data...")

X_train = pd.read_csv(X_TRAIN_FILE)
y_train = pd.read_csv(Y_TRAIN_FILE)


# ==========================================
# TRAIN MODEL
# ==========================================

print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=2,
    min_samples_leaf=1,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train,
    y_train[TARGET]
)


# ==========================================
# SAVE MODEL
# ==========================================

os.makedirs(
    "models",
    exist_ok=True
)

joblib.dump(
    model,
    MODEL_FILE
)


# ==========================================
# FEATURE IMPORTANCE
# ==========================================

print("\n================================")
print("FEATURE IMPORTANCE")
print("================================")

for feature, importance in zip(
    FEATURES,
    model.feature_importances_
):
    print(
        f"{feature:25s} : {importance:.4f}"
    )


# ==========================================
# COMPLETE
# ==========================================

print("\n================================")
print("TRAINING COMPLETE")
print("================================")

print("Model saved:")
print(MODEL_FILE)