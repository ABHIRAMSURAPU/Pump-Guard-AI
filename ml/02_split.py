import os
import pandas as pd


# ==========================================
# FILES
# ==========================================

TRAIN_FILE = "data/processed_train.csv"
VAL_FILE = "data/val.parquet"

TRAIN_OUTPUT = "data/X_train.csv"
Y_TRAIN_OUTPUT = "data/y_train.csv"

VAL_OUTPUT = "data/X_val.csv"
Y_VAL_OUTPUT = "data/y_val.csv"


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
# LOAD DATA
# ==========================================

train = pd.read_csv(TRAIN_FILE)
val = pd.read_parquet(VAL_FILE)

val = val[FEATURES + [TARGET]].copy()
val = val.dropna()


# ==========================================
# TRAIN DATA
# ==========================================

X_train = train[FEATURES]
y_train = train[[TARGET]]


# ==========================================
# VALIDATION DATA
# ==========================================

X_val = val[FEATURES]
y_val = val[[TARGET]]


# ==========================================
# SAVE
# ==========================================

os.makedirs("data", exist_ok=True)

X_train.to_csv(
    TRAIN_OUTPUT,
    index=False
)

y_train.to_csv(
    Y_TRAIN_OUTPUT,
    index=False
)

X_val.to_csv(
    VAL_OUTPUT,
    index=False
)

y_val.to_csv(
    Y_VAL_OUTPUT,
    index=False
)


# ==========================================
# SUMMARY
# ==========================================

print("\n================================")
print("DATA SPLIT COMPLETE")
print("================================")

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

print("\nX_train:", X_train.shape)
print("y_train:", y_train.shape)

print("\nX_val:", X_val.shape)
print("y_val:", y_val.shape)

print("\nTraining classes:")
print(y_train[TARGET].value_counts().sort_index())

print("\nValidation classes:")
print(y_val[TARGET].value_counts().sort_index())