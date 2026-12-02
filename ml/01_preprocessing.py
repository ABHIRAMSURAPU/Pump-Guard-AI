import os
import pandas as pd


# ==========================================
# CONFIGURATION
# ==========================================

INPUT_FILE = "data/train.parquet"
OUTPUT_FILE = "data/processed_train.csv"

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

print("Loading dataset...")

df = pd.read_parquet(INPUT_FILE)

print("Original shape:", df.shape)


# ==========================================
# SELECT REQUIRED COLUMNS
# ==========================================

columns = FEATURES + [TARGET]

df = df[columns].copy()


# ==========================================
# HANDLE MISSING VALUES
# ==========================================

print("\nMissing values before cleaning:")
print(df.isnull().sum())

df = df.dropna()

print("\nShape after removing missing values:")
print(df.shape)


# ==========================================
# REMOVE INVALID VALUES
# ==========================================

df = df[
    (df["Phase1_Current"] >= 0) &
    (df["Stator_Temperature"] > -50) &
    (df["Motor_Speed"] >= 0)
]


# ==========================================
# SAVE PROCESSED DATA
# ==========================================

os.makedirs("data", exist_ok=True)

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n================================")
print("PREPROCESSING COMPLETE")
print("================================")

print("Saved:", OUTPUT_FILE)
print("Final shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFailure distribution:")
print(df[TARGET].value_counts().sort_index())