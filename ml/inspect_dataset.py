import pandas as pd

TRAIN_FILE = "data/train.parquet"
VAL_FILE = "data/val.parquet"

train = pd.read_parquet(TRAIN_FILE)
val = pd.read_parquet(VAL_FILE)

print("\n========================================")
print("        PREDICTIVE MAINTENANCE DATA")
print("========================================")

print("\nTRAIN SHAPE:")
print(train.shape)

print("\nVALIDATION SHAPE:")
print(val.shape)

print("\nCOLUMNS:")
for column in train.columns:
    print(" -", column)

print("\nFAILURE CODE DISTRIBUTION:")
print(train["Failure_Code"].value_counts().sort_index())

print("\nFIRST 5 ROWS:")
print(train.head())

print("\nDATA TYPES:")
print(train.dtypes)

print("\nMISSING VALUES:")
print(train.isnull().sum())