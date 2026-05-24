import pandas as pd

# Load dataset
df = pd.read_csv("dataset/train (1).csv")

print("FIRST 5 ROWS:")
print(df.head())

# Missing values before cleaning
print("\nMISSING VALUES BEFORE CLEANING:")
print(df.isnull().sum())

# Remove rows where Burn Rate is missing
df = df.dropna(subset=["Burn Rate"])

# Fill missing numerical values using mean
df["Resource Allocation"] = df["Resource Allocation"].fillna(
    df["Resource Allocation"].mean()
)

df["Mental Fatigue Score"] = df["Mental Fatigue Score"].fillna(
    df["Mental Fatigue Score"].mean()
)

# Check missing values after cleaning
print("\nMISSING VALUES AFTER CLEANING:")
print(df.isnull().sum())

# Final dataset shape
print("\nFINAL DATASET SHAPE:")
print(df.shape)

# Save cleaned dataset
df.to_csv("dataset/cleaned_employee_burnout.csv", index=False)

print("\nCleaned dataset saved successfully!")