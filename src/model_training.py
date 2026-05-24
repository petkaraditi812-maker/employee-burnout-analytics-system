import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

import joblib

# -----------------------------------
# LOAD CLEANED DATASET
# -----------------------------------

df = pd.read_csv("dataset/cleaned_employee_burnout.csv")

# -----------------------------------
# SELECT FEATURES
# -----------------------------------

X = df[
    [
        "Resource Allocation",
        "Mental Fatigue Score",
        "Designation"
    ]
]

# Target variable
y = df["Burn Rate"]

# -----------------------------------
# TRAIN TEST SPLIT
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------------
# CREATE MODEL
# -----------------------------------

model = RandomForestRegressor()

# Train model
model.fit(X_train, y_train)

# -----------------------------------
# PREDICTIONS
# -----------------------------------

predictions = model.predict(X_test)

# -----------------------------------
# MODEL EVALUATION
# -----------------------------------

error = mean_absolute_error(y_test, predictions)

print("MODEL TRAINED SUCCESSFULLY!")

print("\nMean Absolute Error:")
print(error)

# -----------------------------------
# SAVE MODEL
# -----------------------------------

joblib.dump(model, "models/burnout_model.pkl")

print("\nModel saved successfully!")