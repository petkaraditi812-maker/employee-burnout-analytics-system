import joblib

# -----------------------------------
# LOAD TRAINED MODEL
# -----------------------------------

model = joblib.load("models/burnout_model.pkl")

# -----------------------------------
# SAMPLE EMPLOYEE DATA
# -----------------------------------

# Format:
# [Resource Allocation, Mental Fatigue Score, Designation]

employee_data = [[5, 7.5, 3]]

# -----------------------------------
# PREDICT BURNOUT
# -----------------------------------

prediction = model.predict(employee_data)

# -----------------------------------
# SHOW RESULT
# -----------------------------------

print("Predicted Burn Rate:")

print(round(prediction[0], 2))