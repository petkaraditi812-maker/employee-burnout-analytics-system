import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------------
# LOAD DATASET
# -----------------------------------

df = pd.read_csv("dataset/cleaned_employee_burnout.csv")

# -----------------------------------
# LOAD MODEL
# -----------------------------------

model = joblib.load("models/burnout_model.pkl")

# -----------------------------------
# PAGE TITLE
# -----------------------------------

st.title("AI-Powered Employee Burnout Analytics System")

st.write("HR Analytics & Burnout Prediction Dashboard")

# ===================================
# SIDEBAR
# ===================================

st.sidebar.header("Employee Input")

resource_allocation = st.sidebar.slider(
    "Resource Allocation",
    1,
    10,
    5
)

mental_fatigue = st.sidebar.slider(
    "Mental Fatigue Score",
    0.0,
    10.0,
    5.0
)

designation = st.sidebar.slider(
    "Designation Level",
    0,
    5,
    2
)

# ===================================
# PREDICTION SECTION
# ===================================

st.subheader("Burnout Prediction")

if st.button("Predict Burnout Risk"):

    input_data = [[
        resource_allocation,
        mental_fatigue,
        designation
    ]]

    prediction = model.predict(input_data)

    burnout_score = round(prediction[0], 2)

    st.subheader(f"Predicted Burn Rate: {burnout_score}")

    if burnout_score < 0.3:
        st.success("Low Burnout Risk")

    elif burnout_score < 0.6:
        st.warning("Medium Burnout Risk")

    else:
        st.error("High Burnout Risk")

# ===================================
# DATASET PREVIEW
# ===================================

st.subheader("Employee Dataset Preview")

st.dataframe(df.head())

# ===================================
# BURN RATE DISTRIBUTION
# ===================================

st.subheader("Burn Rate Distribution")

fig1, ax1 = plt.subplots(figsize=(8,5))

sns.histplot(df["Burn Rate"], bins=20, ax=ax1)

st.pyplot(fig1)

# ===================================
# MENTAL FATIGUE VS BURN RATE
# ===================================

st.subheader("Mental Fatigue vs Burn Rate")

fig2, ax2 = plt.subplots(figsize=(8,5))

sns.scatterplot(
    x="Mental Fatigue Score",
    y="Burn Rate",
    data=df,
    ax=ax2
)

st.pyplot(fig2)

# ===================================
# COMPANY TYPE ANALYSIS
# ===================================

st.subheader("Company Type Burnout Analysis")

fig3, ax3 = plt.subplots(figsize=(6,5))

sns.barplot(
    x="Company Type",
    y="Burn Rate",
    data=df,
    ax=ax3
)

st.pyplot(fig3)

# ===================================
# BULK CSV PREDICTION
# ===================================

st.subheader("Bulk Employee Burnout Prediction")

uploaded_file = st.file_uploader(
    "Upload Employee CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    upload_df = pd.read_csv(uploaded_file)

    st.write("Uploaded Dataset Preview")

    st.dataframe(upload_df.head())

    # -----------------------------------
    # REQUIRED COLUMNS
    # -----------------------------------

    required_columns = [
        "Resource Allocation",
        "Mental Fatigue Score",
        "Designation"
    ]

    # Check columns
    if all(col in upload_df.columns for col in required_columns):

        # Prediction
        predictions = model.predict(
            upload_df[required_columns]
        )

        # Add prediction column
        upload_df["Predicted Burn Rate"] = predictions

        # Risk category
        def classify_risk(value):

            if value < 0.3:
                return "Low Risk"

            elif value < 0.6:
                return "Medium Risk"

            else:
                return "High Risk"

        upload_df["Risk Level"] = upload_df[
            "Predicted Burn Rate"
        ].apply(classify_risk)

        # Display results
        st.subheader("Prediction Results")

        st.dataframe(upload_df)

        # Download button
        csv = upload_df.to_csv(index=False)

        st.download_button(
            label="Download Prediction Results",
            data=csv,
            file_name="burnout_predictions.csv",
            mime="text/csv"
        )

    else:

        st.error(
            "CSV must contain: Resource Allocation, Mental Fatigue Score, Designation"
        )

st.write("HR Analytics & Burnout Prediction Dashboard")

# ===================================
# DASHBOARD METRICS
# ===================================

st.subheader("Dashboard Metrics")

# Total employees
total_employees = len(df)

# Average burnout
avg_burn_rate = round(df["Burn Rate"].mean(), 2)

# Average fatigue
avg_fatigue = round(
    df["Mental Fatigue Score"].mean(),
    2
)

# High risk employees
high_risk = len(
    df[df["Burn Rate"] > 0.6]
)

# Create metric cards
col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Employees",
    total_employees
)

col2.metric(
    "Average Burn Rate",
    avg_burn_rate
)

col3.metric(
    "High Risk Employees",
    high_risk
)

col4.metric(
    "Average Fatigue Score",
    avg_fatigue
)

# ===================================
# CORRELATION HEATMAP
# ===================================

st.subheader("Burnout Analytics Heatmap")

# Select numeric columns
numeric_df = df.select_dtypes(include=["float64", "int64"])

# Create heatmap
fig4, ax4 = plt.subplots(figsize=(8,6))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    ax=ax4
)

st.pyplot(fig4)

# ===================================
# EMPLOYEE SEARCH
# ===================================

st.subheader("Employee Search")

employee_id = st.text_input(
    "Enter Employee ID"
)

if employee_id:

    result = df[
        df["Employee ID"].astype(str).str.contains(
            employee_id,
            case=False
        )
    ]

    if not result.empty:

        st.write("Employee Found")

        st.dataframe(result)

    else:

        st.error("Employee not found")