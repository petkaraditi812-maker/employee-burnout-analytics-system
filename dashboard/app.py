import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
from streamlit_option_menu import option_menu

# ===================================
# PAGE CONFIG
# ===================================

st.set_page_config(
    page_title="Employee Burnout Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===================================
# CUSTOM CSS
# ===================================

st.markdown("""
<style>

.main {
    background-color: #F3F4F6;
}

h1, h2, h3 {
    font-family: sans-serif;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stSidebar"] * {
    color: white;
}

.block-container {
    padding-top: 2rem;
    padding-left: 2rem;
    padding-right: 2rem;
}

</style>
""", unsafe_allow_html=True)

# ===================================
# LOAD DATASET
# ===================================

df = pd.read_csv(
    "dataset/cleaned_employee_burnout.csv"
)

# ===================================
# LOAD MODEL
# ===================================

model = joblib.load(
    "models/burnout_model.pkl"
)

# ===================================
# CORPORATE COLOR PALETTE
# ===================================

CORPORATE_COLORS = [
    "#1B2A4A",  # Dark navy
    "#2E4A7A",  # Medium navy
    "#4A6FA5",  # Steel blue
    "#6B8CBF",  # Light steel blue
    "#8FA8CC",  # Soft blue
    "#B0C4D8",  # Silver blue
    "#C8D6E5",  # Light gray-blue
]

# ===================================
# SIDEBAR
# ===================================

with st.sidebar:

    st.markdown("""
    <h2 style='text-align:center;'>
    HR Analytics
    </h2>
    """, unsafe_allow_html=True)

    selected = option_menu(
        "",
        [
            "Dashboard",
            "Prediction",
            "Analytics",
            "Reports"
        ],
        icons=[
            "house",
            "activity",
            "bar-chart",
            "file-earmark"
        ],
        menu_icon="cast",
        default_index=0
    )

    st.markdown("---")

    st.subheader("Employee Input")

    resource_allocation = st.slider(
        "Resource Allocation",
        1,
        10,
        5
    )

    mental_fatigue = st.slider(
        "Mental Fatigue Score",
        0.0,
        10.0,
        5.0
    )

    designation = st.slider(
        "Designation Level",
        0,
        5,
        2
    )

# ===================================
# DASHBOARD PAGE
# ===================================

if selected == "Dashboard":

    # -----------------------------------
    # HEADER
    # -----------------------------------

    st.markdown("""
    <h1 style='text-align:center; color:#111827;'>
    AI-Powered Employee Burnout Analytics
    </h1>
    """, unsafe_allow_html=True)

    st.markdown("""
    <p style='text-align:center;
              font-size:20px;
              color:gray;'>
    Enterprise HR Intelligence &
    Workforce Wellness Dashboard
    </p>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # -----------------------------------
    # KPI METRICS
    # -----------------------------------

    total_employees = len(df)

    avg_burn_rate = round(
        df["Burn Rate"].mean(),
        2
    )

    avg_fatigue = round(
        df["Mental Fatigue Score"].mean(),
        2
    )

    high_risk = len(
        df[df["Burn Rate"] > 0.6]
    )

    col1, col2, col3, col4 = st.columns(4)

    # -----------------------------------
    # Card 1
    # -----------------------------------

    with col1:

        st.markdown(f"""
        <div style="
        background:linear-gradient(
        135deg,#2563EB,#1D4ED8);
        padding:25px;
        border-radius:18px;
        color:white;
        text-align:center;
        ">

        <h3>Total Employees</h3>
        <h1>{total_employees}</h1>

        </div>
        """, unsafe_allow_html=True)

    # -----------------------------------
    # Card 2
    # -----------------------------------

    with col2:

        st.markdown(f"""
        <div style="
        background:linear-gradient(
        135deg,#14B8A6,#0F766E);
        padding:25px;
        border-radius:18px;
        color:white;
        text-align:center;
        ">

        <h3>Average Burn Rate</h3>
        <h1>{avg_burn_rate}</h1>

        </div>
        """, unsafe_allow_html=True)

    # -----------------------------------
    # Card 3
    # -----------------------------------

    with col3:

        st.markdown(f"""
        <div style="
        background:linear-gradient(
        135deg,#EF4444,#B91C1C);
        padding:25px;
        border-radius:18px;
        color:white;
        text-align:center;
        ">

        <h3>High Risk Employees</h3>
        <h1>{high_risk}</h1>

        </div>
        """, unsafe_allow_html=True)

    # -----------------------------------
    # Card 4
    # -----------------------------------

    with col4:

        st.markdown(f"""
        <div style="
        background:linear-gradient(
        135deg,#F59E0B,#D97706);
        padding:25px;
        border-radius:18px;
        color:white;
        text-align:center;
        ">

        <h3>Avg Fatigue Score</h3>
        <h1>{avg_fatigue}</h1>

        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ===================================
    # CHARTS
    # ===================================

    col5, col6 = st.columns(2)

    # -----------------------------------
    # Histogram
    # -----------------------------------

    with col5:

        fig1 = px.histogram(
            df,
            x="Burn Rate",
            nbins=30,
            title="Burn Rate Distribution",
            color_discrete_sequence=["#2563EB"]
        )

        fig1.update_layout(
            height=550,
            template="plotly_white"
        )

        st.plotly_chart(
            fig1,
            use_container_width=True
        )

    # -----------------------------------
    # Pie Chart
    # -----------------------------------

    with col6:

        fig2 = px.pie(
            df,
            names="Company Type",
            title="Company Type Distribution",
            hole=0.5
        )

        fig2.update_layout(
            height=550,
            template="plotly_white"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ===================================
    # AI INSIGHTS
    # ===================================

    st.subheader("AI Workforce Insights")

    col7, col8, col9 = st.columns(3)

    with col7:

        st.info("""
        ### Productivity Insight

        Employees with high fatigue
        scores show reduced
        productivity trends.
        """)

    with col8:

        st.warning("""
        ### Burnout Alert

        Several employees are
        approaching critical
        burnout thresholds.
        """)

    with col9:

        st.success("""
        ### HR Recommendation

        Introduce wellness
        initiatives and flexible
        work policies.
        """)

# ===================================
# PREDICTION PAGE
# ===================================

elif selected == "Prediction":

    st.title("Burnout Prediction System")

    st.subheader(
        "Predict Employee Burnout Risk"
    )

    if st.button("Predict Burnout Risk"):

        input_data = [[
            resource_allocation,
            mental_fatigue,
            designation
        ]]

        prediction = model.predict(
            input_data
        )

        burnout_score = round(
            prediction[0],
            2
        )

        st.subheader(
            f"Predicted Burn Rate: {burnout_score}"
        )

        if burnout_score < 0.3:

            st.success(
                "Low Burnout Risk"
            )

        elif burnout_score < 0.6:

            st.warning(
                "Medium Burnout Risk"
            )

        else:

            st.error(
                "High Burnout Risk"
            )

# ===================================
# ANALYTICS PAGE
# ===================================

elif selected == "Analytics":

    st.title("Employee Analytics Dashboard")

    col1, col2 = st.columns(2)

    # -----------------------------------
    # Scatter Plot
    # -----------------------------------

    with col1:

        fig3 = px.scatter(
            df,
            x="Mental Fatigue Score",
            y="Burn Rate",
            color="Burn Rate",
            title="Mental Fatigue vs Burn Rate"
        )

        fig3.update_layout(
            height=550,
            template="plotly_white"
        )

        st.plotly_chart(
            fig3,
            use_container_width=True
        )

    # -----------------------------------
    # Bar Chart — Corporate Color Theme
    # -----------------------------------

    with col2:

        # Build a color map dynamically based on
        # the unique Company Type values in your data
        company_types = df["Company Type"].unique().tolist()

        corporate_color_map = {
            company: CORPORATE_COLORS[i % len(CORPORATE_COLORS)]
            for i, company in enumerate(company_types)
        }

        fig4 = px.bar(
            df,
            x="Company Type",
            y="Burn Rate",
            color="Company Type",
            title="Company Burnout Analysis",
            text_auto=True,
            color_discrete_map=corporate_color_map  # ✅ Corporate colors applied
        )

        fig4.update_layout(
            height=550,
            template="plotly_white",
            plot_bgcolor="#F8FAFC",
            paper_bgcolor="#F8FAFC",
            font=dict(color="#1B2A4A"),
            title_font=dict(
                size=16,
                color="#1B2A4A"
            ),
            legend=dict(
                bgcolor="rgba(255,255,255,0.8)",
                bordercolor="#C8D6E5",
                borderwidth=1
            )
        )

        fig4.update_traces(
            marker_line_color="#1B2A4A",
            marker_line_width=1.2
        )

        st.plotly_chart(
            fig4,
            use_container_width=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ===================================
    # HEATMAP
    # ===================================

    st.subheader("Correlation Heatmap")

    numeric_df = df.select_dtypes(
        include=["float64", "int64"]
    )

    fig5, ax5 = plt.subplots(
        figsize=(4, 2)
    )

    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap="coolwarm",
        ax=ax5
    )

    st.pyplot(fig5, use_container_width=True)

# ===================================
# REPORTS PAGE
# ===================================

elif selected == "Reports":

    st.title("Employee Reports & Search")

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    st.markdown("---")

    # ===================================
    # EMPLOYEE SEARCH
    # ===================================

    st.subheader("Employee Search")

    employee_id = st.text_input(
        "Enter Employee ID"
    )

    if employee_id:

        result = df[
            df["Employee ID"]
            .astype(str)
            .str.contains(
                employee_id,
                case=False
            )
        ]

        if not result.empty:

            st.success(
                "Employee Found"
            )

            st.dataframe(result)

        else:

            st.error(
                "Employee not found"
            )

    st.markdown("---")

    # ===================================
    # BULK PREDICTION
    # ===================================

    st.subheader(
        "Bulk Employee Burnout Prediction"
    )

    uploaded_file = st.file_uploader(
        "Upload Employee CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        upload_df = pd.read_csv(
            uploaded_file
        )

        st.dataframe(
            upload_df.head()
        )

        required_columns = [
            "Resource Allocation",
            "Mental Fatigue Score",
            "Designation"
        ]

        if all(
            col in upload_df.columns
            for col in required_columns
        ):

            predictions = model.predict(
                upload_df[
                    required_columns
                ]
            )

            upload_df[
                "Predicted Burn Rate"
            ] = predictions

            def classify_risk(value):

                if value < 0.3:
                    return "Low Risk"

                elif value < 0.6:
                    return "Medium Risk"

                else:
                    return "High Risk"

            upload_df["Risk Level"] = (
                upload_df[
                    "Predicted Burn Rate"
                ].apply(classify_risk)
            )

            st.subheader(
                "Prediction Results"
            )

            st.dataframe(upload_df)

            csv = upload_df.to_csv(
                index=False
            )

            st.download_button(
                label="Download Results",
                data=csv,
                file_name="burnout_predictions.csv",
                mime="text/csv"
            )

        else:

            st.error("""
            CSV must contain:
            - Resource Allocation
            - Mental Fatigue Score
            - Designation
            """)