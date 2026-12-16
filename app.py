
import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="GPA Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# ==========================================
# NAVY AND TEAL THEME
# ==========================================

st.markdown("""
<style>
:root {
    --navy: #0E1020;
    --navy-light: #171B30;
    --teal: #1598B5;
    --teal-hover: #087F9D;
    --orange: #E58A16;
    --green: #079B78;
    --page: #F7F8FA;
    --surface: #FFFFFF;
    --text: #20283A;
    --muted: #697386;
    --border: #E2E6EC;
}

.stApp {
    background-color: var(--page);
    color: var(--text);
}

[data-testid="stHeader"] {
    background-color: var(--page);
}

[data-testid="stSidebar"] {
    background-color: var(--navy);
    border-right: 1px solid #252A40;
}

[data-testid="stSidebar"] * {
    color: #F5F7FB;
}

h1, h2, h3, h4, p, label,
[data-testid="stMarkdownContainer"] {
    color: var(--text);
}

h1, h2, h3 {
    font-weight: 750;
}

div[data-testid="stMetric"] {
    background-color: var(--surface);
    border: 1px solid var(--border);
    padding: 20px;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] {
    color: var(--muted);
}

div[data-testid="stMetricValue"] {
    color: var(--teal);
}

.stButton > button,
.stFormSubmitButton > button {
    background-color: var(--teal);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 22px;
    font-weight: bold;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: var(--teal-hover);
    color: white;
    border: none;
}

div[data-baseweb="input"] input,
div[data-baseweb="select"] > div,
div[data-baseweb="textarea"] textarea {
    background-color: var(--surface);
    color: var(--text);
    border-color: var(--border);
}

[data-testid="stSlider"] [role="slider"] {
    background-color: var(--teal);
}

[data-testid="stSlider"] [data-testid="stTickBar"] {
    background-color: var(--teal);
}

hr {
    border-color: var(--border);
}

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background-color: var(--surface);
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD DATA AND MODELS
# ==========================================

@st.cache_data
def load_dataset():
    path = os.path.join(BASE_DIR, "Student_performance_data.csv")
    return pd.read_csv(path) if os.path.exists(path) else None


@st.cache_resource
def load_models():
    gpa_path = os.path.join(MODEL_DIR, "gpa_model.pkl")
    grade_path = os.path.join(MODEL_DIR, "grade_model.pkl")
    metadata_path = os.path.join(MODEL_DIR, "metadata.json")

    if not all(os.path.exists(p) for p in [
        gpa_path, grade_path, metadata_path
    ]):
        return None

    return {
        "gpa": joblib.load(gpa_path),
        "grade": joblib.load(grade_path),
        "metadata": json.load(open(metadata_path))
    }


df = load_dataset()
models = load_models()

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.markdown("# 🎓 GPA Predictor")
    st.caption("AI-POWERED STUDENT ANALYTICS")
    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "GPA Prediction",
            "Data Analytics",
            "Model Performance",
            "About"
        ]
    )

    st.markdown("---")
    st.caption("MACHINE LEARNING PROJECT")
    st.caption("Black × Red Edition")


# ==========================================
# CHECK MODEL AVAILABILITY
# ==========================================

if df is None:
    st.error(
        "Dataset not found. Place Student_performance_data.csv "
        "next to app.py."
    )
    st.stop()

if models is None:
    st.warning(
        "Models are not trained yet. Run train_model.py first."
    )
    st.stop()

metadata = models["metadata"]
gpa_model = models["gpa"]
grade_model = models["grade"]

# Value labels (from the public Kaggle dataset documentation - verify against your source)
GENDER = {0: "Male", 1: "Female"}
ETHNICITY = {
    0: "Caucasian",
    1: "African American",
    2: "Asian",
    3: "Other"
}
PARENT_EDU = {
    0: "None",
    1: "High School",
    2: "Some College",
    3: "Bachelor's",
    4: "Higher"
}
SUPPORT = {
    0: "None",
    1: "Low",
    2: "Moderate",
    3: "High",
    4: "Very High"
}
YES_NO = {0: "No", 1: "Yes"}

GRADE_LABELS = {
    0: "A",
    1: "B",
    2: "C",
    3: "D",
    4: "F"
}

# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.title("Student Performance Dashboard")
    st.caption("Monitor academic performance and machine learning insights.")

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Student Records", f"{len(df):,}")
    col2.metric("Features", len(metadata["features"]))
    col3.metric("Regression Models", len(metadata["regression_results"]))
    col4.metric("Classification Models", len(metadata["classification_results"]))

    st.markdown("## Machine Learning Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Best GPA Prediction Model")
        st.success(metadata["best_regression_model"])

        best_reg = next(
            x for x in metadata["regression_results"]
            if x["Model"] == metadata["best_regression_model"]
        )

        st.metric("Test R²", f"{best_reg['Test R2']:.4f}")
        st.metric("Mean Absolute Error", f"{best_reg['MAE']:.4f}")

    with col2:
        st.markdown("### Best Grade Classification Model")
        st.success(metadata["best_classification_model"])

        best_clf = next(
            x for x in metadata["classification_results"]
            if x["Model"] == metadata["best_classification_model"]
        )

        st.metric("Test Accuracy", f"{best_clf['Test Accuracy']:.2%}")
        st.metric("F1 Score", f"{best_clf['F1 Score']:.4f}")

    st.markdown("---")
    st.markdown("## GPA Distribution")

    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor("#19191F")
    ax.set_facecolor("#19191F")

    ax.hist(
        df["GPA"],
        bins=25,
        color="#1598B5",
        edgecolor="#0B0B0F"
    )
    ax.set_xlabel("GPA", color="white")
    ax.set_ylabel("Students", color="white")
    ax.tick_params(colors="white")

    st.pyplot(fig)
    plt.close(fig)


# ==========================================
# GPA PREDICTION
# ==========================================

elif page == "GPA Prediction":

    st.title("GPA Prediction")
    st.caption("Enter student information to generate an AI-powered prediction.")

    st.markdown("---")

    with st.form("prediction_form"):

        st.subheader("Student Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Age", 15, 18, 17)
            gender = st.selectbox(
                "Gender",
                list(GENDER),
                format_func=GENDER.get
            )
            ethnicity = st.selectbox(
                "Ethnicity",
                list(ETHNICITY),
                format_func=ETHNICITY.get
            )

        with col2:
            parental_education = st.selectbox(
                "Parental Education",
                list(PARENT_EDU),
                index=2,
                format_func=PARENT_EDU.get
            )
            study_time = st.slider(
                "Weekly Study Hours",
                0.0,
                20.0,
                10.0
            )
            absences = st.number_input(
                "Number of Absences",
                0,
                30,
                4
            )

        with col3:
            parental_support = st.selectbox(
                "Parental Support",
                list(SUPPORT),
                index=2,
                format_func=SUPPORT.get
            )
            tutoring = st.selectbox(
                "Tutoring",
                list(YES_NO),
                format_func=YES_NO.get
            )
            extracurricular = st.selectbox(
                "Extracurricular Activities",
                list(YES_NO),
                format_func=YES_NO.get
            )

        st.subheader("Additional Activities")

        col1, col2, col3 = st.columns(3)

        with col1:
            sports = st.selectbox(
                "Sports",
                list(YES_NO),
                format_func=YES_NO.get
            )

        with col2:
            music = st.selectbox(
                "Music",
                list(YES_NO),
                format_func=YES_NO.get
            )

        with col3:
            volunteering = st.selectbox(
                "Volunteering",
                list(YES_NO),
                format_func=YES_NO.get
            )

        submitted = st.form_submit_button(
            "PREDICT GPA",
            use_container_width=True
        )

    if submitted:

        student = pd.DataFrame([{
            "Age": age,
            "Gender": gender,
            "Ethnicity": ethnicity,
            "ParentalEducation": parental_education,
            "StudyTimeWeekly": study_time,
            "Absences": absences,
            "Tutoring": tutoring,
            "ParentalSupport": parental_support,
            "Extracurricular": extracurricular,
            "Sports": sports,
            "Music": music,
            "Volunteering": volunteering
        }])[metadata["features"]]

        predicted_gpa = float(
            np.clip(gpa_model.predict(student)[0], 0, 4)
        )

        predicted_grade = int(grade_model.predict(student)[0])
        grade_letter = GRADE_LABELS[predicted_grade]

        st.markdown("---")
        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Predicted GPA",
                f"{predicted_gpa:.2f} / 4.00"
            )

        with col2:
            st.metric("Predicted Grade", grade_letter)

        if predicted_gpa >= 3.5:
            st.success("Excellent predicted academic performance!")
        elif predicted_gpa >= 3.0:
            st.success("Good predicted academic performance.")
        elif predicted_gpa >= 2.0:
            st.warning("Moderate predicted academic performance.")
        else:
            st.error(
                "The model predicts that this student may need "
                "additional academic support."
            )

        st.caption(
            "These are model estimates based on the supplied dataset, "
            "not guaranteed academic results."
        )


# ==========================================
# DATA ANALYTICS
# ==========================================

elif page == "Data Analytics":

    st.title("Data Analytics")
    st.caption("Explore student records and discover performance patterns.")

    st.markdown("---")

    st.subheader("Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("GPA Distribution")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(df["GPA"], bins=25, color="#1598B5")
    ax.set_xlabel("GPA")
    ax.set_ylabel("Number of Students")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Study Time vs GPA")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.scatter(
        df["StudyTimeWeekly"],
        df["GPA"],
        alpha=0.5,
        color="#1598B5"
    )
    ax.set_xlabel("Weekly Study Time")
    ax.set_ylabel("GPA")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Absences vs GPA")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.scatter(
        df["Absences"],
        df["GPA"],
        alpha=0.5,
        color="#1598B5"
    )
    ax.set_xlabel("Absences")
    ax.set_ylabel("GPA")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Correlation Heatmap")

    numeric_df = df.select_dtypes(include="number").drop(
        columns=["StudentID"],
        errors="ignore"
    )

    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )
    st.pyplot(fig)
    plt.close(fig)


# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("Model Performance")
    st.caption("Compare regression and classification algorithms.")

    st.markdown("---")

    st.subheader("Regression Models")

    reg_df = pd.DataFrame(metadata["regression_results"])
    st.dataframe(reg_df, use_container_width=True)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(
        reg_df["Model"],
        reg_df["Test R2"],
        color="#1598B5"
    )
    ax.set_ylabel("Test R²")
    ax.set_ylim(0, 1)
    plt.xticks(rotation=15)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Classification Models")

    clf_df = pd.DataFrame(metadata["classification_results"])
    st.dataframe(clf_df, use_container_width=True)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(
        clf_df["Model"],
        clf_df["Test Accuracy"],
        color="#1598B5"
    )
    ax.set_ylabel("Test Accuracy")
    ax.set_ylim(0, 1)
    plt.xticks(rotation=15)
    st.pyplot(fig)
    plt.close(fig)

    st.info(
        f"Selected GPA model: {metadata['best_regression_model']}"
    )

    st.info(
        f"Selected grade model: {metadata['best_classification_model']}"
    )


# ==========================================
# ABOUT
# ==========================================

elif page == "About":

    st.title("About GPA Predictor")

    st.markdown(f"""
    ### AI-Powered Student Performance Prediction

    GPA Predictor is a machine learning application designed
    to estimate student academic performance using educational
    and behavioral data.

    ### Machine Learning Algorithms

    **Regression**
    - Linear Regression
    - Decision Tree Regressor
    - Random Forest Regressor

    **Classification**
    - Logistic Regression
    - Decision Tree Classifier
    - Random Forest Classifier

    ### Dataset Information

    - Student records: {len(df):,}
    - Prediction target: GPA
    - Classification target: Grade Class
    - Regression evaluation: R², MAE, RMSE
    - Classification evaluation: Accuracy, Precision, Recall, F1

    ### Technology

    - Python
    - Streamlit
    - Pandas
    - Scikit-learn
    - Matplotlib
    - Seaborn
    """)

    st.markdown("""
    ### Limitations

    - Absences are by far the strongest predictor, so predictions mostly
    reflect attendance.
    - Grade classes are derived from GPA, and the rare A class is predicted
    poorly (see Model Performance).
    - Trained on one dataset; do not use for real decisions about students.
    """)

    st.markdown("---")
    st.caption("GPA Predictor | Machine Learning Project")
