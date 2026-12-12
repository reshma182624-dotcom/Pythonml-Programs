import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

# ---------------------------------
# PROJECT FOLDER PATH
# ---------------------------------

BASE_DIR = Path(__file__).resolve().parent

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# ---------------------------------
# CUSTOM CSS
# ---------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #f3f6fb;
}
h1 {
    color: #15365a;
    font-size: 36px;
    font-weight: bold;
}
h2, h3 {
    color: #1c4d78;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #dce5f0;
}
[data-testid="stSidebar"] {
    background-color: #15365a;
}
[data-testid="stSidebar"] * {
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------
# LOAD PROJECT FILES
# ---------------------------------

required_files = [
    "model_results.csv",
    "confusion_matrix.csv",
    "scaler.pkl",
    "pca.pkl",
    "svm_model.pkl"
]

missing_files = [
    file for file in required_files
    if not (BASE_DIR / file).is_file()
]

if missing_files:
    st.error("Required project files are missing:")
    for file in missing_files:
        st.write(f"- {file}")
    st.info(
        "Please upload all required files into the "
        "Credit_Card_Fraud_QML folder in GitHub."
    )
    st.stop()

# Load CSV files using absolute paths
results = pd.read_csv(BASE_DIR / "model_results.csv")
cm = pd.read_csv(BASE_DIR / "confusion_matrix.csv")

# Load trained Classical SVM model files
scaler = joblib.load(BASE_DIR / "scaler.pkl")
pca = joblib.load(BASE_DIR / "pca.pkl")
svm_model = joblib.load(BASE_DIR / "svm_model.pkl")

# ---------------------------------
# SIDEBAR MENU
# ---------------------------------

st.sidebar.title("PROJECT MENU")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Model Comparison",
        "Confusion Matrix",
        "About Project",
        "Fraud Prediction"
    ]
)

# ---------------------------------
# MAIN HEADING
# ---------------------------------

st.title("Credit Card Fraud Detection")
st.subheader("Using Quantum Machine Learning (QSVM)")
st.divider()

# ---------------------------------
# PAGE 1: DASHBOARD
# ---------------------------------

if page == "Dashboard":

    st.header("Project Dashboard")

    st.subheader("Classical SVM")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Accuracy",
        f"{results.iloc[0]['Accuracy']*100:.2f}%"
    )

    c2.metric(
        "Precision",
        f"{results.iloc[0]['Precision']*100:.2f}%"
    )

    c3.metric(
        "Recall",
        f"{results.iloc[0]['Recall']*100:.2f}%"
    )

    c4.metric(
        "F1 Score",
        f"{results.iloc[0]['F1 Score']*100:.2f}%"
    )

    st.subheader("Quantum SVM")

    q1, q2, q3, q4 = st.columns(4)

    q1.metric(
        "Accuracy",
        f"{results.iloc[1]['Accuracy']*100:.2f}%"
    )

    q2.metric(
        "Precision",
        f"{results.iloc[1]['Precision']*100:.2f}%"
    )

    q3.metric(
        "Recall",
        f"{results.iloc[1]['Recall']*100:.2f}%"
    )

    q4.metric(
        "F1 Score",
        f"{results.iloc[1]['F1 Score']*100:.2f}%"
    )

    st.divider()

    st.subheader("Accuracy Comparison")

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.bar(results["Model"], results["Accuracy"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Classical SVM vs Quantum SVM")
    ax.grid(axis="y", alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)

# ---------------------------------
# PAGE 2: MODEL COMPARISON
# ---------------------------------

elif page == "Model Comparison":

    st.header("Model Performance Comparison")

    st.dataframe(
        results,
        use_container_width=True
    )

    metric = st.selectbox(
        "Select Metric",
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "PR-AUC"
        ]
    )

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.bar(results["Model"], results[metric])
    ax.set_ylim(0, 1)
    ax.set_ylabel(metric)
    ax.set_title(metric + " Comparison")
    ax.grid(axis="y", alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)

# ---------------------------------
# PAGE 3: CONFUSION MATRIX
# ---------------------------------

elif page == "Confusion Matrix":

    st.header("Confusion Matrix Analysis")

    classical = cm[
        ["Classical_Genuine", "Classical_Fraud"]
    ].values

    quantum = cm[
        ["Quantum_Genuine", "Quantum_Fraud"]
    ].values

    col1, col2 = st.columns(2)

    col1.subheader("Classical SVM")

    col1.dataframe(
        pd.DataFrame(
            classical,
            index=["Actual Genuine", "Actual Fraud"],
            columns=["Predicted Genuine", "Predicted Fraud"]
        )
    )

    col2.subheader("Quantum SVM")

    col2.dataframe(
        pd.DataFrame(
            quantum,
            index=["Actual Genuine", "Actual Fraud"],
            columns=["Predicted Genuine", "Predicted Fraud"]
        )
    )

# ---------------------------------
# PAGE 4: ABOUT PROJECT
# ---------------------------------

elif page == "About Project":

    st.header("About the Project")

    st.subheader("Objective")

    st.write(
        "To detect genuine and fraudulent credit card transactions "
        "using classical and quantum machine learning."
    )

    st.subheader("Algorithms")

    st.write("1. Classical Support Vector Machine (SVM)")
    st.write("2. Quantum Support Vector Machine (QSVM)")

    st.subheader("Technologies")

    st.write(
        "Python, Pandas, Scikit-learn, Qiskit and Streamlit"
    )

    st.subheader("Dataset Information")

    st.write("Total Samples: 100")
    st.write("Genuine Transactions: 50")
    st.write("Fraud Transactions: 50")
    st.write("Training Samples: 80")
    st.write("Testing Samples: 20")

    st.subheader("Methodology")

    st.write("1. Dataset Collection")
    st.write("2. Data Preprocessing")
    st.write("3. Feature Scaling")
    st.write("4. Principal Component Analysis")
    st.write("5. Classical SVM Training")
    st.write("6. Quantum Kernel Calculation")
    st.write("7. QSVM Classification")
    st.write("8. Performance Evaluation")

    st.warning(
        "This is an experimental academic project. "
        "Results are preliminary and based on a small balanced sample."
    )

# ---------------------------------
# PAGE 5: FRAUD PREDICTION
# ---------------------------------

elif page == "Fraud Prediction":

    st.header("Credit Card Fraud Prediction")

    st.write(
        "Upload a transaction CSV file to identify "
        "genuine and fraudulent transactions."
    )

    st.info(
        "Upload a CSV containing the 30 original transaction features: "
        "Time, V1 to V28, and Amount."
    )

    uploaded_file = st.file_uploader(
        "Upload Transaction CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            input_df = pd.read_csv(uploaded_file)

            # Remove Class column if present
            if "Class" in input_df.columns:
                input_df = input_df.drop(columns=["Class"])

            # Required feature columns
            feature_columns = (
                ["Time"] +
                [f"V{i}" for i in range(1, 29)] +
                ["Amount"]
            )

            # Check missing columns
            missing_columns = [
                col for col in feature_columns
                if col not in input_df.columns
            ]

            if missing_columns:

                st.error(
                    "Required columns are missing: "
                    + ", ".join(missing_columns)
                )

            else:

                # Arrange columns in correct order
                input_df = input_df[feature_columns]

                # Convert values into numeric format
                input_df = input_df.apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                if input_df.isnull().values.any():

                    st.error(
                        "CSV contains missing or non-numeric values. "
                        "Please correct the file and upload again."
                    )

                else:

                    # Preprocessing
                    scaled_data = scaler.transform(input_df)

                    reduced_data = pca.transform(scaled_data)

                    # Classical SVM Prediction
                    predictions = svm_model.predict(reduced_data)

                    # Display Results
                    st.divider()
                    st.subheader("Prediction Results")

                    genuine_count = int(
                        (predictions == 0).sum()
                    )

                    fraud_count = int(
                        (predictions == 1).sum()
                    )

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Genuine Transactions",
                        genuine_count
                    )

                    col2.metric(
                        "Fraudulent Transactions",
                        fraud_count
                    )

                    # Pie Chart
                    st.subheader("Transaction Distribution")

                    if genuine_count + fraud_count > 0:

                        fig, ax = plt.subplots(figsize=(6, 5))

                        ax.pie(
                            [genuine_count, fraud_count],
                            labels=["Genuine", "Fraud"],
                            autopct="%1.1f%%",
                            startangle=90,
                            explode=(0, 0.08)
                        )

                        ax.set_title(
                            "Genuine vs Fraudulent Transactions"
                        )

                        ax.axis("equal")

                        st.pyplot(fig)
                        plt.close(fig)

                    # Prediction Table
                    prediction_results = input_df.copy()

                    prediction_results["Prediction"] = [
                        "Genuine" if p == 0 else "Fraud"
                        for p in predictions
                    ]

                    st.subheader("Transaction Prediction Details")

                    st.dataframe(
                        prediction_results,
                        use_container_width=True
                    )

                    # Download Results
                    csv_data = prediction_results.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="Download Prediction Results",
                        data=csv_data,
                        file_name="fraud_prediction_results.csv",
                        mime="text/csv"
                    )

                    st.success(
                        "Prediction Completed Successfully!"
                    )

        except Exception as e:

            st.error(
                f"Error while processing file: {e}"
            )

# ---------------------------------
# FOOTER
# ---------------------------------

st.divider()

st.caption(
    "Credit Card Fraud Detection | Quantum Machine Learning"
)