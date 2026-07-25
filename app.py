import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from evidently import Dataset, DataDefinition
from evidently.presets import DataDriftPreset
from evidently import Report

# Page config
st.set_page_config(
    page_title="AI Model Risk Monitor",
    page_icon="🤖",
    layout="wide"
)

# Title
st.title("🤖 AI Model Risk Monitor")
st.subheader("Upload your dataset and monitor model health instantly")
st.divider()

# Sidebar
st.sidebar.title("⚙️ Controls")
uploaded_file = st.sidebar.file_uploader("Upload CSV Dataset", type="csv")
target_col = st.sidebar.text_input("Target Column Name", value="default.payment.next.month")

if uploaded_file is None:
    st.info("👈 Upload a CSV file from the sidebar to get started")
    st.stop()

# Load data
df = pd.read_csv(uploaded_file)
st.success(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# Show preview
with st.expander("📋 Dataset Preview"):
    st.dataframe(df.head())

st.divider()

# Check target column exists
if target_col not in df.columns:
    st.error(f"Column '{target_col}' not found. Please check the target column name.")
    st.stop()

# Prepare data
drop_cols = [target_col]
if "age_group" in df.columns:
    drop_cols.append("age_group")
if "ID" in df.columns:
    drop_cols.append("ID")

X = df.drop(drop_cols, axis=1)
y = df[target_col]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Train model
with st.spinner("🔄 Training model..."):
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

st.success("✅ Model trained successfully!")
st.divider()

# ── TAB LAYOUT ──
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Model Performance",
    "🌊 Drift Detection",
    "⚖️ Bias Analysis",
    "🎯 Risk Score"
])

# ── TAB 1: MODEL PERFORMANCE ──
with tab1:
    st.header("Model Performance")

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    col1, col2, col3 = st.columns(3)

    report = classification_report(y_test, y_pred, output_dict=True)
    accuracy = report["accuracy"] * 100
    recall = report["1"]["recall"] * 100
    auc = roc_auc_score(y_test, y_prob)

    col1.metric("Accuracy", f"{accuracy:.1f}%")
    col2.metric("Defaulter Recall", f"{recall:.1f}%")
    col3.metric("AUC-ROC", f"{auc:.3f}")

    # Confusion Matrix
    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Predicted Pay", "Predicted Default"],
                yticklabels=["Actual Pay", "Actual Default"], ax=ax)
    plt.tight_layout()
    st.pyplot(fig)

# ── TAB 2: DRIFT DETECTION ──
with tab2:
    st.header("Drift Detection")

    with st.spinner("🔄 Running drift analysis..."):
        data_definition = DataDefinition()
        reference_dataset = Dataset.from_pandas(X_train, data_definition=data_definition)
        current_dataset = Dataset.from_pandas(X_test, data_definition=data_definition)

        drift_report = Report(metrics=[DataDriftPreset()])
        drift_eval = drift_report.run(reference_dataset, current_dataset)
        drift_dict = drift_eval.dict()

        drifted_count = int(drift_dict["metrics"][0]["value"]["count"])
        total_cols = X_train.shape[1]
        drift_share = drift_dict["metrics"][0]["value"]["share"] * 100

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Columns", total_cols)
    col2.metric("Drifted Columns", drifted_count)
    col3.metric("Drift Share", f"{drift_share:.1f}%")

    # Drift risk level
    if drift_share < 20:
        st.success("🟢 LOW DRIFT RISK — Data is stable")
    elif drift_share < 50:
        st.warning("🟡 MEDIUM DRIFT RISK — Monitor closely")
    else:
        st.error("🔴 HIGH DRIFT RISK — Retrain model immediately")

    # Drift chart
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(["Drift Share"], [drift_share],
           color="green" if drift_share < 20 else "orange" if drift_share < 50 else "red")
    ax.axhline(y=20, color="orange", linestyle="--", label="Medium Risk (20%)")
    ax.axhline(y=50, color="red", linestyle="--", label="High Risk (50%)")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Drift %")
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig)

# ── TAB 3: BIAS ANALYSIS ──
with tab3:
    st.header("Bias Analysis by Age Group")

    X_test_analysis = X_test.copy()
    X_test_analysis["actual"] = y_test.values
    X_test_analysis["predicted"] = y_pred

    if "AGE" in X_test_analysis.columns:
        bins = [20, 30, 40, 50, 60, 80]
        labels = ["20s", "30s", "40s", "50s", "60s+"]
        X_test_analysis["age_group"] = pd.cut(
            X_test_analysis["AGE"], bins=bins, labels=labels
        )

        age_bias = []
        for age_group in labels:
            mask = X_test_analysis["age_group"] == age_group
            actual = X_test_analysis[mask]["actual"]
            predicted = X_test_analysis[mask]["predicted"]
            defaulters = actual.sum()
            if defaulters == 0:
                continue
            caught = ((actual == 1) & (predicted == 1)).sum()
            recall = caught / defaulters * 100
            age_bias.append({"Age Group": age_group, "Recall %": round(recall, 1)})

        age_bias_df = pd.DataFrame(age_bias)

        fig, ax = plt.subplots(figsize=(8, 4))
        colors = ["green" if r > 38 else "orange" if r > 33 else "red"
                  for r in age_bias_df["Recall %"]]
        ax.bar(age_bias_df["Age Group"], age_bias_df["Recall %"], color=colors)
        ax.axhline(y=age_bias_df["Recall %"].mean(), color="blue",
                   linestyle="--", label=f'Average: {age_bias_df["Recall %"].mean():.1f}%')
        ax.set_ylim(0, 60)
        ax.set_ylabel("Recall %")
        ax.set_title("Model Recall by Age Group")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)

        st.dataframe(age_bias_df)
    else:
        st.warning("AGE column not found in dataset")

# ── TAB 4: RISK SCORE ──
with tab4:
    st.header("🎯 Overall Risk Score")

    # Calculate scores
    age_recalls = [r["Recall %"] for r in age_bias] if "AGE" in X_test_analysis.columns else [50]
    age_gap = max(age_recalls) - min(age_recalls)
    bias_score = min(age_gap / 20 * 100, 100)
    performance_score = 100 - recall
    overall_risk = (drift_share * 0.4) + (bias_score * 0.4) + (performance_score * 0.2)

    # Big risk score display
    col1, col2, col3 = st.columns(3)
    col1.metric("Drift Score", f"{drift_share:.1f}/100")
    col2.metric("Bias Score", f"{bias_score:.1f}/100")
    col3.metric("Overall Risk", f"{overall_risk:.1f}/100")

    if overall_risk < 30:
        st.success("🟢 LOW RISK — Model is healthy and fair")
    elif overall_risk < 60:
        st.warning("🟡 MEDIUM RISK — Monitor closely, review bias metrics")
    else:
        st.error("🔴 HIGH RISK — Immediate action required")

    # Risk gauge chart
    fig, ax = plt.subplots(figsize=(8, 4))
    categories = ["Drift Score", "Bias Score", "Performance Score", "Overall Risk"]
    values = [drift_share, bias_score, performance_score, overall_risk]
    colors = ["green" if v < 30 else "orange" if v < 60 else "red" for v in values]
    ax.bar(categories, values, color=colors)
    ax.axhline(y=30, color="orange", linestyle="--", label="Medium Risk (30)")
    ax.axhline(y=60, color="red", linestyle="--", label="High Risk (60)")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Score")
    ax.set_title("Complete Risk Profile")
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig)

st.divider()
st.caption("AI Model Risk Monitor — Built for transparency and fairness in AI systems")