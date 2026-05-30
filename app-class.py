import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split


st.set_page_config(
    page_title="Wine Quality Classifier",
    page_icon="W",
    layout="wide",
)

st.title("Wine Quality Classification")
st.markdown("Interactive Random Forest classification dashboard")


@st.cache_data
def load_data():
    data = pd.read_csv("data/WineQT.csv")
    return data.drop(columns=["Id"], errors="ignore")


data = load_data()

os.makedirs("models", exist_ok=True)
MODEL_PATH = "models/random_forest_classifier.pkl"

target_col = "quality"
X = data.drop(columns=[target_col])
y = data[target_col]


@st.cache_resource
def load_or_train_model(features, target):
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)

    stratify_target = target if target.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=stratify_target,
    )

    params = {
        "n_estimators": [100, 200],
        "max_depth": [None, 5, 10, 15],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
    }

    grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        params,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    model = grid.best_estimator_
    joblib.dump(model, MODEL_PATH)
    return model


model = load_or_train_model(X, y)

stratify_target = y if y.value_counts().min() >= 2 else None
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=stratify_target,
)

test_predictions = model.predict(X_test)
all_predictions = model.predict(X)

st.sidebar.header("Dashboard Controls")
show_heatmap = st.sidebar.checkbox("Show correlation heatmap", value=True)
show_distribution = st.sidebar.checkbox("Show quality distribution", value=True)
show_confusion = st.sidebar.checkbox("Show confusion matrix", value=True)

st.subheader("Dataset Overview")
overview_left, overview_right = st.columns([2, 1])

with overview_left:
    st.dataframe(data.head(), use_container_width=True)

with overview_right:
    st.metric("Rows", data.shape[0])
    st.metric("Columns", data.shape[1])
    st.metric("Quality Classes", y.nunique())

if show_distribution:
    st.subheader("Wine Quality Distribution")
    counts = data[target_col].value_counts().sort_index().reset_index()
    counts.columns = ["quality", "count"]
    fig = px.bar(counts, x="quality", y="count", title="Records by Quality")
    st.plotly_chart(fig, use_container_width=True)

if show_heatmap:
    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(11, 7))
    sns.heatmap(data.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

st.subheader("Model Performance")
accuracy = accuracy_score(y_test, test_predictions)

metric_one, metric_two, metric_three = st.columns(3)
metric_one.metric("Accuracy", f"{accuracy:.3f}")
metric_two.metric("Training Rows", X_train.shape[0])
metric_three.metric("Test Rows", X_test.shape[0])

report = classification_report(y_test, test_predictions, output_dict=True, zero_division=0)
report_df = pd.DataFrame(report).transpose()
st.dataframe(report_df, use_container_width=True)

if show_confusion:
    st.subheader("Confusion Matrix")
    labels = sorted(y.unique())
    matrix = confusion_matrix(y_test, test_predictions, labels=labels)
    fig = px.imshow(
        matrix,
        x=labels,
        y=labels,
        text_auto=True,
        labels={"x": "Predicted", "y": "Actual", "color": "Count"},
        title="Actual vs Predicted Quality",
    )
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Feature Importance")
importance = pd.DataFrame(
    {
        "Feature": X.columns,
        "Importance": model.feature_importances_,
    }
).sort_values("Importance", ascending=False)

fig = px.bar(
    importance,
    x="Importance",
    y="Feature",
    orientation="h",
    title="Random Forest Feature Importance",
)
fig.update_layout(yaxis={"categoryorder": "total ascending"})
st.plotly_chart(fig, use_container_width=True)

st.subheader("Predict Wine Quality")

input_values = {}
columns = st.columns(3)
for index, feature in enumerate(X.columns):
    series = X[feature]
    min_value = float(series.min())
    max_value = float(series.max())
    mean_value = float(series.mean())
    step = 1.0 if pd.api.types.is_integer_dtype(series) else 0.01

    with columns[index % 3]:
        input_values[feature] = st.number_input(
            feature,
            min_value=min_value,
            max_value=max_value,
            value=mean_value,
            step=step,
        )

input_data = pd.DataFrame([input_values]).reindex(columns=X.columns)

if st.button("Predict Quality"):
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    probability_df = pd.DataFrame(
        {
            "Quality": model.classes_,
            "Probability": probabilities,
        }
    )

    st.success(f"Predicted wine quality: {prediction}")
    st.plotly_chart(
        px.bar(probability_df, x="Quality", y="Probability", title="Class Probability"),
        use_container_width=True,
    )

st.markdown("---")
st.caption("Built with Streamlit and Scikit-Learn")
