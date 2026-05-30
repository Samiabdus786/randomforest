import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split


st.set_page_config(
    page_title="Fish Weight Regressor",
    page_icon="F",
    layout="wide",
)

st.title("Fish Weight Regression")
st.markdown("Interactive Random Forest regression dashboard")


@st.cache_data
def load_data():
    return pd.read_csv("data/Fish.csv")


data = load_data()

os.makedirs("models", exist_ok=True)
MODEL_PATH = "models/random_forest_regressor.pkl"

target_col = "Weight"
feature_data = data.drop(columns=[target_col])
encoded_features = pd.get_dummies(feature_data, columns=["Species"], drop_first=False)
target = data[target_col]


@st.cache_resource
def load_or_train_model(features, y):
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        y,
        test_size=0.2,
        random_state=42,
    )

    params = {
        "n_estimators": [100, 200],
        "max_depth": [None, 5, 10, 15],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
    }

    grid = GridSearchCV(
        RandomForestRegressor(random_state=42),
        params,
        cv=5,
        scoring="r2",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    model = grid.best_estimator_
    joblib.dump(model, MODEL_PATH)
    return model


model = load_or_train_model(encoded_features, target)

X_train, X_test, y_train, y_test = train_test_split(
    encoded_features,
    target,
    test_size=0.2,
    random_state=42,
)

test_predictions = model.predict(X_test)
all_predictions = model.predict(encoded_features)

st.sidebar.header("Dashboard Controls")
show_heatmap = st.sidebar.checkbox("Show correlation heatmap", value=True)
show_distribution = st.sidebar.checkbox("Show weight distribution", value=True)
show_species_chart = st.sidebar.checkbox("Show species summary", value=True)

st.subheader("Dataset Overview")
overview_left, overview_right = st.columns([2, 1])

with overview_left:
    st.dataframe(data.head(), use_container_width=True)

with overview_right:
    st.metric("Rows", data.shape[0])
    st.metric("Columns", data.shape[1])
    st.metric("Species", data["Species"].nunique())

if show_species_chart:
    st.subheader("Average Weight by Species")
    species_summary = (
        data.groupby("Species", as_index=False)["Weight"]
        .mean()
        .sort_values("Weight", ascending=False)
    )
    fig = px.bar(
        species_summary,
        x="Species",
        y="Weight",
        title="Average Fish Weight by Species",
    )
    st.plotly_chart(fig, use_container_width=True)

if show_distribution:
    st.subheader("Weight Distribution")
    fig = px.histogram(data, x="Weight", nbins=25, title="Fish Weight Distribution")
    st.plotly_chart(fig, use_container_width=True)

if show_heatmap:
    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(data.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

st.subheader("Model Performance")
mae = mean_absolute_error(y_test, test_predictions)
mse = mean_squared_error(y_test, test_predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, test_predictions)

metric_one, metric_two, metric_three, metric_four = st.columns(4)
metric_one.metric("MAE", f"{mae:.2f}")
metric_two.metric("MSE", f"{mse:.2f}")
metric_three.metric("RMSE", f"{rmse:.2f}")
metric_four.metric("R2 Score", f"{r2:.4f}")

st.subheader("Actual vs Predicted Weight")
comparison = pd.DataFrame(
    {
        "Actual": target,
        "Predicted": all_predictions,
        "Species": data["Species"],
    }
)
fig = px.scatter(
    comparison,
    x="Actual",
    y="Predicted",
    color="Species",
    title="Actual vs Predicted Fish Weight",
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Feature Importance")
importance = pd.DataFrame(
    {
        "Feature": encoded_features.columns,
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

st.subheader("Predict Fish Weight")

input_values = {}
input_left, input_middle, input_right = st.columns(3)

with input_left:
    input_values["Species"] = st.selectbox(
        "Species",
        sorted(data["Species"].unique()),
    )
    input_values["Length1"] = st.number_input(
        "Length1",
        min_value=float(data["Length1"].min()),
        max_value=float(data["Length1"].max()),
        value=float(data["Length1"].mean()),
        step=0.1,
    )

with input_middle:
    input_values["Length2"] = st.number_input(
        "Length2",
        min_value=float(data["Length2"].min()),
        max_value=float(data["Length2"].max()),
        value=float(data["Length2"].mean()),
        step=0.1,
    )
    input_values["Length3"] = st.number_input(
        "Length3",
        min_value=float(data["Length3"].min()),
        max_value=float(data["Length3"].max()),
        value=float(data["Length3"].mean()),
        step=0.1,
    )

with input_right:
    input_values["Height"] = st.number_input(
        "Height",
        min_value=float(data["Height"].min()),
        max_value=float(data["Height"].max()),
        value=float(data["Height"].mean()),
        step=0.1,
    )
    input_values["Width"] = st.number_input(
        "Width",
        min_value=float(data["Width"].min()),
        max_value=float(data["Width"].max()),
        value=float(data["Width"].mean()),
        step=0.1,
    )

input_data = pd.DataFrame([input_values])
input_encoded = pd.get_dummies(input_data, columns=["Species"], drop_first=False)
input_encoded = input_encoded.reindex(columns=encoded_features.columns, fill_value=0)

if st.button("Predict Weight"):
    prediction = model.predict(input_encoded)[0]
    st.success(f"Predicted fish weight: {prediction:,.2f} g")

st.markdown("---")
st.caption("Built with Streamlit and Scikit-Learn")
