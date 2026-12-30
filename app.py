import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Iris Flower Classification", page_icon="🌸", layout="wide")
st.title("🌸 Iris Flower Classification")
st.write("Predict an Iris flower species from four measurements using machine learning.")
st.info("Academic demonstration project. Predictions are for learning purposes only.")

@st.cache_resource
def train_models():
    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
    }

    trained = {}
    rows = []
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        trained[name] = model
        pred = model.predict(X_test)
        rows.append({"Algorithm": name, "Accuracy": accuracy_score(y_test, pred)})

    tuning = GridSearchCV(
        RandomForestClassifier(random_state=42),
        {"n_estimators": [50, 100], "max_depth": [None, 3, 5]},
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
    )
    tuning.fit(X_train, y_train)
    trained["Tuned Random Forest"] = tuning.best_estimator_
    tuned_pred = tuning.best_estimator_.predict(X_test)
    rows.append({
        "Algorithm": "Tuned Random Forest",
        "Accuracy": accuracy_score(y_test, tuned_pred),
    })

    scores = pd.DataFrame(rows).sort_values("Accuracy", ascending=False).reset_index(drop=True)
    best_name = scores.loc[0, "Algorithm"]
    best_model = trained[best_name]

    # Save the selected model as a Joblib file in the app environment.
    joblib.dump(best_model, "iris_model.pkl")

    return iris, X_test, y_test, scores, best_name, best_model, tuning.best_params_

with st.spinner("Training and comparing the models for the first time..."):
    iris, X_test, y_test, scores, best_name, best_model, best_params = train_models()

st.subheader("1. Algorithm comparison")
st.dataframe(scores.style.format({"Accuracy": "{:.2%}"}), use_container_width=True)
chart_data = scores.set_index("Algorithm")[["Accuracy"]]
st.bar_chart(chart_data)
st.success(f"Selected model: {best_name}")
st.write("Best Random Forest parameters found by GridSearchCV:", best_params)

st.subheader("2. Predict a flower species")
st.caption("Enter the flower measurements in centimetres.")
col1, col2 = st.columns(2)
with col1:
    sepal_length = st.number_input("Sepal length (cm)", min_value=4.0, max_value=8.0, value=5.1, step=0.1)
    sepal_width = st.number_input("Sepal width (cm)", min_value=2.0, max_value=5.0, value=3.5, step=0.1)
with col2:
    petal_length = st.number_input("Petal length (cm)", min_value=1.0, max_value=7.0, value=1.4, step=0.1)
    petal_width = st.number_input("Petal width (cm)", min_value=0.1, max_value=3.0, value=0.2, step=0.1)

if st.button("Predict species", type="primary"):
    sample = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=iris.feature_names,
    )
    predicted_class = int(best_model.predict(sample)[0])
    st.success(f"Predicted species: **{iris.target_names[predicted_class].title()}**")

st.subheader("3. Model evaluation")
y_pred = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
metric1, metric2 = st.columns(2)
with metric1:
    st.metric("Test accuracy", f"{accuracy_score(y_test, y_pred):.2%}")
with metric2:
    st.metric("Test records", len(y_test))
st.write("Confusion matrix (rows = actual, columns = predicted):")
st.dataframe(pd.DataFrame(cm, index=iris.target_names, columns=iris.target_names), use_container_width=True)

st.subheader("4. Download the saved model")
model_buffer = io.BytesIO()
joblib.dump(best_model, model_buffer)
st.download_button(
    label="Download iris_model.pkl",
    data=model_buffer.getvalue(),
    file_name="iris_model.pkl",
    mime="application/octet-stream",
)
st.caption("The selected model is also saved as iris_model.pkl while the app runs.")

with st.expander("Classification report"):
    st.text(classification_report(y_test, y_pred, target_names=iris.target_names))

st.divider()
st.caption("Built with Python, Scikit-learn, Pandas, Joblib and Streamlit.")
