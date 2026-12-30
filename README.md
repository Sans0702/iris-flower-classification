# Iris Flower Classification (Streamlit)

A small machine-learning classification project that uses the built-in Iris dataset. It compares Logistic Regression, Decision Tree, Random Forest, and a tuned Random Forest; selects the best test-accuracy model; saves it with Joblib; and provides a browser-based prediction interface.

## Files
- `app.py` — complete Streamlit application
- `requirements.txt` — Python dependencies

## Deploy on Streamlit Community Cloud
1. Create a **public** GitHub repository.
2. Upload `app.py` and `requirements.txt` to the repository root.
3. Sign in at https://share.streamlit.io/ with GitHub and authorize access to the repository.
4. Choose **Create app**, select the repository, branch (`main`), and main file path (`app.py`), then click **Deploy**.
5. Streamlit Community Cloud will build the app and provide a public `*.streamlit.app` URL.

The app trains the models on its first startup; no separate dataset or model file needs to be uploaded.
