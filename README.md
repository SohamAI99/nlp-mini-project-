# Moodboard · Emotion Studio

A small, interactive Streamlit app for exploring emotion in text. It uses the project's `train.txt` dataset to train a TF-IDF + Logistic Regression classifier for six labels: **anger, fear, joy, love, sadness,** and **surprise**.

## Features

- Analyze a single message and view the top predicted emotion and model score.
- Upload CSV files with a `text` column or plain text files with one message per line; download predictions as CSV.
- Explore the label distribution and sample training sentences.
- Model training and dataset loading are cached for the session.

## Run locally

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install dependencies and start the app:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Keep `train.txt` in the project root beside `app.py`. The first run trains the model and can take a short while; later reruns use Streamlit's cache.

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository, including `app.py`, `train.txt`, `requirements.txt`, and `.streamlit/config.toml`.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app from that repository.
3. Set the main file path to `app.py` and deploy.

No secrets or external services are required. The model is trained when the app starts, so no generated model artifact needs to be committed.

## Dataset and model notes

The app expects semicolon-separated `text;emotion` rows in `train.txt`. It follows the notebook's text cleanup approach and trains Logistic Regression on TF-IDF features. The displayed accuracy uses a fixed 80/20 split with `random_state=42`; it is a benchmark, not a guarantee on new text. The model's probability scores are not calibrated and should not be treated as clinical or objective judgments.

## Project files

```text
.
├── .streamlit/
│   └── config.toml
├── app.py
├── requirements.txt
├── train.txt
└── README.md
```
