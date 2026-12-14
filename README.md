# CampusPulse-AI

**AI-Powered College Feedback and Complaint Intelligence System**

CampusPulse-AI is a full-stack Machine Learning web application built with **Python**, **Streamlit**, **Scikit-learn**, **SQLite**, and **Plotly**. It allows college students to submit academic or campus facility feedback (with optional anonymity), automatically classifies **Sentiment** and **Complaint Category** using trained **TF-IDF + Logistic Regression** pipelines, and empowers administrators with a secure analytics dashboard.

---

## Key Features

### Student Portal (`pages/1_Student_Portal.py`)
- Submit feedback with optional **Anonymous Mode** (redacts name & email before storage).
- Input validation for student name, email format, department, and meaningful feedback length.
- Automatic real-time **Sentiment Analysis** (`Positive`, `Negative`, `Neutral`) and **Category Classification** across 8 campus domains (`Academics`, `Faculty`, `Infrastructure`, `Library`, `Hostel`, `Canteen`, `Transportation`, `Administration`).
- Instant prediction confidence scores and probability breakdown bars.

### Machine Learning Engine (`train_model.py`, `predict.py`, `utils/preprocessing.py`)
- Text normalization preserving negation words (`not`, `no`, `never`) for accurate sentiment polarity.
- Leak-free `scikit-learn` `Pipeline` combining `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` and `LogisticRegression`.
- Reproducible stratified train/test split (`75% / 25%`, `random_state=42`) on a balanced **480-sample** labeled dataset (`data/feedback_dataset.csv`).
- Trained models and evaluation report persisted via **Joblib** inside `models/`.

### Admin Intelligence Dashboard (`pages/2_Admin_Dashboard.py`)
- Password-protected login backed by Streamlit Secrets (`.streamlit/secrets.toml`) and constant-time comparison (`hmac.compare_digest`).
- Real-time KPI cards (Total, Pending, Resolved, Negative, Positive/Neutral, average AI confidence).
- Interactive **Plotly** charts: Category breakdown, Sentiment distribution, Department volume, and Daily/Monthly trends.
- Priority issue hotspots & urgent open negative complaint ranking.
- Multi-criteria sidebar filters, keyword search, ticket status updates (`Open`, `In Review`, `Resolved`), and filtered **CSV export**.

---

## Project Architecture

```text
CampusPulse/
├── .streamlit/
│   ├── config.toml               # Navy blue & purple SaaS theme
│   ├── secrets.toml              # Local admin credentials (gitignored)
│   └── secrets.toml.example      # Safe template for deployment
├── data/
│   ├── feedback_dataset.csv      # 480 balanced labeled samples
│   └── campuspulse.db            # Local SQLite database (gitignored)
├── models/
│   ├── sentiment_pipeline.joblib # Trained Sentiment TF-IDF + Logistic Regression pipeline
│   ├── category_pipeline.joblib  # Trained Category TF-IDF + Logistic Regression pipeline
│   └── model_metrics.json        # Saved evaluation metrics & dataset limitations
├── pages/
│   ├── 1_Student_Portal.py       # Student complaint submission & instant AI result page
│   └── 2_Admin_Dashboard.py      # Authenticated analytics, ticket status & CSV export
├── utils/
│   ├── __init__.py
│   ├── analytics.py              # KPI aggregations & Plotly figure builders
│   ├── preprocessing.py          # Text cleaning & input validation
│   └── ui.py                     # Shared SaaS CSS cards, hero banner & sidebar brand
├── .gitignore
├── app.py                        # Main Streamlit landing page & live campus snapshot
├── database.py                   # Parameterized SQLite persistence & ML-backed demo seeding
├── predict.py                    # Model loading & inference with confidence scores
├── requirements.txt              # Project dependencies
├── train_model.py                # Reproducible training & evaluation script
└── README.md
```

---

## Model Evaluation Summary

Evaluated on the held-out stratified test split (`120` test rows / `360` train rows, `random_state=42`):

| Model | Test Accuracy | Weighted Precision | Weighted Recall | Weighted F1 | 5-Fold Train CV F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Sentiment Classifier** | 74.17% | 74.23% | 74.17% | 74.15% | 76.01% (+/- 2.32%) |
| **Category Classifier** | 86.67% | 87.01% | 86.67% | 86.67% | 85.15% (+/- 2.72%) |

### Dataset Limitations
- Curated educational dataset (`480` samples) built for a college mini-project baseline.
- Trained on short, single-topic English sentences; sarcasm, regional slang, or multi-topic complaints can reduce prediction confidence.
- In production, the classifier should be periodically retrained on verified, anonymized campus submissions.

---

## Local Setup & Execution

```powershell
# 1. Create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure local admin credentials
Copy-Item .streamlit\secrets.toml.example .streamlit\secrets.toml
# Edit .streamlit\secrets.toml with your chosen username and password

# 4. (Optional) Retrain ML models from scratch
python train_model.py

# 5. Launch the Streamlit application
streamlit run app.py
```

---

## Deploying to Streamlit Community Cloud

1. Push the repository to GitHub (`.gitignore` automatically excludes `.venv/`, `*.db`, and `.streamlit/secrets.toml`).
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
3. Select your GitHub repository, branch (`main`), and set **Main file path** to `app.py`.
4. Open **Advanced settings -> Secrets** and paste:
   ```toml
   [admin]
   username = "admin"
   password = "your-strong-password"
   ```
5. Click **Deploy**.

### Database Persistence Note on Streamlit Cloud
Streamlit Community Cloud runs apps inside ephemeral containers whose local filesystem resets when the app restarts or sleeps. On startup, `app.py` initializes SQLite and seeds `14` ML-analyzed demo records so dashboards always render cleanly. For permanent multi-user persistence in production, replace the SQLite connection in `database.py` with a managed cloud database such as **PostgreSQL (Supabase / Neon)** or **Turso (libSQL)**.
