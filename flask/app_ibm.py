import os
import json
import urllib.request
import urllib.parse
from datetime import datetime
from pathlib import Path

from flask import Flask, render_template, request, redirect, session, url_for
import pandas as pd
import xgboost as xgb
import pickle
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "fraud.db"
FRAUD_THRESHOLD = float(os.getenv("FRAUD_THRESHOLD", "0.85"))
RISKY_TYPES = {"CASH_OUT", "TRANSFER"}
MAX_RESULTS = int(os.getenv("TXN_MAX_RESULTS", "200"))

MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "local").lower()
IBM_API_KEY = os.getenv("IBM_API_KEY")
IBM_SCORING_URL = os.getenv("IBM_SCORING_URL")


def load_local_model():
    model_path_pkl = BASE_DIR / "payments.pkl"
    model_path_json = BASE_DIR / "payments.json"

    if model_path_pkl.exists():
        with open(model_path_pkl, "rb") as file:
            return pickle.load(file)

    if model_path_json.exists():
        model = xgb.XGBClassifier()
        model.load_model(str(model_path_json))
        return model

    raise FileNotFoundError(
        "Model file not found. Expected payments.pkl or payments.json in the flask/ directory."
    )


def get_iam_token(api_key):
    url = "https://iam.cloud.ibm.com/identity/token"
    data = urllib.parse.urlencode({
        "apikey": api_key,
        "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
    }).encode()

    request_obj = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded"}
    )

    with urllib.request.urlopen(request_obj) as response:
        payload = json.loads(response.read().decode())
    return payload["access_token"]


def predict_with_ibm(values, feature_names):
    if not IBM_API_KEY or not IBM_SCORING_URL:
        raise RuntimeError(
            "IBM prediction not configured. Set IBM_API_KEY and IBM_SCORING_URL."
        )

    token = get_iam_token(IBM_API_KEY)

    payload = {
        "input_data": [
            {
                "fields": feature_names,
                "values": [values]
            }
        ]
    }

    request_obj = urllib.request.Request(
        IBM_SCORING_URL,
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json"
        }
    )

    with urllib.request.urlopen(request_obj) as response:
        result = json.loads(response.read().decode())

    predictions = result.get("predictions") or []
    if not predictions:
        raise RuntimeError("IBM scoring response missing predictions.")

    values_block = predictions[0].get("values") or predictions[0].get("prediction")
    if not values_block:
        raise RuntimeError("IBM scoring response missing values.")

    first = values_block[0]
    if isinstance(first, list):
        pred_value = first[0]
    else:
        pred_value = first

    return int(round(float(pred_value)))


# LOAD DATASET (for dashboard)
data_path = BASE_DIR.parent / "data" / "PS_20174392719_1491204439457_log.csv"
df = pd.read_csv(data_path)

# LABEL CLASSES (for input type mapping)
TYPE_CLASSES = sorted(df["type"].astype(str).str.upper().unique().tolist())
TYPE_TO_INT = {name: idx for idx, name in enumerate(TYPE_CLASSES)}
INT_TO_TYPE = {idx: name for name, idx in TYPE_TO_INT.items()}

FEATURE_NAMES = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]


def encode_type(value):
    if value is None:
        raise ValueError("Missing transaction type.")

    text = str(value).strip()
    if text == "":
        raise ValueError("Transaction type cannot be empty.")

    # If it's already numeric, accept it.
    try:
        return float(text)
    except ValueError:
        pass

    normalized = text.upper()
    if normalized not in TYPE_TO_INT:
        raise ValueError(
            f"Unknown transaction type '{text}'. Expected one of: "
            + ", ".join(TYPE_CLASSES)
        )

    return float(TYPE_TO_INT[normalized])


def parse_features(form):
    if all(name in form for name in FEATURE_NAMES):
        values = []
        for name in FEATURE_NAMES:
            raw = form.get(name, "")
            if name == "type":
                values.append(encode_type(raw))
            else:
                if str(raw).strip() == "":
                    raise ValueError(f"Missing value for '{name}'.")
                values.append(float(raw))
        return values

    raw_values = list(form.values())
    if len(raw_values) != len(FEATURE_NAMES):
        raise ValueError(
            f"Expected {len(FEATURE_NAMES)} inputs, but received {len(raw_values)}."
        )

    values = []
    for idx, raw in enumerate(raw_values):
        name = FEATURE_NAMES[idx]
        if name == "type":
            values.append(encode_type(raw))
        else:
            values.append(float(raw))
    return values


def build_form_values(form):
    return {
        "step": form.get("step", ""),
        "type": form.get("type", ""),
        "amount": form.get("amount", ""),
        "oldbalanceOrg": form.get("oldbalanceOrg", ""),
        "newbalanceOrig": form.get("newbalanceOrig", ""),
        "oldbalanceDest": form.get("oldbalanceDest", ""),
        "newbalanceDest": form.get("newbalanceDest", ""),
    }


def decode_type(value):
    try:
        idx = int(round(float(value)))
    except (TypeError, ValueError):
        return str(value)
    return INT_TO_TYPE.get(idx, str(value))


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_email TEXT,
            step REAL,
            type REAL,
            amount REAL,
            oldbalanceOrg REAL,
            newbalanceOrig REAL,
            oldbalanceDest REAL,
            newbalanceDest REAL,
            prediction INTEGER,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("PRAGMA table_info(audit_logs)")
    columns = [row[1] for row in cursor.fetchall()]
    if "user_email" not in columns:
        cursor.execute("ALTER TABLE audit_logs ADD COLUMN user_email TEXT")

    conn.commit()
    conn.close()


init_db()


def fetch_audit_logs(limit=50, user_email=None):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    if user_email:
        cursor.execute("""
            SELECT timestamp, type, amount, prediction
            FROM audit_logs
            WHERE user_email = ?
            ORDER BY id DESC
            LIMIT ?
        """, (user_email, limit))
    else:
        cursor.execute("""
            SELECT timestamp, type, amount, prediction
            FROM audit_logs
            ORDER BY id DESC
            LIMIT ?
        """, (limit,))

    rows = cursor.fetchall()
    conn.close()

    logs_data = []
    for row in rows:
        logs_data.append({
            "time": row[0],
            "type": decode_type(row[1]),
            "amount": row[2],
            "prediction": row[3]
        })
    return logs_data


def filter_dataset(search_term, tx_type):
    subset = df
    term = (search_term or "").strip()
    if term:
        lower = term.lower()
        if lower in {"fraud", "fraudulent"}:
            subset = subset[subset["isFraud"] == 1]
        elif lower in {"safe", "clean", "legit"}:
            subset = subset[subset["isFraud"] == 0]
        else:
            try:
                num = float(term)
                mask = (
                    (subset["step"] == num) |
                    (subset["amount"] == num) |
                    (subset["oldbalanceOrg"] == num) |
                    (subset["newbalanceOrig"] == num) |
                    (subset["oldbalanceDest"] == num) |
                    (subset["newbalanceDest"] == num) |
                    (subset["isFraud"] == int(num)) |
                    (subset["isFlaggedFraud"] == int(num))
                )
                subset = subset[mask]
            except ValueError:
                text_mask = (
                    subset["type"].astype(str).str.contains(term, case=False, na=False) |
                    subset["nameOrig"].astype(str).str.contains(term, case=False, na=False) |
                    subset["nameDest"].astype(str).str.contains(term, case=False, na=False)
                )
                subset = subset[text_mask]

    if tx_type:
        subset = subset[subset["type"].astype(str).str.upper() == tx_type]

    return subset


def predict_dataset_rows(subset):
    subset = subset.copy()
    if subset.empty:
        return []

    features = subset[["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]].copy()
    features["type"] = features["type"].astype(str).str.upper().map(TYPE_TO_INT).fillna(0)

    proba = local_model.predict_proba(features.values)[:, 1]
    is_risky = subset["type"].astype(str).str.upper().isin(RISKY_TYPES).to_numpy()
    preds = (proba >= FRAUD_THRESHOLD) & is_risky

    rows = []
    for i, (idx, row) in enumerate(subset.iterrows()):
        rows.append({
            "row": int(idx),
            "time": f"Row {int(idx)}",
            "type": str(row["type"]),
            "amount": float(row["amount"]),
            "prediction": int(preds[i]),
            "risk_score": float(proba[i]),
            "actual": int(row["isFraud"]),
        })
    return rows


local_model = load_local_model()

# INIT FLASK
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-key")


def current_user():
    user_id = session.get("user_id")
    if not user_id:
        return None
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, name, email, created_at FROM users WHERE id = ?",
        (user_id,)
    )
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None
    return {
        "id": row[0],
        "name": row[1],
        "email": row[2],
        "created_at": row[3],
    }


@app.before_request
def require_login():
    public_endpoints = {"login", "signup", "static"}
    if request.endpoint in public_endpoints:
        return None
    if request.path.startswith("/static"):
        return None
    if not current_user():
        return redirect(url_for("login"))
    return None


@app.route("/")
def home():
    return redirect("/dashboard")


@app.route("/dashboard")
def dashboard():
    user = current_user()
    total_txn = len(df)
    fraud_txn = len(df[df['isFraud'] == 1])
    detection_rate = round((fraud_txn / total_txn) * 100, 2) if total_txn else 0

    recent_txn = df[['amount','type','isFraud']]\
                    .tail(6)\
                    .to_dict(orient='records')

    return render_template(
        "dashboard.html",
        total_txn=total_txn,
        fraud_txn=fraud_txn,
        detection_rate=detection_rate,
        recent_txn=recent_txn,
        active="dashboard",
        user=user
    )


@app.route("/scan")
def scan():
    return render_template("scan.html", active="scan", user=current_user(), form_values={})


@app.route("/predict", methods=["POST"])
def predict():
    try:
        values = parse_features(request.form)
    except ValueError as exc:
        return render_template(
            "scan.html",
            error=str(exc),
            active="scan",
            user=current_user(),
            form_values=build_form_values(request.form)
        ), 400

    risk_score = None
    prediction = None
    try:
        if MODEL_PROVIDER == "ibm":
            prediction = predict_with_ibm(values, FEATURE_NAMES)
        else:
            proba = local_model.predict_proba([values])[0][1]
            risk_score = float(proba)
            tx_type = decode_type(values[1]).upper()
            is_risky_type = tx_type in RISKY_TYPES
            prediction = int(risk_score >= FRAUD_THRESHOLD and is_risky_type)
    except Exception as exc:
        return render_template("scan.html", error=str(exc), active="scan", user=current_user()), 500

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO audit_logs (
            user_email,
            step,
            type,
            amount,
            oldbalanceOrg,
            newbalanceOrig,
            oldbalanceDest,
            newbalanceDest,
            prediction
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (current_user().get("email") if current_user() else None, *values, prediction))

    conn.commit()
    conn.close()

    return render_template(
        "scan.html",
        prediction=prediction,
        risk_score=risk_score,
        threshold=FRAUD_THRESHOLD,
        active="scan",
        user=current_user(),
        form_values=build_form_values(request.form)
    )


@app.route("/logs")
def logs():
    logs_data = fetch_audit_logs(limit=50, user_email=current_user().get("email"))
    return render_template("audit_logs.html", logs=logs_data, active="logs", user=current_user())


@app.route("/transactions")
def transactions():
    user = current_user()
    source = request.args.get("source", "dataset").strip().lower()

    search = request.args.get("search", "").strip().lower()
    tx_type = request.args.get("type", "").strip().upper()
    risk = request.args.get("risk", "").strip().lower()

    if source == "logs":
        logs_data = fetch_audit_logs(limit=200, user_email=user.get("email"))
        if logs_data:
            transactions_data = logs_data
        else:
            sample = df[['step', 'type', 'amount', 'isFraud']].tail(50)
            transactions_data = []
            for _, row in sample.iterrows():
                transactions_data.append({
                    "time": f"Step {int(row['step'])}",
                    "type": str(row['type']),
                    "amount": float(row['amount']),
                    "prediction": int(row['isFraud'])
                })

        filtered = []
        for txn in transactions_data:
            if search:
                hay = f"{txn.get('time','')} {txn.get('type','')} {txn.get('amount','')}".lower()
                if search not in hay:
                    continue
            if tx_type and str(txn.get("type", "")).upper() != tx_type:
                continue
            if risk == "fraud" and int(txn.get("prediction", 0)) != 1:
                continue
            if risk == "safe" and int(txn.get("prediction", 0)) != 0:
                continue
            filtered.append(txn)
    else:
        subset = filter_dataset(search, tx_type).head(MAX_RESULTS)
        filtered = predict_dataset_rows(subset)
        if risk in {"fraud", "safe"}:
            filtered = [row for row in filtered if int(row.get("prediction", 0)) == (1 if risk == "fraud" else 0)]

    return render_template(
        "transactions.html",
        transactions=filtered,
        active="transactions",
        user=user,
        filter_search=search,
        filter_type=tx_type,
        filter_risk=risk,
        filter_source=source
    )


@app.route("/risk")
def risk_monitor():
    total_txn = len(df)
    fraud_txn = len(df[df['isFraud'] == 1])
    risk_score = round((fraud_txn / total_txn) * 100, 2) if total_txn else 0
    last_refresh = datetime.now().strftime("%b %d, %Y %I:%M %p")

    return render_template(
        "risk_monitor.html",
        risk_score=risk_score,
        last_refresh=last_refresh,
        active="risk",
        user=current_user()
    )


@app.route("/profile")
def profile():
    user = current_user()
    return render_template(
        "profile.html",
        user_name=user.get("name") if user else "Fraud Analyst",
        user_role="Member",
        user_email=user.get("email") if user else "analyst@finguard.ai",
        user_phone="+1 (555) 018-8844",
        user_team="Risk Operations",
        user_region="North America",
        active="profile",
        user=user
    )


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET" and current_user():
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not email:
            return render_template("login.html", active="login", error="Email is required."), 400
        if not password:
            return render_template("login.html", active="login", error="Password is required."), 400

        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT id, name, email, password_hash FROM users WHERE email = ?", (email,))
        row = cursor.fetchone()
        conn.close()

        if not row or not check_password_hash(row[3], password):
            return render_template("login.html", active="login", error="Invalid email or password."), 401

        session["user_id"] = row[0]
        return redirect(url_for("dashboard"))

    return render_template("login.html", active="login")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "GET" and current_user():
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not name:
            return render_template("signup.html", active="signup", error="Name is required."), 400
        if not email:
            return render_template("signup.html", active="signup", error="Email is required."), 400
        if not password or len(password) < 6:
            return render_template("signup.html", active="signup", error="Password must be at least 6 characters."), 400

        password_hash = generate_password_hash(password, method="pbkdf2:sha256")
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        try:
            cursor.execute(
                "INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
                (name, email, password_hash)
            )
            conn.commit()
        except sqlite3.IntegrityError:
            conn.close()
            return render_template("signup.html", active="signup", error="Email already exists."), 409
        user_id = cursor.lastrowid
        conn.close()

        session["user_id"] = user_id
        return redirect(url_for("dashboard"))

    return render_template("signup.html", active="signup")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


if __name__ == "__main__":
    app.run(debug=True)
