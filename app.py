import json
import os
from datetime import date, datetime, timedelta
from functools import wraps
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, redirect, request, session
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
import psycopg
import shap
from werkzeug.security import check_password_hash, generate_password_hash

# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"

load_dotenv(BASE_DIR / ".env", override=True)

DATABASE_URL = (os.getenv("DATABASE_URL") or "").strip()
SECRET_KEY = (os.getenv("SECRET_KEY") or "").strip()
DOCTOR_REGISTRATION_CODE = (os.getenv("DOCTOR_REGISTRATION_CODE") or "").strip()

print("DOCTOR CODE LOADED:", bool(DOCTOR_REGISTRATION_CODE), flush=True)

if not DATABASE_URL:
  raise RuntimeError("DATABASE_URL is missing from .env")

if not SECRET_KEY:
  raise RuntimeError("SECRET_KEY is missing from .env")

if not DOCTOR_REGISTRATION_CODE:
  raise RuntimeError("DOCTOR_REGISTRATION_CODE is missing from .env")

MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"
DATASET_PATH = BASE_DIR / "dataset" / "synthetic_IoMT_70.csv"


# ==================================================
# 2. FLASK APPLICATION
# ==================================================

app = Flask(
    __name__,
    static_folder=str(FRONTEND_DIR),
    static_url_path="/frontend",
)

app.secret_key = SECRET_KEY

app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=(
        os.getenv("COOKIE_SECURE", "false").lower() == "true"
    ),
    PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
)

CORS(app, supports_credentials=True)


# ==================================================
# 3. LOAD AI MODEL & EXPLAINER
# ==================================================

if not MODEL_PATH.exists():
  raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not METADATA_PATH.exists():
  raise FileNotFoundError(f"Metadata not found: {METADATA_PATH}")

model = joblib.load(MODEL_PATH)

with open(METADATA_PATH, "r", encoding="utf-8") as file:
  metadata = json.load(file)

FEATURES = metadata["feature_columns"]
REQUIRES_SCALING = bool(metadata.get("requires_scaling", False))

scaler = None
if REQUIRES_SCALING:
  if not SCALER_PATH.exists():
    raise FileNotFoundError(f"Scaler not found: {SCALER_PATH}")
  scaler = joblib.load(SCALER_PATH)

try:
  explainer = shap.TreeExplainer(model)
except Exception:
  explainer = None

print("AI MODEL LOADED:", model is not None, flush=True)


# ==================================================
# 4. DATABASE CONNECTION
# ==================================================


def get_db_connection():
  return psycopg.connect(DATABASE_URL, connect_timeout=10)


# ==================================================
# 5. COMMON FUNCTIONS
# ==================================================


def error_response(message, status=400):
  return jsonify({"status": "error", "message": message}), status


def json_safe(value):
  if isinstance(value, (datetime, date)):
    return value.isoformat()

  if isinstance(value, np.generic):
    return value.item()

  return value


# ==================================================
# 6. AUTHENTICATION DECORATORS
# ==================================================


def login_required(func):

  @wraps(func)
  def wrapper(*args, **kwargs):
    if not session.get("user_id"):
      return error_response("Please log in first.", 401)
    return func(*args, **kwargs)

  return wrapper


def role_required(required_role):

  def decorator(func):

    @wraps(func)
    def wrapper(*args, **kwargs):
      if not session.get("user_id"):
        return error_response("Please log in first.", 401)

      if session.get("role") != required_role:
        return error_response("Access denied.", 403)

      return func(*args, **kwargs)

    return wrapper

  return decorator


# ==================================================
# 7. USER REGISTRATION
# ==================================================


@app.post("/api/auth/register")
def register():
  print("REGISTER FUNCTION CALLED", flush=True)

  data = request.get_json(silent=True)

  if not isinstance(data, dict):
    return error_response("Invalid JSON request.")

  name = str(data.get("name", "")).strip()
  email = str(data.get("email", "")).strip().lower()
  password = data.get("password", "")
  role = str(data.get("role", "patient")).strip().lower()

  if not name or not email or not password:
    return error_response("Name, email and password are required.")

  if len(name) > 100 or len(email) > 150:
    return error_response("Name or email is too long.")

  if not isinstance(password, str) or len(password) < 8:
    return error_response("Password must contain at least 8 characters.")

  if role not in ("doctor", "patient"):
    return error_response("Invalid account role.")

  if role == "doctor":
    raw_code = data.get("doctor_code", "")
    invitation_code = "" if raw_code is None else str(raw_code).strip()

    code_matches = bool(DOCTOR_REGISTRATION_CODE) and (
        invitation_code == DOCTOR_REGISTRATION_CODE
    )

    print("DOCTOR REGISTRATION CODE MATCH:", code_matches, flush=True)

    if not code_matches:
      return error_response(
          "Valid doctor registration code is required.",
          403,
      )

  password_hash = generate_password_hash(password)

  try:
    with get_db_connection() as conn:
      with conn.cursor() as cur:
        cur.execute(
            """
                    INSERT INTO public.users
                    (name, email, password_hash, role)
                    VALUES (%s, %s, %s, %s)
                    RETURNING id, name, email, role
                    """,
            (name, email, password_hash, role),
        )
        user = cur.fetchone()

    return (
        jsonify({
            "status": "success",
            "message": "Registration successful.",
            "user": {
                "id": user[0],
                "name": user[1],
                "email": user[2],
                "role": user[3],
            },
        }),
        201,
    )

  except psycopg.errors.UniqueViolation:
    return error_response("This email is already registered.", 409)

  except Exception:
    app.logger.exception("Registration failed")
    return error_response("Registration failed.", 500)


# ==================================================
# 8. USER LOGIN
# ==================================================


@app.post("/api/auth/login")
def login():
  data = request.get_json(silent=True) or {}

  email = str(data.get("email", "")).strip().lower()
  password = data.get("password", "")

  if not email or not isinstance(password, str) or not password:
    return error_response("Email and password are required.")

  try:
    with get_db_connection() as conn:
      with conn.cursor() as cur:
        cur.execute(
            """
                    SELECT id, name, email, password_hash, role
                    FROM public.users
                    WHERE email = %s
                    """,
            (email,),
        )
        user = cur.fetchone()

    if not user or not check_password_hash(user[3], password):
      return error_response("Invalid email or password.", 401)

    session.clear()
    session.permanent = True
    session["user_id"] = user[0]
    session["name"] = user[1]
    session["email"] = user[2]
    session["role"] = user[4]

    return jsonify({
        "status": "success",
        "message": "Login successful.",
        "user": {
            "id": user[0],
            "name": user[1],
            "email": user[2],
            "role": user[4],
        },
        "redirect": (
            "/doctor-dashboard"
            if user[4] == "doctor"
            else "/patient-dashboard"
        ),
    })

  except Exception:
    app.logger.exception("Login failed")
    return error_response("Login failed.", 500)


# ==================================================
# 9. USER LOGOUT
# ==================================================


@app.post("/api/auth/logout")
@login_required
def logout():
  session.clear()
  return jsonify({"status": "success", "message": "Logged out successfully."})


# ==================================================
# 10. CURRENT USER
# ==================================================


@app.get("/api/auth/me")
@login_required
def current_user():
  return jsonify({
      "status": "success",
      "user": {
          "id": session["user_id"],
          "name": session["name"],
          "email": session["email"],
          "role": session["role"],
      },
  })


# ==================================================
# 11. DOCTOR PATIENT MANAGEMENT
# ==================================================


@app.get("/api/doctor/patients")
@role_required("doctor")
def doctor_patients():
  doctor_id = session["user_id"]

  try:
    with get_db_connection() as conn:
      with conn.cursor() as cur:
        cur.execute(
            """
                    SELECT u.id, u.name, u.email, dp.assigned_at
                    FROM public.doctor_patients dp
                    JOIN public.users u
                    ON u.id = dp.patient_id
                    WHERE dp.doctor_id = %s
                    AND u.role = 'patient'
                    ORDER BY dp.assigned_at DESC
                    """,
            (doctor_id,),
        )
        rows = cur.fetchall()

    patients = [
        {
            "id": row[0],
            "name": row[1],
            "email": row[2],
            "assigned_at": json_safe(row[3]),
        }
        for row in rows
    ]

    return jsonify({
        "status": "success",
        "patients": patients,
        "count": len(patients),
    })

  except Exception:
    app.logger.exception("Could not fetch doctor patients")
    return error_response("Could not fetch patients.", 500)


@app.post("/api/doctor/patients")
@role_required("doctor")
def assign_patient():
  data = request.get_json(silent=True) or {}
  email = str(data.get("email", "")).strip().lower()

  if not email:
    return error_response("Patient email is required.")

  doctor_id = session["user_id"]

  try:
    with get_db_connection() as conn:
      with conn.cursor() as cur:
        cur.execute(
            """
                    SELECT id
                    FROM public.users
                    WHERE email = %s
                    AND role = 'patient'
                    """,
            (email,),
        )
        patient = cur.fetchone()

        if not patient:
          return error_response("Patient account not found.", 404)

        patient_id = patient[0]

        if patient_id == doctor_id:
          return error_response("Cannot assign yourself.")

        cur.execute(
            """
                    INSERT INTO public.doctor_patients
                    (doctor_id, patient_id)
                    VALUES (%s, %s)
                    ON CONFLICT DO NOTHING
                    """,
            (doctor_id, patient_id),
        )

    return jsonify({
        "status": "success",
        "message": "Patient assigned successfully.",
        "patient_id": patient_id,
    })

  except Exception:
    app.logger.exception("Patient assignment failed")
    return error_response("Could not assign patient.", 500)


# ==================================================
# 12. WEBSITE PAGES
# ==================================================


@app.get("/")
def home():
  if not session.get("user_id"):
    return jsonify({"status": "unauthenticated", "message": "Please log in."}), 401

  if session.get("role") == "doctor":
    return redirect("/doctor-dashboard")

  return redirect("/patient-dashboard")


@app.get("/doctor-dashboard")
@role_required("doctor")
def doctor_dashboard():
  return app.send_static_file("index.html")


@app.get("/patient-dashboard")
@role_required("patient")
def patient_dashboard():
  return app.send_static_file("index.html")


@app.get("/dashboard")
@login_required
def dashboard():
  if session["role"] == "doctor":
    return redirect("/doctor-dashboard")
  return redirect("/patient-dashboard")


@app.get("/monitoring")
@login_required
def monitoring_page():
  return app.send_static_file("monitoring.html")


@app.get("/prediction")
@login_required
def prediction_page():
  return app.send_static_file("prediction.html")


@app.get("/history")
@login_required
def history_page():
  return app.send_static_file("history.html")


# ==================================================
# 13. BACKEND HEALTH CHECK
# ==================================================


@app.get("/api/health")
def health_check():
  try:
    with get_db_connection() as conn:
      with conn.cursor() as cur:
        cur.execute("SELECT 1")
        cur.fetchone()

    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "database": "connected",
    })

  except Exception:
    app.logger.exception("Database health check failed")
    return (
        jsonify({
            "status": "error",
            "model_loaded": model is not None,
            "database": "error",
        }),
        500,
    )


# ==================================================
# 14. PATIENT READINGS
# ==================================================


@app.get("/api/readings")
@login_required
def get_readings():
  limit = request.args.get("limit", default=100, type=int)
  offset = request.args.get("offset", default=0, type=int)

  limit = max(1, min(limit or 100, 1000))
  offset = max(0, offset or 0)

  user_id = session["user_id"]
  role = session["role"]

  try:
    with get_db_connection() as conn:
      with conn.cursor() as cur:
        if role == "patient":
          cur.execute(
              """
                        SELECT COUNT(*)
                        FROM public.patient_readings
                        WHERE patient_id = %s
                        """,
              (user_id,),
          )
          total = cur.fetchone()[0]

          cur.execute(
              """
                        SELECT reading_id, created_at, ecg,
                               bioimpedence, speed, distance,
                               spo2, predicted_class,
                               class_0_probability,
                               class_1_probability
                        FROM public.patient_readings
                        WHERE patient_id = %s
                        ORDER BY created_at DESC NULLS LAST,
                                 reading_id DESC
                        LIMIT %s OFFSET %s
                        """,
              (user_id, limit, offset),
          )
        else:
          cur.execute(
              """
                        SELECT COUNT(*)
                        FROM public.patient_readings pr
                        JOIN public.doctor_patients dp
                        ON dp.patient_id = pr.patient_id
                        WHERE dp.doctor_id = %s
                        """,
              (user_id,),
          )
          total = cur.fetchone()[0]

          cur.execute(
              """
                        SELECT pr.reading_id, pr.created_at,
                               pr.ecg, pr.bioimpedence,
                               pr.speed, pr.distance, pr.spo2,
                               pr.predicted_class,
                               pr.class_0_probability,
                               pr.class_1_probability
                        FROM public.patient_readings pr
                        JOIN public.doctor_patients dp
                        ON dp.patient_id = pr.patient_id
                        WHERE dp.doctor_id = %s
                        ORDER BY pr.created_at DESC NULLS LAST,
                                 pr.reading_id DESC
                        LIMIT %s OFFSET %s
                        """,
              (user_id, limit, offset),
          )

        columns = [column.name for column in cur.description]
        rows = [dict(zip(columns, row)) for row in cur.fetchall()]

    rows = [{key: json_safe(value) for key, value in row.items()} for row in rows]

    return jsonify({
        "status": "success",
        "total": total,
        "count": len(rows),
        "limit": limit,
        "offset": offset,
        "latest": rows[0] if rows else None,
        "readings": rows,
    })

  except Exception:
    app.logger.exception("Failed to fetch readings")
    return error_response("Could not fetch patient readings.", 500)


# ==================================================
# 15. AI INPUT PREPARATION
# ==================================================


def prepare_input(data):
  if not isinstance(data, dict):
    raise ValueError("Send measurements as a JSON object.")

  missing = [feature for feature in FEATURES if feature not in data]
  if missing:
    raise ValueError(f"Missing measurements: {', '.join(missing)}")

  values = {}
  for feature in FEATURES:
    try:
      value = float(data[feature])
    except (TypeError, ValueError):
      raise ValueError(f"{feature} must be a number.")

    if not np.isfinite(value):
      raise ValueError(f"{feature} must be a finite number.")

    values[feature] = value

  frame = pd.DataFrame([values], columns=FEATURES)
  transformed = scaler.transform(frame) if REQUIRES_SCALING else frame
  return frame, transformed


# ==================================================
# 16. PREDICTION PROBABILITIES
# ==================================================


def get_probabilities(model_input):
  result = {"class_0_probability": None, "class_1_probability": None}

  if hasattr(model, "predict_proba"):
    probabilities = model.predict_proba(model_input)[0]
    for label, probability in zip(model.classes_, probabilities):
      if int(label) == 0:
        result["class_0_probability"] = float(probability)
      elif int(label) == 1:
        result["class_1_probability"] = float(probability)

  return result


# ==================================================
# 17. AI PREDICTION
# ==================================================


@app.post("/api/predict")
@login_required
def predict():
  try:
    data = request.get_json(silent=True) or {}
    measurements, model_input = prepare_input(data)
    predicted_class = int(model.predict(model_input)[0])
    probabilities = get_probabilities(model_input)

    return jsonify({
        "status": "success",
        "predicted_class": predicted_class,
        "prediction": predicted_class,
        "measurements": measurements.iloc[0].to_dict(),
        **probabilities,
    })

  except ValueError as error:
    return error_response(str(error))

  except Exception:
    app.logger.exception("Prediction failed")
    return error_response("AI prediction failed.", 500)


# ==================================================
# 18. SHAP EXPLANATION
# ==================================================


@app.post("/api/explain")
@login_required
def explain():
  try:
    if explainer is None:
      return error_response(
          "SHAP explainer is not available for this model.",
          500,
      )

    data = request.get_json(silent=True) or {}
    _, model_input = prepare_input(data)
    predicted_class = int(model.predict(model_input)[0])
    shap_values = explainer.shap_values(model_input)

    if isinstance(shap_values, list):
      class_index = list(model.classes_).index(predicted_class)
      values = np.asarray(shap_values[class_index]).reshape(-1)
    else:
      values = np.asarray(shap_values)
      if values.ndim == 3:
        class_index = list(model.classes_).index(predicted_class)
        values = values[0, :, class_index]
      else:
        values = values.reshape(-1)

    contributions = [
        {"feature": feature, "shap_value": float(value)}
        for feature, value in zip(FEATURES, values)
    ]

    contributions.sort(
        key=lambda item: abs(item["shap_value"]),
        reverse=True,
    )

    return jsonify({
        "status": "success",
        "predicted_class": predicted_class,
        "explanations": contributions,
        "features": contributions,
    })

  except ValueError as error:
    return error_response(str(error))

  except Exception:
    app.logger.exception("SHAP explanation failed")
    return error_response("Could not generate SHAP explanation.", 500)


# ==================================================
# 19. COUNTERFACTUAL EXPLANATION
# ==================================================


@app.post("/api/counterfactual")
@login_required
def counterfactual():
  try:
    data = request.get_json(silent=True) or {}
    measurements, model_input = prepare_input(data)

    current_class = int(model.predict(model_input)[0])
    target_class = data.get("target_class", 1 - current_class)

    try:
      target_class = int(target_class)
    except (TypeError, ValueError):
      return error_response("target_class must be an integer.")

    if target_class not in [int(c) for c in model.classes_]:
      return error_response("Invalid target class.")

    if not DATASET_PATH.exists():
      return error_response("Counterfactual dataset was not found.", 500)

    dataset = pd.read_csv(DATASET_PATH)

    if not all(feature in dataset.columns for feature in FEATURES):
      return error_response(
          "Dataset does not contain all required model features.",
          500,
      )

    dataset = (
        dataset[FEATURES].apply(pd.to_numeric, errors="coerce").dropna()
    )

    if dataset.empty:
      return error_response("No usable dataset rows were found.", 500)

    candidate_input = (
        scaler.transform(dataset) if REQUIRES_SCALING else dataset
    )
    predictions = model.predict(candidate_input)

    candidates = dataset.loc[np.asarray(predictions) == target_class].copy()
    if candidates.empty:
      return error_response(
          f"No example found for target class {target_class}.",
          404,
      )

    reference = measurements.iloc[0].astype(float)
    scale = dataset.std().replace(0, 1).fillna(1)

    distances = ((candidates - reference) / scale).pow(2).sum(axis=1)
    best_index = distances.idxmin()
    alternative = candidates.loc[best_index].to_dict()

    changes = {
        feature: {
            "current": float(reference[feature]),
            "suggested": float(alternative[feature]),
        }
        for feature in FEATURES
    }

    return jsonify({
        "status": "success",
        "current_class": current_class,
        "target_class": target_class,
        "counterfactual": alternative,
        "changes": changes,
        "note": (
            "Experimental dataset-based example only; "
            "not a clinical recommendation."
        ),
    })

  except ValueError as error:
    return error_response(str(error))

  except Exception:
    app.logger.exception("Counterfactual generation failed")
    return error_response("Could not generate counterfactual.", 500)


# ==================================================
# 20. RUN APPLICATION
# ==================================================

if __name__ == "__main__":
  app.run(
      host="0.0.0.0",
      port=int(os.getenv("PORT", "5000")),
      debug=False,
  )

@app.get("/doctor-login")
def doctor_login():
    return send_from_directory(FRONTEND_DIR, "doctor-login.html")