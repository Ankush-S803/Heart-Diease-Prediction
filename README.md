# ❤️ Heart Disease Prediction

A full-stack machine learning web application that predicts heart disease risk based on patient health parameters. It uses a **Logistic Regression** model served through a **FastAPI** backend, with a modern, responsive frontend dashboard.

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)

---

## 🔍 Overview

**CardioGuard AI** takes in patient details — age, gender, blood pressure, cholesterol, BMI, lifestyle factors, and biomarkers — and returns:

- **Heart disease probability** (percentage)
- **Risk level** classification (Low / Medium / High)
- **Safety verdict** (Safe / Warning / At Risk)

The prediction is visualized through an interactive gauge, probability bars, and a clear risk summary on the dashboard.

---

## 🏗️ Architecture

```
┌──────────────────┐        POST /predict        ┌──────────────────────┐
│   Frontend UI    │  ──────────────────────────► │   FastAPI Backend    │
│   (index.html)   │  ◄──────────────────────────  │   (main.py)          │
│                  │        JSON response         │                      │
└──────────────────┘                              │  model.pkl           │
                                                  │  scaler.pkl          │
                                                  └──────────────────────┘
```

---

## 📂 Project Structure

| File | Description |
|------|-------------|
| `train_model.py` | Trains the Logistic Regression model, performs feature engineering, and exports `model.pkl` & `scaler.pkl` |
| `main.py` | FastAPI server that loads the trained model and exposes the `/predict` endpoint |
| `index.html` | Single-page frontend dashboard with a modern dark-themed UI |
| `model.pkl` | Serialized trained Logistic Regression model |
| `scaler.pkl` | Serialized StandardScaler fitted on training data |
| `heart_disease_prediction.ipynb` | Jupyter notebook with exploratory data analysis and model experimentation |

---

## ⚙️ Features

- **17 input features** including clinical values, medical history, and lifestyle indicators
- **Feature engineering** — cholesterol-to-BMI ratio and age × blood pressure interaction
- **Balanced training** with `class_weight='balanced'` for handling class imbalance
- **Real-time prediction** via a REST API endpoint
- **Beautiful dark-themed UI** with animated gauge, probability bars, and risk badges
- **Fully responsive** — works on desktop and mobile

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/Ankush-S803/Heart-Diease-Prediction.git
cd Heart-Diease-Prediction

# Install dependencies
pip install fastapi uvicorn scikit-learn pandas numpy openpyxl
```

### Run the Backend

```bash
uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

### Open the Frontend

Open `index.html` in your browser. Fill in the patient details and click **Analyze Risk** to get the prediction.

---

## 📡 API Reference

### `POST /predict`

**Request Body:**

```json
{
  "age": 55,
  "gender": "Male",
  "blood_pressure": 140,
  "cholesterol": 230,
  "bmi": 28.5,
  "smoking": "Yes",
  "family_history": "No",
  "diabetes": "No",
  "high_bp": "Yes",
  "exercise_habits": "Low",
  "stress_level": "Medium",
  "alcohol": "Low",
  "sugar_consumption": "No",
  "crp_level": 4.2,
  "homocysteine": 14.0
}
```

**Response:**

```json
{
  "prediction": 1,
  "label": "Heart Disease",
  "heart_pct": 72.3,
  "no_disease_pct": 27.7,
  "risk_level": "High"
}
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **ML Model** | Logistic Regression (scikit-learn) |
| **Backend** | FastAPI, Uvicorn |
| **Frontend** | HTML, CSS, Vanilla JavaScript |
| **Data Processing** | Pandas, NumPy |
| **Serialization** | Pickle |

---

## 📊 Model Details

- **Algorithm:** Logistic Regression with balanced class weights
- **Scaling:** StandardScaler normalization
- **Train/Test Split:** 80/20 with stratified sampling
- **Engineered Features:**
  - `chol_bmi_ratio` — Cholesterol / BMI
  - `age_bp_product` — Age × Blood Pressure

---

## 📝 License

This project is open source and available under the [MIT License](LICENSE).
