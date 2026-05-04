"""
Train the heart-disease logistic regression model and save artefacts.
Run once:  python train_model.py
Outputs :  model.pkl, scaler.pkl
"""
import pandas as pd
import numpy as np
import pickle
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

warnings.filterwarnings("ignore")

# ── 1. Load data ─────────────────────────────────────────────
df = pd.read_excel("C:/Users/ankus/OneDrive/Documents/heart_disease.csv.xlsx")

df.columns = [
    'age', 'gender', 'blood_pressure', 'cholesterol', 'exercise_habits',
    'smoking', 'family_history', 'diabetes', 'bmi', 'high_bp',
    'low_hdl', 'high_ldl', 'alcohol', 'stress_level', 'sleep_hours',
    'sugar_consumption', 'triglyceride', 'fasting_blood_sugar',
    'crp_level', 'homocysteine', 'target'
]

# ── 2. Clean ─────────────────────────────────────────────────
numeric_cols   = df.select_dtypes(include='number').columns.tolist()
categoric_cols = [c for c in df.columns if c not in numeric_cols]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df[col].fillna(df[col].median(), inplace=True)

for col in categoric_cols:
    df[col] = df[col].astype(str).str.strip().str.title()
    df[col].replace('Nan', np.nan, inplace=True)
    df[col].fillna(df[col].mode()[0], inplace=True)

# ── 3. Derived features ─────────────────────────────────────
df['chol_bmi_ratio']  = (df['cholesterol'] / (df['bmi'] + 1e-9)).round(2)
df['age_bp_product']  = (df['age'] * df['blood_pressure']).round(1)

# Constraint filter
df = df[(df['age'] > 0) & (df['age'] < 120)]
df = df[(df['bmi'] > 0) & (df['bmi'] < 70)]
df = df[df['blood_pressure'] > 0]
df.reset_index(drop=True, inplace=True)

# Drop redundant columns
DROP = ['low_hdl', 'high_ldl', 'triglyceride', 'sleep_hours', 'fasting_blood_sugar']
df.drop(columns=DROP, inplace=True)

# ── 4. Encode ────────────────────────────────────────────────
df_model = df.copy()
df_model['target'] = df_model['target'].map({'Yes': 1, 'No': 0})

binary = ['smoking', 'family_history', 'diabetes', 'high_bp', 'sugar_consumption']
for col in binary:
    df_model[col] = df_model[col].map({'Yes': 1, 'No': 0}).fillna(0).astype(int)

df_model['gender'] = df_model['gender'].map({'Male': 1, 'Female': 0}).fillna(0).astype(int)

ord_map = {'Low': 0, 'Medium': 1, 'High': 2}
df_model['stress_level']    = df_model['stress_level'].map(ord_map).fillna(1).astype(int)
df_model['exercise_habits'] = df_model['exercise_habits'].map(ord_map).fillna(1).astype(int)
df_model['alcohol']         = df_model['alcohol'].map(ord_map).fillna(1).astype(int)

# ── 5. Train ─────────────────────────────────────────────────
FEATURES = [
    'age', 'gender', 'blood_pressure', 'cholesterol', 'bmi',
    'smoking', 'family_history', 'diabetes', 'high_bp',
    'exercise_habits', 'stress_level', 'alcohol', 'sugar_consumption',
    'crp_level', 'homocysteine', 'chol_bmi_ratio', 'age_bp_product'
]

X = df_model[FEATURES]
y = df_model['target']

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Model Accuracy : {acc*100:.2f}%")
print()
print(classification_report(y_test, y_pred, target_names=['No Disease', 'Heart Disease']))

# ── 6. Save ──────────────────────────────────────────────────
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Saved: model.pkl, scaler.pkl")
