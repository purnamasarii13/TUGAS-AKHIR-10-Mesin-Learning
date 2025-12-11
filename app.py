# app.py — dengan grafik

from flask import Flask, render_template, request
import numpy as np
import pandas as pd

from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsClassifier

app = Flask(__name__)

# ================================================
# 1. LOAD DATASET
# ================================================
df = pd.read_csv("StudentsPerformance.csv")

target_col = "test preparation course"

X = df.drop(columns=[target_col])
y = df[target_col]

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

numeric_features = ["math score", "reading score", "writing score"]
categorical_features = [col for col in X.columns if col not in numeric_features]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

X_processed = preprocessor.fit_transform(X)

BEST_K = 5   # ganti sesuai hasil Elbow Method-mu

model = KNeighborsClassifier(n_neighbors=BEST_K)
model.fit(X_processed, y_encoded)

# ================================================
# 2. ROUTES FLASK
# ================================================
@app.route("/")
def home():
    # pertama kali buka: belum ada prediksi & grafik
    return render_template("index.html",
                           prediction=None,
                           data_input=None,
                           labels=None,
                           values=None)


@app.route("/predict", methods=["POST"])
def predict():
    # ambil input dari form
    new_data = {
        "gender": request.form["gender"],
        "race/ethnicity": request.form["race"],
        "parental level of education": request.form["parent_edu"],
        "lunch": request.form["lunch"],
        "math score": float(request.form["math"]),
        "reading score": float(request.form["reading"]),
        "writing score": float(request.form["writing"]),
    }

    new_df = pd.DataFrame([new_data])

    # preprocessing
    new_processed = preprocessor.transform(new_df)

    # prediksi
    pred_encoded = model.predict(new_processed)[0]
    pred_label = label_encoder.inverse_transform([pred_encoded])[0]

    # teks hasil
    prediction_text = f"Hasil Prediksi: {pred_label}"

    # data untuk grafik
    labels = ["Math", "Reading", "Writing"]
    values = [
        new_data["math score"],
        new_data["reading score"],
        new_data["writing score"],
    ]

    return render_template(
        "index.html",
        prediction=prediction_text,
        data_input=new_data,
        labels=labels,
        values=values
    )


if __name__ == "__main__":
    app.run(debug=True)
