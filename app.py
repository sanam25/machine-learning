from flask import Flask, render_template, request, url_for
import pickle
import numpy as np
import os

# ---------------------------------------------------
# Flask App Initialization
# ---------------------------------------------------
app = Flask(__name__)

# ---------------------------------------------------
# Load Trained XGBoost Model
# ---------------------------------------------------
MODEL_PATH = os.path.join("model", "model.pkl")

model = None
try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    print("✅ Model loaded successfully from:", MODEL_PATH)
except Exception as e:
    print("⚠️ Error loading model:", e)


# ---------------------------------------------------
# Homepage Route
# ---------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html")


# ---------------------------------------------------
# Prediction Route
# ---------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # 🔹 Get form inputs
        age = int(request.form["age"])
        income = float(request.form["income"])
        gender = request.form["gender"]
        district = request.form["district"]
        dependents = int(request.form["dependents"])

        # 🔹 Encode categorical variables
        gender_map = {"Male": 0, "Female": 1, "Other": 2}
        gender_encoded = gender_map.get(gender, 0)

        # (Optional) Encode district if your model was trained with it
        # Here we’ll use a simple numeric mapping
        districts = [
            "Thiruvananthapuram", "Kollam", "Pathanamthitta", "Alappuzha", "Kottayam",
            "Idukki", "Ernakulam", "Thrissur", "Palakkad", "Malappuram",
            "Kozhikode", "Wayanad", "Kannur", "Kasaragod"
        ]
        district_encoded = districts.index(district) if district in districts else 0

        # 🔹 Prepare input features
        # Ensure the order matches your training dataset columns
        features = np.array([[age, income, gender_encoded, district_encoded, dependents]])

        # 🔹 Make prediction
        if model is not None:
            prediction = model.predict(features)[0]
            print("Model prediction:", prediction)
        else:
            prediction = 0

        # 🔹 Interpret prediction result
        if prediction == 1 or "Eligible" in str(prediction):
            result_text = "✅ Eligible for Snehapoorvam Scheme"
        else:
            result_text = "❌ Not Eligible for Snehapoorvam Scheme"

        # 🔹 Render result page
        return render_template("result.html", result=result_text)

    except Exception as e:
        print("⚠️ Prediction error:", e)
        return render_template("result.html", result=f"⚠️ Error: {str(e)}")


# ---------------------------------------------------
# Run Flask App
# ---------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
