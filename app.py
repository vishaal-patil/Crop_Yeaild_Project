from flask import Flask, render_template, request
import pickle
import numpy as np
import matplotlib.pyplot as plt
import io
import base64

app = Flask(__name__)

# Load model
with open("crop_yield_model.pkl", "rb") as f:
    model = pickle.load(f)

# Default feature names (will auto-adjust if needed)
FEATURES = ["Nitrogen", "Phosphorus", "pottasium", "Temperature","Fertelizer"]

# Function to generate feature importance plot
def get_feature_importance_plot(model):
    try:
        importance = model.feature_importances_
        feature_count = len(importance)

        global FEATURES
        # Adjust FEATURES length to match model
        if len(FEATURES) != feature_count:
            FEATURES = FEATURES[:feature_count]
            if len(FEATURES) < feature_count:
                FEATURES += [f"Feature_{i}" for i in range(len(FEATURES), feature_count)]

        # Plot
        plt.figure(figsize=(8,6))
        plt.barh(FEATURES, importance, color="green")
        plt.xlabel("Importance")
        plt.ylabel("Features")
        plt.title("Feature Importance (Random Forest)")
        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format="png")
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode("utf-8")
        plt.close()

        return img_base64
    except Exception as e:
        print("⚠ Error generating feature importance:", e)
        return None


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    img_base64 = None

    if request.method == "POST":
        try:
            values = [float(request.form[feature]) for feature in FEATURES]
            final_features = np.array([values])
            prediction = model.predict(final_features)[0]

            # Generate plot
            img_base64 = get_feature_importance_plot(model)

        except Exception as e:
            prediction = f"Error: {e}"

    return render_template("index.html", prediction=prediction, features=FEATURES, plot=img_base64)


if __name__ == "__main__":
    app.run(debug=True)
