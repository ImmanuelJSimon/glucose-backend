# app.py

from flask import Flask, request, jsonify
import numpy as np

from flask_cors import CORS

# import your models
from Non_Diab_Sim import GlucoseModel
from Diab_Sim import GlucoseModel_diabetes

app = Flask(__name__)

CORS(app)

@app.route("/predict", methods=["POST"])
def predict():
    print("🔥 REQUEST RECEIVED")

    data = request.json
    print("DATA:", data)

    A = float(data["carbs"])
    person_type = data["type"]
    t_check = float(data["time"])
    Gb = float(data["gb"])

    # =========================
    # Choose model
    # =========================
    if person_type == "normal":
        model = GlucoseModel()
    else:
        model = GlucoseModel_diabetes()

    # =========================
    # Set carbs dynamically
    # =========================
    model.set_meal(A)
    model.set_Gb(Gb)
    model.G_b = Gb

    # =========================
    # Run simulation
    # =========================
    t, sol = model.simulate(300)

    G = sol[0]
    I = sol[1]

    # =========================
    # Compute outputs
    # =========================
    peak_glucose = float(np.max(G))
    peak_glucose_time = float(t[np.argmax(G)])

    peak_insulin = float(np.max(I))
    peak_insulin_time = float(t[np.argmax(I)])

    # interpolate value at requested time
    glucose_at_time = float(np.interp(t_check + 60, t, G))

    return jsonify({
        "time": t.tolist(),
        "glucose": G.tolist(),
        "insulin": I.tolist(),
        "peak_glucose": peak_glucose,
        "peak_glucose_time": peak_glucose_time,
        "peak_insulin": peak_insulin,
        "peak_insulin_time": peak_insulin_time,
        "glucose_at_time": glucose_at_time
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)