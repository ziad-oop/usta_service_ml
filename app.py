import os

import joblib
from flask import Flask, jsonify, request


# ===========================================================================
# SETTINGS
# ===========================================================================
# A prediction is accepted only if the model is at least this sure.
# Raise it to be stricter, lower it if real requests get rejected.
CONFIDENCE_LIMIT = 0.65

# The class the model was trained to use for "not a service request"
OTHER_LABEL = "other"

# Shown to the user when the text is nonsense or unclear
REJECT_MESSAGE = "الكلام ده مش مفهوم، اكتب وصف واضح للمشكلة أو اختار الخدمة بنفسك"

# Shown when the description is too short
TOO_SHORT_MESSAGE = "اكتب وصف المشكلة (5 حروف على الأقل)"


# ===========================================================================
# APP SETUP
# ===========================================================================
app = Flask(__name__)
app.json.ensure_ascii = False  # Keep Arabic text readable instead of escaped characters

# Load the trained model once, when the server starts
folder = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(folder, "service_model.joblib"))


# Allow the app to call the server when run in Chrome (not needed on mobile)
@app.after_request
def allow_cors(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


# ===========================================================================
# ROUTES
# ===========================================================================

# Home page: just to check that the server is running
@app.get("/")
def home():
    # List the real services only (the internal "other" class is hidden)
    services = [str(c) for c in model.classes_ if c != OTHER_LABEL]

    return jsonify(message="Usta API is working", services=services)


# Prediction: send {"description": "..."} and get back the service and confidence
@app.post("/predict")
def predict():
    # --- 1. Read and validate the input ---
    data = request.get_json(silent=True) or {}
    text = str(data.get("description", "")).strip()

    if len(text) < 5:
        return jsonify(error=TOO_SHORT_MESSAGE), 400

    # --- 2. Ask the model ---
    # It returns a probability for every class; sort them from highest to lowest
    probs = model.predict_proba([text])[0]
    scores = sorted(zip(model.classes_, probs), key=lambda pair: pair[1], reverse=True)
    best_service, best_prob = scores[0]

    # --- 3. Decide whether to trust the answer ---
    # Accept only if it is a real service AND the model is confident enough
    accepted = best_service != OTHER_LABEL and best_prob >= CONFIDENCE_LIMIT

    # Debug: shows in the terminal what the server decided for each request
    print(f"INPUT: {text!r} -> {best_service} ({best_prob:.2f}) accepted={accepted}")

    # --- 4. Send the response ---
    return jsonify(
        # null means "don't show a guess" (the app shows the message instead)
        service=str(best_service) if accepted else None,

        confidence=round(float(best_prob), 3),   # 0 to 1
        is_confident=bool(accepted),

        # Text for the app to display when the input was rejected
        message=None if accepted else REJECT_MESSAGE,

        # Every real service with its score (the "other" class is hidden)
        scores=[
            {"service": str(s), "confidence": round(float(p), 3)}
            for s, p in scores
            if s != OTHER_LABEL
        ],
    )


# ===========================================================================
# RUN
# ===========================================================================
if __name__ == "__main__":
    # 0.0.0.0 lets other devices on your network (like a phone) reach the server
    app.run(host="0.0.0.0", port=5000)