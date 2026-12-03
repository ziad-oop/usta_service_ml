import os

import joblib
from flask import Flask, jsonify, request

# أقل نسبة ثقة نعتبرها "واثق". أقل منها التطبيق يقول "مش متأكد"
CONFIDENCE_LIMIT = 0.60

app = Flask(__name__)
app.json.ensure_ascii = False  # عشان العربي يظهر عادي مش رموز غريبة

# نحمّل النموذج مرة واحدة أول ما السيرفر يشتغل
folder = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(folder, "service_model.joblib"))


# السماح للتطبيق يكلم السيرفر لو شغّلته في Chrome (مش مهم للموبايل)
@app.after_request
def allow_cors(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


# الصفحة الرئيسية: بس عشان نتأكد إن السيرفر شغال
@app.get("/")
def home():
    return jsonify(message="Usta API is working", services=list(model.classes_))


# التنبؤ: بنبعتله {"description": "..."} وبيرجّع الخدمة ونسبة الثقة
@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    text = str(data.get("description", "")).strip()

    if len(text) < 5:
        return jsonify(error="اكتب وصف المشكلة (5 حروف على الأقل)"), 400

    # النموذج بيدّي نسبة لكل خدمة، نرتبهم من الأعلى للأقل
    probs = model.predict_proba([text])[0]
    scores = sorted(zip(model.classes_, probs), key=lambda pair: pair[1], reverse=True)
    best_service, best_prob = scores[0]

    return jsonify(
        service=str(best_service),                 # أقرب خدمة
        confidence=round(float(best_prob), 3),     # نسبة الثقة (من 0 لـ 1)
        is_confident=bool(best_prob >= CONFIDENCE_LIMIT),
        scores=[{"service": str(s), "confidence": round(float(p), 3)} for s, p in scores],
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
