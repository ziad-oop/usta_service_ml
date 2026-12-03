# import os
# import joblib
# import pandas as pd
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.linear_model import LogisticRegression
# from sklearn.metrics import accuracy_score, classification_report
# from sklearn.model_selection import GroupShuffleSplit
# from sklearn.pipeline import make_pipeline

# # مكان الملفات (نفس فولدر السكريبت)
# folder = os.path.dirname(os.path.abspath(__file__))
# csv_path = os.path.join(folder, "usta_service_dataset.csv")
# model_path = os.path.join(folder, "service_model.joblib")


# # 1) نقرأ البيانات
# #    الأعمدة: description (وصف المشكلة) - service (الخدمة) - group (رقم المشكلة الأصلية)
# data = pd.read_csv(csv_path, encoding="utf-8-sig")
# print("number_lines:", len(data))
# print(data["service"].value_counts(), "\n")

# # 2) نقسم البيانات: 80% للتدريب و 20% للاختبار
# #    بنقسم حسب group عشان الجمل اللي من نفس المشكلة ما تتفرقش
# #    (لو اتفرقت النموذج هيشوف نفس المشكلة في التدريب والاختبار والدقة هتبقى مزيفة)
# splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
# train_rows, test_rows = next(splitter.split(data, groups=data["group"]))
# train = data.iloc[train_rows]
# test = data.iloc[test_rows]

# # 3) نبني النموذج، وهو خطوتين:
# #    أ) TfidfVectorizer: بيحوّل الجملة لأرقام (بيعد مقاطع الحروف، فبيتحمل الأخطاء الإملائية)
# #       strip_accents="unicode" بيشيل التشكيل وبيخلي (أ إ آ) كلهم (ا)
# #    ب) LogisticRegression: بيتعلم يربط الأرقام دي بنوع الخدمة
# model = make_pipeline(
#     TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), strip_accents="unicode"),
#     LogisticRegression(max_iter=2000, C=10),
# )

# # 4) التدريب
# model.fit(train["description"], train["service"])

# # 5) الاختبار: نشوف النموذج هيجاوب صح على جمل ما شافهاش قبل كده؟
# predictions = model.predict(test["description"])
# print("accuracy:", round(accuracy_score(test["service"], predictions), 3), "\n")
# print(classification_report(test["service"], predictions))

# # 6) نتدرب على كل البيانات (عشان النموذج النهائي يبقى أقوى) ونحفظه
# model.fit(data["description"], data["service"])
# joblib.dump(model, model_path)
# print("model_saved_at --> ", model_path, "\n")

# # 7) تجربة سريعة
# samples = [
#     "الكهربا بتفصل لما أشغل الفرن",
#     "الحوض بيسرب والمية على الأرض",
#     "المكيف مش بيبرد وصوته عالي",
#     "ازيك عامل ايه",
# ]
# for text in samples:
#     probs = model.predict_proba([text])[0]
#     best = probs.argmax()
#     print(text, "->", model.classes_[best], round(probs[best], 2))



import os
import pandas as pd
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# 1. Read dataset
folder = os.path.dirname(os.path.abspath(__file__))
data = pd.read_csv(os.path.join(folder, "usta_service_dataset.csv"))

print("Number of rows:", len(data))
print(data["service"].value_counts())


# 2. Split data
splitter = GroupShuffleSplit(test_size=0.2, random_state=42)

train_index, test_index = next(
    splitter.split(data, groups=data["group"])
)

train = data.iloc[train_index]
test = data.iloc[test_index]


# 3. Create model
model = make_pipeline(
    TfidfVectorizer(analyzer="char", ngram_range=(2, 5)),
    LogisticRegression(max_iter=2000, C=10)
)


# 4. Train model
model.fit(train["description"], train["service"])


# 5. Evaluate model
predictions = model.predict(test["description"])

print("Accuracy:", accuracy_score(test["service"], predictions))
print(classification_report(test["service"], predictions))


# 6. Train with all data and save
model.fit(data["description"], data["service"])

joblib.dump(model, os.path.join(folder, "service_model.joblib"))

print("Model saved successfully!")


# 7. Test examples
samples = [
    "الكهربا بتفصل لما أشغل الفرن",
    "الحوض بيسرب والمية على الأرض",
    "المكيف مش بيبرد وصوته عالي",
    "ازيك عامل ايه"
]

for sentence in samples:
    prediction = model.predict([sentence])[0]
    probability = max(model.predict_proba([sentence])[0])

    print(sentence, "-->", prediction, probability)
