"""
Train a text classifier that maps a user's problem description to a service
(electricity / plumbing / AC), or to "other" when it is not a service request.

Input : one or more CSV files with the columns  description, service, group
Output: service_model.joblib  (a scikit-learn pipeline used by the Flask API)
"""

import os
import random

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline


# ===========================================================================
# SETTINGS
# ===========================================================================
DATASET_FILES = ["services_ar.csv", "services_en.csv", "service_egy.csv"]
MODEL_FILE = "service_model.joblib"

OTHER_LABEL = "other"   # label for "not a service request"
TEST_SIZE = 0.2         # share of groups kept aside for testing
SEED = 42               # same seed = same split and same junk every run

random.seed(SEED)
folder = os.path.dirname(os.path.abspath(__file__))


# ===========================================================================
# 1. LOAD THE DATASETS
# Columns in every file:
#   description - the problem text written by the user
#   service     - the label
#   group       - an ID linking rows that are variations of the same problem
# ===========================================================================
parts = []
for name in DATASET_FILES:
    part = pd.read_csv(os.path.join(folder, name), encoding="utf-8-sig")
    # Prefix the group ID with the file name. Different files reuse the same
    # numbers, and unrelated rows must never share a group in the split below.
    part["group"] = name + "_" + part["group"].astype(str)
    parts.append(part)

# Identical sentences in two files would leak between train and test
data = pd.concat(parts, ignore_index=True).drop_duplicates(subset="description")

print("Real rows:", len(data))
print(data["service"].value_counts(), "\n")


# ===========================================================================
# 2. ADD AN "OTHER" CLASS
# Logistic regression can only choose among classes it has seen. Without
# "other", every input, even keyboard mashing, is forced into a service.
# These examples teach the model that "none of these" is a valid answer.
# ===========================================================================

# --- Real sentences that are not service requests (add more of your own) ---
small_talk = [
    # Egyptian / standard Arabic
    "ازيك عامل ايه", "صباح الخير", "شكرا ليك", "مرحبا", "انت مين",
    "عايز اكل بيتزا", "الجو حر اوي", "مين كسب المباراة", "السلام عليكم",
    # English (needed because English service data is now in the training set)
    "hello how are you", "good morning", "thank you so much", "who are you",
    "what is the weather today", "i want to order pizza", "who won the match",
]

# --- Ingredients for fake nonsense (keyboard mashing) ---
ARABIC_LETTERS = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
ARABIC_KEYBOARD_ROWS = ["ضصثقفغعهخحجد", "شسيبلاتنمكط", "ئءؤرلاىةوزظ"]
LATIN_AND_DIGITS = "abcdefghijklmnopqrstuvwxyz0123456789"


def make_junk():
    """Return one fake nonsense text: 1-3 chunks of 4-12 random characters."""
    # Source of characters: a keyboard row, all letters, one repeated letter,
    # or latin/digits. This mimics the different ways people mash a keyboard.
    pool = random.choice(
        ARABIC_KEYBOARD_ROWS
        + [ARABIC_LETTERS, random.choice(ARABIC_LETTERS), LATIN_AND_DIGITS]
    )
    chunks = [
        "".join(random.choices(pool, k=random.randint(4, 12)))
        for _ in range(random.randint(1, 3))
    ]
    return " ".join(chunks)


# Make "other" about the size of one real service so it does not dominate
n_junk = len(data) // data["service"].nunique()
other_texts = small_talk + [make_junk() for _ in range(n_junk)]

other = pd.DataFrame({
    "description": other_texts,
    "service": OTHER_LABEL,
    "group": [f"other_{i}" for i in range(len(other_texts))],  # one group per row
})

data = pd.concat([data, other], ignore_index=True)
print("Rows after adding 'other':", len(data), "\n")


# ===========================================================================
# 3. SPLIT INTO TRAIN AND TEST
# Split by group so all variations of one problem land on the same side.
# Otherwise the model sees near-copies of test rows during training and the
# accuracy looks better than it really is.
# ===========================================================================
splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
train_idx, test_idx = next(splitter.split(data, groups=data["group"]))

train = data.iloc[train_idx]
test = data.iloc[test_idx]


# ===========================================================================
# 4. BUILD THE MODEL
# A) TF-IDF on character n-grams (2-5 letters inside words): tolerant to
#    typos and dialect. strip_accents="unicode" removes diacritics and merges
#    the alef forms (أ / إ / آ) into ا.
# B) Logistic regression: learns which n-grams point to which service, and
#    gives probabilities that the API uses as a confidence score.
# ===========================================================================
model = make_pipeline(
    TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), strip_accents="unicode"),
    LogisticRegression(max_iter=2000, C=10),
)


# ===========================================================================
# 5. TRAIN AND EVALUATE
# Fit on the training split only, then score on groups the model never saw.
# ===========================================================================
model.fit(train["description"], train["service"])
predictions = model.predict(test["description"])

print("Accuracy:", round(accuracy_score(test["service"], predictions), 3))
print(classification_report(test["service"], predictions))


# ===========================================================================
# 6. RETRAIN ON ALL DATA AND SAVE
# The split was only for measuring quality. The final model learns from every
# row, then is saved for the Flask API.
# ===========================================================================
model.fit(data["description"], data["service"])
joblib.dump(model, os.path.join(folder, MODEL_FILE))
print("Model saved:", MODEL_FILE, "\n")


# ===========================================================================
# 7. QUICK SANITY CHECK
# Real requests should get a service; small talk and mashing should get
# "other" or a low confidence.
# ===========================================================================
examples = [
    "الكهربا بتفصل لما أشغل الفرن",   # real: electricity
    "الحوض بيسرب والمية على الأرض",
     "الصنبور يسرب المياه",
    "the panal is not gitting power ",   # real: plumbing
    "ازيك عامل ايه",                   # small talk
    "لسلسيبسيبللبس",                   # Arabic keyboard mashing
    "asdfghjkl",                       # Latin keyboard mashing
]

for text in examples:
    probs = model.predict_proba([text])[0]
    best = probs.argmax()
    print(f"{text} --> {model.classes_[best]} ({probs[best]:.2f})")