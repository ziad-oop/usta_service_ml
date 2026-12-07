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
OTHER_LABEL = "other"   # label for "not a service request"
TEST_SIZE = 0.2         # 20% of the data is kept for testing
SEED = 42               # same seed = same results every run

random.seed(SEED)


# ===========================================================================
# 1. LOAD THE DATASET
# Columns:
#   description - the problem text written by the user
#   service     - the label (plumbing, electricity, AC)
#   group       - an ID linking rows that are variations of the same problem
# ===========================================================================
folder = os.path.dirname(os.path.abspath(__file__))
data = pd.read_csv(
    os.path.join(folder, "usta_service_dataset.csv"),
    encoding="utf-8-sig",
)

# Make every group ID a string, so real and synthetic IDs can be mixed safely
data["group"] = data["group"].astype(str)

print("Real rows:", len(data))
print(data["service"].value_counts(), "\n")


# ===========================================================================
# 2. ADD AN "OTHER" CLASS
# A logistic regression can only choose between classes it has seen.
# Without "other", every input (even keyboard mashing) is forced into a service.
# These examples teach the model that "none of these" is a valid answer.
# ===========================================================================

# --- Ingredients for fake nonsense ---
letters = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
keyboard_rows = ["ضصثقفغعهخحجد", "شسيبلاتنمكط", "ئءؤرلاىةوزظ"]  # the 3 Arabic keyboard rows
latin = "abcdefghijklmnopqrstuvwxyz0123456789"

# --- Real sentences that are not service requests (add your own!) ---
small_talk = [
    "ازيك عامل ايه",
    "صباح الخير",
    "شكرا ليك",
    "مرحبا",
    "انت مين",
    "عايز اكل بيتزا",
    "الجو حر اوي",
    "مين كسب المباراة",
    "السلام عليكم",
]


def junk():
    """Make one fake nonsense text (1 to 3 chunks of 4 to 12 characters)."""
    # Pick a source: a keyboard row, all letters, ONE repeated letter, or latin/digits
    pool = random.choice(keyboard_rows + [letters, random.choice(letters), latin])

    chunks = []
    for _ in range(random.randint(1, 3)):
        length = random.randint(4, 12)
        chunks.append("".join(random.choices(pool, k=length)))

    return " ".join(chunks)


# Make "other" about the size of one real class, so it doesn't dominate
n_other = len(data) // data["service"].nunique()
texts = small_talk + [junk() for _ in range(n_other)]

other = pd.DataFrame({
    "description": texts,
    "service": OTHER_LABEL,
    "group": [f"other_{i}" for i in range(len(texts))],  # each row is its own group
})

data = pd.concat([data, other], ignore_index=True)

print("Rows after adding 'other':", len(data), "\n")


# ===========================================================================
# 3. SPLIT INTO TRAIN AND TEST
# Splitting by group keeps all variations of the same problem on one side.
# Otherwise the model would see the same problem in training and in the test,
# and the accuracy would look better than it really is.
# ===========================================================================
splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
train_rows, test_rows = next(splitter.split(data, groups=data["group"]))

train = data.iloc[train_rows]
test = data.iloc[test_rows]


# ===========================================================================
# 4. BUILD THE MODEL
# Step A - TF-IDF: turns text into numbers by counting letter groups (2 to 5
#          letters inside each word). This tolerates typos and dialect.
#          strip_accents="unicode" removes diacritics and merges أ/إ/آ into ا
# Step B - Logistic Regression: learns which numbers mean which service.
#          It also gives probabilities, which the API uses as a confidence score.
# ===========================================================================
model = make_pipeline(
    TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), strip_accents="unicode"),
    LogisticRegression(max_iter=2000, C=10),
)


# ===========================================================================
# 5. TRAIN AND EVALUATE
# Train on the training split only, then test on rows the model never saw.
# ===========================================================================
model.fit(train["description"], train["service"])

predictions = model.predict(test["description"])

print("Accuracy:", round(accuracy_score(test["service"], predictions), 3))
print(classification_report(test["service"], predictions))


# ===========================================================================
# 6. RETRAIN ON ALL DATA AND SAVE
# The test split was only for measuring quality.
# The final model learns from every row, then is saved for the Flask API.
# ===========================================================================
model.fit(data["description"], data["service"])

joblib.dump(model, os.path.join(folder, "service_model.joblib"))

print("Model saved!\n")


# ===========================================================================
# 7. QUICK CHECK
# The first two are real requests and should get a service.
# The last three are nonsense and should come out as "other" or low confidence.
# ===========================================================================
examples = [
    "الكهربا بتفصل لما أشغل الفرن",     # real: electricity
    "الحوض بيسرب والمية على الأرض",     # real: plumbing
    "ازيك عامل ايه",                     # small talk
    "لسلسيبسيبللبس",                     # keyboard mashing
    "asdfghjkl",                         # latin mashing
]

for text in examples:
    probs = model.predict_proba([text])[0]
    best = probs.argmax()

    print(text, "-->", model.classes_[best], round(probs[best], 2))