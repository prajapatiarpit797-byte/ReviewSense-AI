import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix

# Project folders
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "reviews.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# 1. Load dataset
df = pd.read_csv(DATA_PATH)

X = df["review"].astype(str)
y = df["sentiment"].astype(int)

print("Dataset loaded:", len(df))
print(df["sentiment"].value_counts())

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 3. Convert text into TF-IDF features
vectorizer = TfidfVectorizer(
    max_features=3000,
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ANN needs numerical dense arrays
X_train_array = X_train_tfidf.toarray().astype("float32")
X_test_array = X_test_tfidf.toarray().astype("float32")

y_train_array = y_train.to_numpy().astype("float32")
y_test_array = y_test.to_numpy().astype("float32")

print("Training data shape:", X_train_array.shape)
print("Testing data shape:", X_test_array.shape)

# 4. Build ANN model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(3000,)),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

# 5. Compile model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# 6. Train model
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

history = model.fit(
    X_train_array,
    y_train_array,
    epochs=15,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

# 7. Evaluate model
loss, accuracy = model.evaluate(
    X_test_array,
    y_test_array,
    verbose=0
)

print("\nTest Accuracy:", round(accuracy * 100, 2), "%")

# 8. Predictions and evaluation report
probabilities = model.predict(X_test_array, verbose=0).flatten()
predictions = (probabilities >= 0.5).astype(int)

print("\nClassification Report:")
report = classification_report(
    y_test_array,
    predictions,
    target_names=["Negative", "Positive"]
)
print(report)

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test_array, predictions)
print(cm)

# 9. Inspect incorrect predictions
wrong_indices = np.where(predictions != y_test_array)[0]

print("\nIncorrect Predictions:", len(wrong_indices))

for i in wrong_indices[:10]:
    print("\nReview:", X_test.iloc[i])
    print("Actual:", int(y_test_array[i]))
    print("Predicted:", int(predictions[i]))
# Save incorrect predictions into CSV

wrong_reviews = pd.DataFrame({
    "Review": X_test.iloc[wrong_indices].values,
    "Actual Sentiment": y_test_array[wrong_indices],
    "Predicted Sentiment": predictions[wrong_indices]
})

wrong_reviews["Actual Sentiment"] = wrong_reviews["Actual Sentiment"].map({
    0: "Negative",
    1: "Positive"
})

wrong_reviews["Predicted Sentiment"] = wrong_reviews["Predicted Sentiment"].map({
    0: "Negative",
    1: "Positive"
})

wrong_reviews.to_csv(
    "reports/misclassified_reviews.csv",
    index=False
)

print("Incorrect predictions saved successfully!")
# 10. Save model and vectorizer
model.save(MODEL_DIR / "sentiment_model.keras")
joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.pkl")

with open(REPORT_DIR / "ann_results.txt", "w", encoding="utf-8") as file:
    file.write("ANN Test Accuracy: " + str(accuracy * 100) + "%\n\n")
    file.write(report)
    file.write("\nConfusion Matrix:\n")
    file.write(str(cm))

print("\nANN MODEL TRAINED AND SAVED SUCCESSFULLY!")