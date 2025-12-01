import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import joblib

# 1. CSV load karo
df = pd.read_csv("data.csv")

# text aur label columns
X = df["text"]
y = df["label"]

# 2. Train-test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Text ko numbers me convert karo (TF-IDF)
vectorizer = TfidfVectorizer(stop_words="english")
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 4. Model select karo (Naive Bayes)
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# 5. Test data pe accuracy check karo
y_pred = model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc * 100:.2f}%")

# 6. Model aur vectorizer ko save karo
joblib.dump(model, "spam_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model aur vectorizer save ho gaye: spam_model.pkl, vectorizer.pkl")
