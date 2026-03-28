import pandas as pd
import numpy as np
import re
import nltk
import joblib
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# Download necessary NLTK data (run once)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

def preprocess_text(text):
    """
    Cleans the input text by removing special characters, converting to lowercase,
    removing stopwords, and applying lemmatization.
    """
    # 1. Remove HTML tags and non-alphabetic characters
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # 2. Convert to lowercase
    text = text.lower()
    
    # 3. Tokenize (split into words)
    words = text.split()
    
    # 4. Remove stopwords and Lemmatize
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    
    cleaned_words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    
    return ' '.join(cleaned_words)

def main():
    # ==========================================
    # 1. Load the Dataset
    # ==========================================
    dataset_path = 'IMDB Dataset.csv' 
    
    try:
        print(f"Loading dataset from {dataset_path}...")
        df = pd.read_csv(dataset_path)
    except FileNotFoundError:
        print(f"Error: Could not find {dataset_path}.")
        print("Please download the dataset and place it in the same folder as this script.")
        return

    # Remove or comment out this line to train on the full dataset
    df = df.sample(n=5000, random_state=42)

    # Encode labels (positive -> 1, negative -> 0)
    df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})
    
    # Drop rows with missing values
    df.dropna(inplace=True)

    # ==========================================
    # 2. Text Preprocessing
    # ==========================================
    print("Preprocessing text data...")
    df['cleaned_review'] = df['review'].apply(preprocess_text)

    # ==========================================
    # 3. Train-Test Split
    # ==========================================
    X = df['cleaned_review']
    y = df['sentiment']
    
    print("Splitting data into training and testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # ==========================================
    # 4. Feature Extraction (TF-IDF)
    # ==========================================
    print("Extracting features using TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=5000)
    
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # ==========================================
    # 5. Train Classifiers
    # ==========================================
    # We will train two models: Logistic Regression and Naive Bayes
    print("\nTraining Logistic Regression Classifier...")
    log_reg = LogisticRegression(max_iter=1000)
    log_reg.fit(X_train_tfidf, y_train)

    print("Training Naive Bayes Classifier...")
    nb_classifier = MultinomialNB()
    nb_classifier.fit(X_train_tfidf, y_train)

    # ==========================================
    # 6. Sentiment Prediction & Evaluation
    # ==========================================
    def evaluate_model(model, name, X_test, y_test):
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        print(f"\n--- {name} Evaluation ---")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['negative', 'positive']))

    evaluate_model(log_reg, "Logistic Regression", X_test_tfidf, y_test)
    evaluate_model(nb_classifier, "Naive Bayes", X_test_tfidf, y_test)

    # ==========================================
    # Save the Models for Frontend Use
    # ==========================================
    print("\nSaving models to disk...")
    joblib.dump(log_reg, 'logistic_regression_model.pkl')
    joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
    print("Models saved successfully!")

    # ==========================================
    # 7. Predict on New Data
    # ==========================================
    print("\n--- Testing with Custom Reviews ---")
    custom_reviews = [
        "This product is absolutely fantastic! Best purchase I've ever made.",
        "Terrible experience, it broke after one day. Do not buy."
    ]
    
    cleaned_custom = [preprocess_text(rev) for rev in custom_reviews]
    custom_tfidf = vectorizer.transform(cleaned_custom)
    
    predictions = log_reg.predict(custom_tfidf)
    
    for review, pred in zip(custom_reviews, predictions):
        sentiment = "Positive" if pred == 1 else "Negative"
        print(f"Review: '{review}' --> Sentiment: {sentiment}")

if __name__ == "__main__":
    main()
