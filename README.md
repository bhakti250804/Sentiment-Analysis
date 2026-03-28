# Sentiment Analysis Web Application

This project is an end-to-end Sentiment Analysis Machine Learning application. It includes a custom-trained Natural Language Processing (NLP) model that classifies text (like movie reviews) into **Positive** or **Negative** sentiments, and a Flask web interface to interact with the model.

## Project Structure

* `sentiment.py`: The machine learning pipeline script. It handles dataset loading, text preprocessing (cleaning, stopword removal, lemmatization), feature extraction (TF-IDF), model training (Logistic Regression & Naive Bayes), evaluation, and exporting the trained model to disk.
* `app.py`: A Flask web server that loads the pre-trained Logistic Regression model and vectorizer to serve predictions through a REST API and web UI.
* `templates/index.html`: The front-end user interface for the application.
* `IMDB Dataset.csv`: The dataset used to train the classification models (must be present in the directory before running `sentiment.py`).

## Requirements

Ensure you have Python installed. You can install the required packages using `pip`:

```bash
pip install pandas numpy scikit-learn nltk flask joblib
```

> **Note**: The `sentiment.py` script will automatically download the required NLTK datasets (`stopwords`, `wordnet`) upon its first run.

## Usage

### 1. Training the Model
If you need to re-train the models or if the `.pkl` files are missing, run the training script:
```bash
python sentiment.py
```
This will process the `IMDB Dataset.csv` (using a sample of 5,000 reviews for speed), train the models, and output `logistic_regression_model.pkl` and `tfidf_vectorizer.pkl`.

### 2. Running the Web App
To start the Flask backend and access the web interface, run:
```bash
python app.py
```
Once the server is running, open your browser and navigate to `http://127.0.0.1:5000/`.

## API Endpoint
The application exposes a `/predict` endpoint that accepts POST requests.

**Endpoint:** `POST /predict`
**Content-Type:** `application/json`

**Request Body Example:**
```json
{
  "text": "This product is absolutely fantastic!"
}
```

**Response Example:**
```json
{
  "confidence": 98.45,
  "sentiment": "Positive"
}
```

## How It Works
1. **Preprocessing**: Text is cleaned by stripping HTML tags and special characters, converting to lowercase, and removing English stopwords. Words are then lemmatized to their base form.
2. **Vectorization**: The cleaned text is transformed into numerical features using Term Frequency-Inverse Document Frequency (TF-IDF).
3. **Classification**: A trained Logistic Regression model evaluates the features to predict sentiment alongside a confidence score.
