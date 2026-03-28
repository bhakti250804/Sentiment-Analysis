from flask import Flask, request, jsonify, render_template
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

app = Flask(__name__)

# Try to load the trained models
try:
    model = joblib.load('logistic_regression_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    print("Models loaded successfully.")
except Exception as e:
    print("Warning: Could not load the model files. Please run sentiment.py first.", e)
    model = None
    vectorizer = None

def preprocess_text(text):
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower()
    words = text.split()
    
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    cleaned_words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    return ' '.join(cleaned_words)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or vectorizer is None:
        return jsonify({'error': 'Models are not loaded.'}), 500
        
    data = request.json
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided'}), 400
        
    text = data['text']
    cleaned_text = preprocess_text(text)
    
    if not cleaned_text:
        return jsonify({'sentiment': 'Neutral', 'confidence': 0.0})
        
    vec_text = vectorizer.transform([cleaned_text])
    
    prediction = model.predict(vec_text)[0]
    probabilities = model.predict_proba(vec_text)[0]
    
    sentiment = "Positive" if prediction == 1 else "Negative"
    confidence = float(max(probabilities)) * 100
    
    return jsonify({
        'sentiment': sentiment,
        'confidence': confidence
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
