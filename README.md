# ReviewSense AI
### Customer Review Sentiment Analysis using Artificial Neural Network (ANN)

ReviewSense AI is a machine learning application that analyzes customer reviews and classifies them into Positive and Negative sentiments using an Artificial Neural Network.

## Features

- Professional interactive dashboard
- Single customer review sentiment prediction
- Bulk review analysis using CSV and Excel
- Positive and Negative sentiment visualization
- ANN model performance evaluation
- Accuracy, Precision, Recall and F1-Score
- Confusion Matrix visualization
- Incorrect prediction analysis
- Downloadable CSV reports

## Technologies Used

- Python
- Artificial Neural Network (ANN)
- TensorFlow / Keras
- Scikit-learn
- TF-IDF
- Pandas
- NumPy
- Streamlit
- Plotly

## Dataset

Sentiment Labelled Sentences Dataset.

- Amazon Reviews
- IMDb Reviews
- Yelp Reviews

Total Dataset: 3000 Reviews

## Model Performance

| Metric | Score |
|---|---:|
| Test Accuracy | 79.33% |
| Negative Precision | 0.81 |
| Negative Recall | 0.76 |
| Negative F1-Score | 0.79 |
| Positive Precision | 0.78 |
| Positive Recall | 0.83 |
| Positive F1-Score | 0.80 |

## ANN Architecture

- Input Layer: 3000 Features
- Hidden Layer 1: 128 Neurons (ReLU)
- Dropout: 0.3
- Hidden Layer 2: 64 Neurons (ReLU)
- Output Layer: 1 Neuron (Sigmoid)

## Project Structure

ReviewSense_AI/
- data/
- models/
- reports/
- Screenshots/
- app.py
- train_ann.py
- preprocess.py
- tfidf.py
- predict.py
- README.md

## How to Run

1. Clone the repository.
2. Install required libraries.
3. Run the Streamlit application.

```bash
pip install streamlit pandas numpy scikit-learn tensorflow plotly openpyxl joblib
streamlit run app.py
```

## Author

AIML Student | Deep Learning Project