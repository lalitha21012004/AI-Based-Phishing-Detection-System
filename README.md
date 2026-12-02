AI Security & Classification System

A real-time phishing URL detection and multi-dataset classification dashboard built with Scikit-learn, TensorFlow, Hugging Face Datasets, Matplotlib, and Streamlit (Week 3 — Pynexia Technology AI Internship).

Features

Multi-Source Datasets & Sample Fusion: Supports Hugging Face datasets (pirocheto/phishing-url and shawhin/phishing-site-classification), Phishing URLs (Built-in), Sklearn Iris (Multi-Class), Sklearn Breast Cancer (Binary), and Custom URL CSV uploads—with an option to merge and deduplicate Hugging Face or CSV samples with built-in URLs.

Combined Feature Preprocessing (ColumnTransformer):

URL Mode: Combines 16 extracted lexical, structural, and domain features (StandardScaler) with 80 character n-gram TF-IDF features (TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))).

Tabular Mode: Combines numeric features with degree-2 interaction features (PolynomialFeatures + StandardScaler).

Scikit-learn & TensorFlow Models: Switch between Random Forest (Balanced) (n_jobs=-1), Logistic Regression (Balanced), and a TensorFlow MLP Neural Network (64 -> Dropout(0.2) -> 32 -> output) with balanced class weights and EarlyStopping.

Live Predictions & Score Sequence: Test any URL (or interactive feature sliders) and log predictions into a live Prediction Score Sequence plot.

Evaluation Metrics & Sequence Graphs: Inspect Precision, Recall, F1-Score, ROC-AUC, a Confusion Matrix, a Per-Class Classification Report Bar Chart, a Classification Report Sequence Graph (across decision thresholds or training-data sizes), and TensorFlow Training Epoch Curves.

Tech Stack

Language: Python 3.10+ (urllib.parse, re, Shannon character entropy)

ML & Preprocessing: Scikit-learn (ColumnTransformer, TfidfVectorizer, PolynomialFeatures, StandardScaler, RandomForestClassifier, LogisticRegression)

Deep Learning: TensorFlow / Keras (Sequential MLP with EarlyStopping and balanced class weights)

Datasets: Hugging Face datasets (pirocheto/phishing-url, shawhin/phishing-site-classification), sklearn.datasets (Iris, Breast Cancer), and custom CSV upload

UI & Visualization: Streamlit, Matplotlib, Pandas, and NumPy

Installation & Usage

Install dependencies:

pip install streamlit scikit-learn tensorflow datasets pandas numpy matplotlib


Run the Streamlit application:

streamlit run phishing_detection_system.py


Explore the dashboard:

Choose a Dataset and Classifier in the sidebar.

Use Live Predictions to scan URLs and log prediction confidence sequences.

Open Evaluation Metrics & Sequence to analyze confusion matrices and how classification_report metrics vary across thresholds or training sizes.

Project Structure

.
├── phishing_detection_system.py               # Main Streamlit + Scikit-learn + TensorFlow app
├── Phishing_Detection_System_Documentation.pdf  # Single-page technical documentation
└── README.md                                  # Project setup and usage guide
