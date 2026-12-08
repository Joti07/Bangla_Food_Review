# Bangla Food Review Sentiment Classifier
An end-to-end Natural Language Processing (NLP) and Machine Learning pipeline built to classify customer satisfaction from Bangla food and restaurant reviews.

## Motivation
With the rapid growth of online food delivery platforms in Bangladesh, thousands of customer reviews are posted daily in Bangla. Analyzing this feedback manually is time-consuming, and Bangla NLP presents unique challenges such as morphological richness, informal phrasing, punctuation noise, and scarce preprocessing tools compared to English.

## Overview
This project implements a text classification workflow that tokenizes Bangla review comments using `bnltk`, transforms text into numerical Bag-of-Words features, and benchmarks five supervised Machine Learning classifiers to predict customer satisfaction (`Satisfied` vs. `Not Satisfied`).

## Methodology & Pipeline
1. **Text Normalization & Tokenization:**
   * Tokenized 301 Bangla food review comments using `bnltk` (`Tokenizers().bn_word_tokenizer()`), stripping punctuation and normalizing word boundaries.
2. **Feature Engineering:**
   * Converted tokenized Bangla text into numerical vectors using `CountVectorizer(max_features=1500)`, generating a `301 × 345` Bag-of-Words feature matrix.
3. **Train-Test Split:**
   * Partitioned the feature matrix into **80% training (240 samples)** and **20% testing (61 samples)** sets (`random_state=0`).
4. **Model Training & Evaluation:**
   * Trained and compared five classification algorithms using Accuracy, Precision, Recall, F1-Score, and Confusion Matrices.

## Model Performance

Evaluation results on the test set (`n = 61`, weighted averages):

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest (`n_estimators=100`)** | **85.25%** | **0.84** | **0.85** | **0.84** |
| Logistic Regression | 81.97% | 0.80 | 0.82 | 0.77 |
| K-Nearest Neighbors (`n_neighbors=5`) | 80.33% | 0.79 | 0.80 | 0.80 |
| Decision Tree | 75.41% | 0.78 | 0.75 | 0.76 |
| Gaussian Naive Bayes | 70.49% | 0.79 | 0.70 | 0.73 |


  > **Best Performing Model:** **Random Forest** achieved the highest test accuracy at **85.25%** and a weighted F1-score of **0.84**.

## Tech Stack
* **Language:** Python 3.x
* **Data Manipulation & Visualization:** NumPy, Pandas, Matplotlib
* **Bangla NLP:** `bnltk` (`bn_word_tokenizer`)
* **Machine Learning:** Scikit-learn (`CountVectorizer`, `RandomForestClassifier`, `LogisticRegression`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `GaussianNB`)


## Future Improvements
* **Multi-Label Classification:** Extend the pipeline beyond binary satisfaction to simultaneously predict all annotated review dimensions (`Unsatisfied`, `Average`, `Hygienic`, `Unhygienic`, `Irrelevant`, and `Aggressive`).
* **Class Imbalance Handling:** Apply oversampling techniques (such as SMOTE) or class-weight adjustments to boost minority-class recall.
* **Transformer Fine-Tuning:** Benchmark **BanglaBERT** and TF-IDF + SVM pipelines against the Bag-of-Words baseline.

