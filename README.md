# Network Intrusion Detection with Machine Learning

A multiclass machine learning project for detecting and classifying network traffic using the **CICIDS2017** dataset. The project compares multiple classification models and uses **SHAP** to analyze the final model's predictions.

## Overview

Network intrusion detection systems (IDS) monitor network traffic to identify potentially malicious activity. This project uses machine learning to classify network flows into different traffic and attack categories.

The project includes:

* Exploratory data analysis
* Data cleaning and preprocessing
* Feature reduction
* Multiclass classification
* Hyperparameter tuning
* Model evaluation
* SHAP-based model interpretation

The models evaluated include:

* SGD Logistic Regression
* Random Forest
* XGBoost

## Dataset

The project uses the **CICIDS2017** dataset, which contains labeled network flows representing benign traffic and multiple types of network attacks.

The dataset includes traffic from several days and contains attack categories such as:

* BENIGN
* DoS Hulk
* DDoS
* PortScan
* DoS GoldenEye
* FTP-Patator
* SSH-Patator
* DoS slowloris
* DoS Slowhttptest
* Bot
* Web Attack Brute Force
* Web Attack XSS
* Infiltration
* Web Attack SQL Injection
* Heartbleed

The combined dataset contains approximately 2.8 million network flows and 79 columns before preprocessing.

## Data Preprocessing

The preprocessing pipeline includes:

1. Removing whitespace from column names
2. Replacing infinite values with missing values
3. Removing redundant features
4. Removing constant features
5. Filling missing numerical values using the median
6. Removing duplicate rows
7. Encoding target labels using `LabelEncoder`
8. Splitting the data into training and testing sets using a stratified 80/20 split

Several redundant features were removed during preprocessing, including:

```text
Subflow Fwd Packets
Subflow Bwd Packets
Fwd Header Length.1
CWE Flag Count
SYN Flag Count
```

## Machine Learning Models

### SGD Logistic Regression

A multiclass Logistic Regression model using `SGDClassifier` was implemented as a baseline model.

### Random Forest

A Random Forest classifier was trained and tuned using cross-validation. Class weighting was used to help account for the class imbalance in the dataset.

### XGBoost

XGBoost was trained as a gradient-boosted tree model for multiclass classification.

The model uses:

* `multi:softprob` for multiclass probability predictions
* Histogram-based tree construction for efficiency
* Subsampling and feature subsampling
* Hyperparameter tuning using cross-validation

The best hyperparameters were selected using **macro F1-score**, giving equal importance to each class during model selection.

## Model Evaluation

The models are evaluated using metrics that are appropriate for a highly imbalanced multiclass dataset:

* Accuracy
* Precision
* Recall
* Macro F1-score
* ROC-AUC
* Classification report
* Confusion matrix

Macro F1-score is emphasized because it gives each class equal weight instead of allowing the majority classes to dominate the evaluation.

## SHAP Analysis

**SHAP (SHapley Additive exPlanations)** is used to interpret the final XGBoost model.

The analysis includes:

* Global feature importance
* Class-specific SHAP summary plots
* SHAP beeswarm plots
* SHAP dependence plots

The global analysis identifies which network features have the greatest influence on the model overall. Class-specific plots are used to examine how feature importance and direction differ between traffic classes.

## Technologies Used

| Tool | Use |
| --- | --- |
| Python | Data processing, model training, and evaluation |
| pandas | Loading and cleaning network traffic data |
| NumPy | Numerical operations |
| scikit-learn | Preprocessing, PCA, cross-validation, and evaluation metrics |
| XGBoost | Intrusion detection classifier |
| SHAP | Explaining model predictions |
| Matplotlib | Plotting results |
| Seaborn | Statistical visualizations |
| Joblib | Saving and loading trained models |
| Jupyter Notebook | Experiments and analysis |

**Dataset:** CICIDS2017 

## Dataset Setup

Download the CICIDS2017 dataset and place the CSV files inside:

```text
data/raw/CICIDS2017/
```

The raw dataset is excluded from version control because of its size.

## Running the Project

pip install -r requirements.txt

Open the Jupyter notebook:

```bash
jupyter notebook
```

Then open the project notebook and run the cells to reproduce the data preprocessing, model training, evaluation, and SHAP analysis.

## Limitations

### Computational Constraints

A standard Logistic Regression model was initially considered for the project, but training became too computationally expensive given the size of the CICIDS2017 dataset. With millions of network flows and many features, the training time and resource requirements were too high for the available environment. SGDClassifier with a logistic loss function was used instead because it provides a more scalable approximation of Logistic Regression by training incrementally on smaller batches of data.

### Class Imbalance

The CICIDS2017 dataset is highly imbalanced. Benign traffic and several common attack types make up most of the dataset, while some attack classes contain very few examples.

### Random Train/Test Split

The project uses a random row-level train/test split. Network flows from similar traffic scenarios may be related to each other, so a random split may produce an easier test set than a split based on entire days or traffic sessions.

### Rare Classes

Some attack categories contain very few examples, making their performance metrics less reliable and limiting how much can be learned from those classes.

### Model Interpretability

SHAP explains how the model makes predictions, but feature importance does not establish causal relationships. A feature having high SHAP importance means the model relies heavily on that feature, not that the feature itself causes a particular type of attack.

## Future Improvements

Potential improvements include:

* Evaluating day-level or session-level train/test splits
* Improving classification of extremely rare attack classes
* Testing additional class-imbalance techniques
* Feature engineering
* Model calibration
* More detailed per-class error analysis
* Testing on completely unseen network environments
