# Heart Disease Prediction - Streamlit Dashboard

Binary classification model predicting heart disease presence from clinical
attributes (age, cholesterol, blood pressure, chest pain type, ECG results,
etc.), trained on the merged UCI Heart Disease dataset (Cleveland, Hungarian,
Switzerland, VA), served through a Streamlit dashboard.

**Domain:** Supervised Learning - Classification
**Dataset:** UCI Heart Disease - 4 merged sources, 920 records - [link](https://archive.ics.uci.edu/dataset/45/heart+disease)
**Tools:** Python, Pandas, Scikit-learn, Matplotlib, Seaborn, Streamlit

For methodology, decisions made along the way, and what the results mean, see
[`PROJECT_REPORT.md`](PROJECT_REPORT.md).

## Results

| Metric | Score |
|---|---|
| Accuracy | 0.7880 |
| Precision | 0.7788 |
| Recall | 0.8627 |
| F1-Score | 0.8186 |
| ROC-AUC | 0.8966 |

Best hyperparameters (5-fold CV grid search): `C=0.01, solver=lbfgs`.

## Project Structure

```
heart-disease-prediction/
├── app.py                            # Streamlit dashboard
├── data/
│   ├── processed.cleveland.data
│   ├── processed.hungarian.data
│   ├── processed.switzerland.data
│   └── processed.va.data
├── src/
│   ├── data_loader.py                # loads + merges all 4 sources
│   ├── eda.py                        # missing values, correlation, outliers
│   ├── preprocess.py                 # imputation, encoding, scaling, split
│   ├── train.py                      # Logistic Regression + GridSearchCV
│   ├── evaluate.py                   # metrics, confusion matrix, ROC, coefficients
│   └── main.py                       # runs the full pipeline end-to-end
├── outputs/
│   ├── 01_class_distribution.png
│   ├── 02_correlation_heatmap.png
│   ├── 03_feature_boxplots.png
│   ├── 04_numeric_histograms.png
│   ├── 05_confusion_matrix.png
│   ├── 06_roc_curve.png
│   └── 07_feature_coefficients.png
├── models/
│   └── logistic_regression.joblib
├── requirements.txt
├── .gitignore
├── README.md
└── PROJECT_REPORT.md
```

## Setup

```bash
git clone https://github.com/aadhi5h/heart-disease-prediction
cd heart-disease-prediction
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run the full training pipeline:

```bash
cd src
python main.py
```

Launch the dashboard:

```bash
streamlit run app.py
```

## Team

| Name | Register No. |
|---|---|
| P S Aadhish | VML24AD092 |
| Abin Biju | VML24AD007 |
| Arya Krishnan | VML24AD037 |
| Devapriya C | VML24AD048 |
| Prajwal Pratheev | VML24AD091 |
| Muzeen K | VML24AD083 |

Built as part of PCADT503: Machine Learning course assignment