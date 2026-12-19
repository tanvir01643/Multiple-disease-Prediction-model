# Multiple Disease Prediction System

A machine learning web application built with **Streamlit** and **scikit-learn** that predicts whether a person is likely to have **Diabetes** or **Heart Disease** based on clinical input parameters.

The repository includes the trained model artifacts, original datasets, Google Colab training notebooks, workflow diagrams, and the interactive Streamlit interface.

> **Disclaimer:** This project is intended for educational and demonstration purposes only and should not be used for medical diagnosis or treatment decisions.

---

## Features

- **Sidebar Navigation:** Switch smoothly between the **Diabetes Prediction** and **Heart Disease Prediction** pages using `streamlit-option-menu`.
- **Diabetes Prediction:** Uses a standardized **Support Vector Machine (linear kernel)** classifier across 8 diagnostic inputs.
- **Heart Disease Prediction:** Uses a **Logistic Regression** classifier across 13 clinical inputs.
- **Input Validation:** Alerts the user if any required field is left blank before running inference.
- **Pre-trained Models Included:** Serialized `.sav` pickle artifacts are ready to use out of the box—no retraining required to launch the app.

---

## Project Structure

```text
Multiple-disease-Prediction-model/
├── Colab code/
│   ├── Diabetes_.ipynb                     # Colab notebook for training the Diabetes SVM model & scaler
│   └── Heart_disease_prediction.ipynb      # Colab notebook for training the Heart Disease Logistic Regression model
├── medical dataset/
│   ├── diabetes.csv                        # PIMA Diabetes dataset (768 rows, 9 columns)
│   └── heart.csv                           # Heart disease dataset (303 rows, 14 columns)
├── picture/
│   ├── Gemini_Generated_Image_tm6aurtm6aurtm6a.jpeg   # Diabetes prediction ML workflow diagram
│   └── Gemini_Generated_Image_hqhnznhqhnznhqhn.jpeg   # Heart disease prediction ML workflow diagram
├── Saved model/
│   ├── diabetes_model.sav                  # Trained linear SVC model (pickle)
│   ├── diabetes_scaler.sav                 # Fitted StandardScaler for diabetes inputs (pickle)
│   └── heart_disease_model.sav             # Trained LogisticRegression model (pickle)
├── .gitignore                              # Git ignore rules for Python, Jupyter, venv, IDE, and OS files
├── multiple discease pred.py               # Main Streamlit web application
└── streamlit run command.txt.txt           # Placeholder text file (currently empty)
```

---

## Model Summary

| Disease | Dataset | Records (Train / Test) | Algorithm | Preprocessing | Train Accuracy | Test Accuracy | Saved Artifacts |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **Diabetes** | `medical dataset/diabetes.csv` | 768 (614 / 154) | `svm.SVC(kernel='linear')` | `StandardScaler` | 78.66% | 77.27% | `diabetes_model.sav`, `diabetes_scaler.sav` |
| **Heart Disease** | `medical dataset/heart.csv` | 303 (242 / 61) | `LogisticRegression()` | None | 85.12% | 81.97% | `heart_disease_model.sav` |

Both models use a stratified 80/20 train-test split (`test_size=0.2`, `random_state=2`).

---

## Notebooks

### 1. [`Colab code/Diabetes_.ipynb`](Colab%20code/Diabetes_.ipynb)

Trains and exports the diabetes classification model using the PIMA Diabetes dataset (`diabetes.csv`).

- **Libraries:** `numpy`, `pandas`, `scikit-learn` (`StandardScaler`, `train_test_split`, `svm`, `accuracy_score`), `pickle`.
- **Dataset:** 768 samples, 8 numeric features + binary `Outcome` (`0` = Non-Diabetic: 500, `1` = Diabetic: 268).
- **Features:** `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`.
- **Workflow:**
  1. Loads `/content/diabetes.csv` and performs exploratory checks (`head`, `shape`, `describe`, `Outcome` counts, and group means).
  2. Separates features (`X`) and target (`Y`), then standardizes `X` with `StandardScaler`.
  3. Splits into 614 training and 154 test samples (`test_size=0.2`, `stratify=Y`, `random_state=2`).
  4. Trains `svm.SVC(kernel='linear')`.
  5. Evaluates accuracy: **0.7866** on training data, **0.7727** on test data.
  6. Runs a sample single-instance prediction and saves both `diabetes_model.sav` and `diabetes_scaler.sav` via `pickle`.

> **Note:** In the current notebook, `StandardScaler` is fitted on the full feature set `X` prior to `train_test_split`. Fitting the scaler only on `X_train` is recommended if you plan to re-train or benchmark further to avoid data leakage.

![Diabetes Prediction Workflow](picture/Gemini_Generated_Image_tm6aurtm6aurtm6a.jpeg)

---

### 2. [`Colab code/Heart_disease_prediction.ipynb`](Colab%20code/Heart_disease_prediction.ipynb)

Trains and exports the heart disease classification model using `heart.csv`.

- **Libraries:** `numpy`, `pandas`, `scikit-learn` (`train_test_split`, `LogisticRegression`, `accuracy_score`), `pickle`.
- **Dataset:** 303 samples, 13 numeric features + binary `target` (`1` = Defective Heart: 165, `0` = Healthy Heart: 138), with no missing values.
- **Features:** `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`.
- **Workflow:**
  1. Mounts Google Drive and loads `/content/heart.csv`.
  2. Inspects the dataset (`head`, `tail`, `shape`, `info`, `isnull().sum()`, `describe`, and `target` counts).
  3. Separates features (`X`) and target (`Y`), then splits into 242 training and 61 test samples (`test_size=0.2`, `stratify=Y`, `random_state=2`).
  4. Trains `LogisticRegression()`.
  5. Evaluates accuracy: **0.8512** on training data, **0.8197** on test data.
  6. Runs a sample single-instance prediction and saves `heart_disease_model.sav` via `pickle`.

> **Note:** The default `LogisticRegression()` configuration triggers a scikit-learn `ConvergenceWarning` for `lbfgs` iterations; increasing `max_iter` or scaling the features will help it converge cleanly if you re-train.

![Heart Disease Prediction Workflow](picture/Gemini_Generated_Image_hqhnznhqhnznhqhn.jpeg)

---

## How to Run

### Prerequisites

- **Python 3.8+** (the notebooks were executed on Python 3.13 in Google Colab)
- Required Python packages:

```bash
pip install streamlit streamlit-option-menu scikit-learn numpy pandas
```

### 1. Clone the Repository

```bash
git clone https://github.com/tanvir01643/Multiple-disease-Prediction-model.git
cd Multiple-disease-Prediction-model
```

### 2. Check Model File Paths

In `multiple discease pred.py` (lines 6–8), the `.sav` files are currently loaded using hardcoded Windows paths:

```python
diabetes_model = pickle.load(open('D:/Multiple disease Prediction model/Saved model/diabetes_model.sav','rb'))
diabetes_scaler = pickle.load(open('D:/Multiple disease Prediction model/Saved model/diabetes_scaler.sav','rb'))
heart_disease_model = pickle.load(open('D:/Multiple disease Prediction model/Saved model/heart_disease_model.sav','rb'))
```

If you cloned the repository into a different folder or are running on macOS/Linux, update those lines to relative paths before launching:

```python
diabetes_model = pickle.load(open('Saved model/diabetes_model.sav', 'rb'))
diabetes_scaler = pickle.load(open('Saved model/diabetes_scaler.sav', 'rb'))
heart_disease_model = pickle.load(open('Saved model/heart_disease_model.sav', 'rb'))
```

### 3. Launch the Streamlit App

Run the following command from the repository root (note the exact filename spelling, including spaces):

```bash
streamlit run "multiple discease pred.py"
```

Streamlit will start a local server and automatically open the app in your browser (typically at `http://localhost:8501`).

### 4. Re-running the Training Notebooks (Optional)

- **Google Colab:** Upload the notebook from `Colab code/` to Google Colab, upload the corresponding CSV (`medical dataset/diabetes.csv` or `medical dataset/heart.csv`) to `/content/`, and run all cells. Download the generated `.sav` files into `Saved model/`.
- **Local Jupyter:** Update the CSV path in each notebook from `/content/...` to `../medical dataset/diabetes.csv` or `../medical dataset/heart.csv` (and remove the `google.colab` Drive mount cell in `Heart_disease_prediction.ipynb`), then run all cells.

---

## Author

- **Tanvir Ahmed Rabbi** — [@tanvir01643](https://github.com/tanvir01643)
