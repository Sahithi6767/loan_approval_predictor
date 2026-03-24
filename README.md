# loan_approval_project

## 📌 Project Overview

A Streamlit app to predict loan approval risk using a pre-trained machine learning model. This project computes key financial ratios from user input, then evaluates applicant risk as **Safe** or **High Risk**.

## 🚀 Features

- User-friendly web UI with Streamlit
- Input controls for applicant income, loan amount, property value, interest rate, upfront charges, and term
- Derived features:
  - loan_to_income_ratio
  - LTV_percent (Loan-to-Value)
  - interest_burden
  - emi_to_income_ratio
  - upfront_charge_percent
  - long_term_flag
- Predicts probabilities for Safe vs Risky using a joblib model
- Hybrid rule-based override (LTV < 50 and loan_to_income_ratio < 1 => Safe)
- Model downloaded automatically from Google Drive if missing

## 🧩 Files

- `app.py`: main Streamlit application and prediction pipeline
- `requirements.txt`: Python dependencies
- `final_loan_model.joblib`: trained model (automatically downloaded at runtime)
- `README.md`: project documentation

## 🛠️ Tech Stack

- Python 3.x
- Streamlit
- pandas
- numpy
- scikit-learn
- joblib
- gdown

## ⚙️ Setup Instructions

1. Clone the repository:

```bash
git clone <repo-url>
cd loan_approval_project
```

2. Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate   # Windows
# or
source venv/bin/activate # macOS/Linux
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the app:

```bash
streamlit run app.py
```

5. Open the URL shown in the terminal (usually http://localhost:8501).

## 🧪 How it works

- The app downloads `final_loan_model.joblib` from Google Drive if not found locally.
- User inputs are transformed into financial features.
- Model produces a two-class probability: Safe vs Risky.
- If the hybrid rule triggers (low LTV and low loan-to-income), the applicant is marked safe immediately.
- Otherwise, result depends on `risk_prob > 0.7` threshold.

## 💡 Notes

- Update the Google Drive URL inside `app.py` if your model location changes.
- Adjust `threshold = 0.7` to tune sensitivity/specificity.
- For production, consider persisting the model in the repo or cloud storage with access control.

## 🧹 Next Improvements

- Add validation on inputs (non-negative, realistic ranges)
- Add model training notebook and reproducible pipeline
- Support CSV upload to score multiple applicants at once
- Add classification report and ROC curve for evaluation
