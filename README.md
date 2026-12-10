# Digital Marketing Campaign Conversion Prediction

## 🚀 Live Application

Try the deployed application here:

[Digital Marketing Campaign Conversion Predictor](https://digital-marketing-campaign-conversion-prediction-tharini.streamlit.app/)

## Project Overview
This project uses Machine Learning to predict whether a customer is likely to convert based on digital marketing campaign and customer engagement data.

The application provides an interactive interface built with Streamlit, allowing users to enter customer and campaign details and receive a predicted conversion probability.

## Project Objectives
- Predict customer conversion using machine learning.
- Analyse customer behaviour and campaign engagement.
- Explore factors associated with campaign conversion.
- Provide an interactive conversion prediction application.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Imbalanced-learn (SMOTENC)
- Streamlit
- Jupyter Notebook
- Power BI

## Machine Learning Model
- Algorithm: Gradient Boosting Classifier
- Imbalanced data handling: SMOTENC
- Classification threshold: 0.45
- Evaluation metrics: Accuracy, Precision, Recall, F1-score and Confusion Matrix.

## Model Performance
| Metric | Score |
|---|---:|
| Accuracy | 88.50% |
| Macro F1-score | 71.06% |
| Class 0 Recall | 44% |
| Class 1 Recall | 95% |

## Streamlit Application
The interactive application allows users to:
- Enter customer demographic details.
- Provide campaign and engagement information.
- Generate a conversion probability.
- View the predicted conversion outcome.

## Project Structure
```text
Digital-Marketing-Campaign/
├── app.py
├── requirements.txt
├── README.md
├── Digital-Marketing-Campaign.ipynb
└── Model/
    └── campaign_conversion_model.pkl
```

## Run Locally

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run app.py
```

## Important Note
This project is an educational machine-learning application. Predictions are model estimates and should not be interpreted as guaranteed customer behaviour or causal campaign effects.

## Author
Tharini K V | Data Science and AI Project | Boston Institute of Analytics
