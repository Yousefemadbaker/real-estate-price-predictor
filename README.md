# Real Estate Price Predictor

A machine learning project that estimates real estate prices using property details such as area, number of rooms, property type, and location.

## Project Structure

- `Dataset Files/`: contains the project datasets.
- `Scripts/`: contains the data exploration, model training, and application code.
- `Scripts/Deployment/`: contains the Streamlit app and deployment files.
- `PDF Files/`: contains the project proposal and report.

## Requirements

- Python
- The libraries listed in `Scripts/Deployment/requirements.txt`

## Run the Streamlit App

Install the required libraries:

```bash
pip install -r Scripts/Deployment/requirements.txt
Run the app:
streamlit run Scripts/Deployment/Deployment.py
Model
The project compares several regression models using MAE, RMSE, and R². The predicted price is an estimate and may differ from the actual selling price.
Team
1. Yousef Emad Bakr Hassanin
2. Mostafa Shaaban Abdelrahim Ahmed Zein
