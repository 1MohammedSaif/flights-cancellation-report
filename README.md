# Flights Cancellation Report

A machine learning project analyzing flight cancellations using logistic regression to predict whether a flight will be cancelled based on various features.

## Overview

This project demonstrates a complete machine learning pipeline including:
- Data preprocessing and cleaning
- Exploratory data analysis (EDA)
- Feature scaling and normalization
- Model training using Logistic Regression
- Model evaluation and performance metrics
- Feature importance analysis

## Dataset

- **Source**: [Kaggle USDOT Flight Delays](https://www.kaggle.com/datasets/usdot/flight-delays?select=flights.csv)
- **Records**: 1,000 flight records (subset)
- **Target Variable**: Cancelled (binary classification)

**Important:** The `flights.csv` file is not included in the repository due to file size. You must download it manually:

1. Visit: https://www.kaggle.com/datasets/usdot/flight-delays?select=flights.csv
2. Download `flights.csv`
3. Place it in the project root directory (same folder as the notebook)
4. Run the notebook

## Project Structure

```
Flights Cancellation Report/
├── flights_cancellation.ipynb       # Main Jupyter notebook
├── README.md                      # Project documentation
├── requirements.txt               # Python dependencies
└── .gitignore                     # Git ignore rules
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/1MohammedSaif/flights-cancellation-report.git
cd flights-cancellation-report
```

2. Create a virtual environment (optional but recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Ensure your data file (`flights.csv`) is in the same directory
2. Open the Jupyter notebook:
```bash
jupyter notebook Practical_10_FDS.ipynb
```
3. Run all cells to execute the complete pipeline

## Key Libraries

- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computations
- **scikit-learn**: Machine learning algorithms
- **matplotlib**: Data visualization
- **seaborn**: Statistical data visualization

## Model Performance

The project trains a **Logistic Regression** model and evaluates it using:
- ROC-AUC Score
- Accuracy Score
- Confusion Matrix
- Classification Report
- Feature Coefficients

## Results & Visualizations

### Cancellation Reason Distribution
![Cancellation Reason Bar Plot](images/cancellatioreasonbarplot.png)

### Correlation Heatmap
![Correlation Heatmap](images/correlationheatmap.png)

### Scheduled Departure vs Departure Time
![Joint Grid Analysis](images/jointgridscheduleddepartureanddeparturetime.png)

### ROC AUC Curve
![ROC AUC Curve](images/roccurve.png)

## Author

Mohammed Saif

## Notes

- The dataset is loaded with 1,000 rows for demonstration
- Data cleaning includes handling missing values and feature scaling
- The model uses a 80-20 train-test split
