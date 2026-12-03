# Sales Prediction using Machine Learning

This project predicts product sales based on advertising spend across **TV**, **Radio**, and **Newspaper** channels using **Linear Regression** (built for the **CodeAlpha Data Science Internship**).

## Repository Contents
- `sales_prediction.py` — Clean, end-to-end Python script for EDA, training, evaluation, and saving plots/model
- `Sales_Prediction.ipynb` — Jupyter Notebook version of the workflow
- `Sales.csv` — Advertising & Sales dataset (200 records)
- `images/` — Exploratory and evaluation visualizations
- `requirements.txt` — Python dependencies
- `.gitignore` — Standard Python/Jupyter ignore rules

## Dataset & Preprocessing
- **Rows:** 200 | **Features:** `TV`, `Radio`, `Newspaper` (non-predictive `Unnamed: 0` index column dropped) | **Target:** `Sales`
- **Train/Test Split:** 80% / 20% (`random_state=42`)
- **Algorithm:** Linear Regression (`scikit-learn`)

## Visualizations
| Correlation Heatmap | Actual vs Predicted |
| :---: | :---: |
| ![Correlation Heatmap](images/heatmap.png) | ![Actual vs Predicted](images/actual_vs_predicted.png) |

| Error Distribution | Feature Importance |
| :---: | :---: |
| ![Error Distribution](images/error_distribution.png) | ![Feature Importance](images/feature_importance.png) |

## How to Run
```bash
pip install -r requirements.txt
python sales_prediction.py
```
