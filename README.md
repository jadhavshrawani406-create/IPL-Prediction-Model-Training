# IPL-Prediction-Model-Training
Regression model predicting IPL first-innings score from match-state data.


# IPL First-Innings Score Prediction

A regression model that predicts a team's final first-innings score mid-match, trained on ball-by-ball IPL data from Season 1 to 10 (2008–2017).

> Note: this is a **score prediction** model (regression), not a match-winner classifier.

## Dataset

- **Source:** [IPL ball-by-ball dataset, 2008–2017 (Kaggle)](https://www.kaggle.com/yuvrajdagur/ipl-dataset-season-2008-to-2017)
- **Size:** 76,014 rows → 40,108 after cleaning
- **Features used:** batting team, bowling team, current runs, wickets, overs, runs in last 5 overs, wickets in last 5 overs
- **Target:** final first-innings total

## Approach

1. Removed irrelevant columns (match id, date, venue, batsman, bowler, striker, non-striker).
2. Kept only the 8 teams that have stayed consistent across seasons, to avoid noise from renamed/defunct franchises.
3. Removed the first 5 overs of every innings, since early-innings state is too volatile to predict from reliably.
4. Label-encoded team names, then one-hot encoded and column-transformed them for modeling.
5. Split data 80/20 into train and test sets.
6. Trained and compared 6 regression models: Decision Tree, Linear Regression, Random Forest, Lasso Regression, SVR, and a neural network (MLPRegressor).
7. Selected the best-performing model and validated it against real match scorelines from the 2020 season.

## Results

| Model | Test R² |
|---|---|
| **Random Forest (selected)** | **93.08%** |
| Decision Tree | 86.13% |
| Neural Network (MLP) | 84.68% |
| Linear Regression | 65.91% |
| Lasso Regression | 64.96% |
| SVR | 57.45% |

Random Forest also had the lowest test error (MAE 4.6, RMSE 7.8 runs). Validated on 4 real 2020-season matches, with predictions landing within roughly 3–13 runs of the actual final score.

## Tech stack

Python · Pandas · NumPy · scikit-learn (DecisionTree, RandomForest, Lasso, SVR, MLPRegressor) · Seaborn (correlation heatmap, model comparison plot) · joblib (model export)

## How to run

1. Open `IPL_Prediction_Model_Training.ipynb` in Jupyter or Google Colab.
2. Download the dataset from the Kaggle link above and place it as referenced in the notebook.
3. Run all cells top to bottom.

## Possible improvements

- Add bowler/batsman-specific features back in with proper encoding, instead of dropping them entirely.
- Try gradient boosting (XGBoost/LightGBM), which often outperforms Random Forest on tabular sports data.
- Extend to predict match winner as a separate classification task alongside the score.
