import os
import optuna
import mlflow
import pandas as pd
import mlflow.sklearn
import optuna.visualization as vis
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from mlflow.models.signature import infer_signature

data = pd.read_csv('medical_insurance.csv')
encoder = OneHotEncoder(drop='first')
encoder.fit(data[['sex', 'region', 'smoker']])
data[encoder.get_feature_names_out()] = encoder.transform(data[['sex', 'region', 'smoker']]).toarray()
data.drop(['sex', 'region', 'smoker'], axis=1, inplace=True)

scaler = StandardScaler()
X = data.drop('charges', axis=1)
y = data['charges']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler.fit(X_train)
X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)

storage_path = "sqlite:///optuna_insurance.db"

study = optuna.create_study(
    study_name="optuna_medical_insurance",
    direction='maximize',
    storage=storage_path,
    load_if_exists=True
)
def objective(trial):
    
    n_estimators = trial.suggest_int('n_estimators', 50, 500)
    max_depth = trial.suggest_int('max_depth', 5, 30)
    min_samples_split = trial.suggest_int('min_samples_split', 2, 10)
    min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 5)
    
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    
    return r2

study.optimize(objective, n_trials=10)

print("Best params:", study.best_params)
print("Best score:", study.best_value)

##Ver base SQLite
import sqlite3
import pandas as pd

conn = sqlite3.connect("optuna_insurance.db")

print(pd.read_sql("SELECT name FROM sqlite_master WHERE type='table';", conn))

print(pd.read_sql("SELECT * FROM study;", conn))
print(pd.read_sql("SELECT * FROM trial;", conn))
print(pd.read_sql("SELECT * FROM trial_param;", conn))