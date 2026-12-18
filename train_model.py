"""Team 73 (DataPredictors) - saves the final Week 4 model for the Streamlit app.

Same data, split and model as 73_Week4_Modelling.ipynb:
Linear Regression, 80/20 split (random_state=42), log1p(absences),
0/1 binary columns, one-hot (drop first) for Mjob/Fjob/reason/guardian,
StandardScaler on the other numeric columns.
total_alcohol and parent_edu_avg are not used (the Week 4 rank fix: 41 features).

Everything is inside one scikit-learn Pipeline, so the app gives raw values
(e.g. school="GP", absences=4) and the pipeline does the encoding and scaling.
Run:  python train_model.py   ->  writes model.joblib
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

df = pd.read_csv("student-por.csv", sep=";")

BINARY = {  # value -> 0, value -> 1 (same mapping as the notebooks)
    "school": ["GP", "MS"], "sex": ["F", "M"], "address": ["R", "U"],
    "famsize": ["LE3", "GT3"], "Pstatus": ["A", "T"],
    "schoolsup": ["no", "yes"], "famsup": ["no", "yes"], "paid": ["no", "yes"],
    "activities": ["no", "yes"], "nursery": ["no", "yes"], "higher": ["no", "yes"],
    "internet": ["no", "yes"], "romantic": ["no", "yes"],
}
NOMINAL = ["Mjob", "Fjob", "reason", "guardian"]
NUMERIC = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
           "freetime", "goout", "Dalc", "Walc", "health", "G1", "G2"]
FEATURES = list(BINARY) + NOMINAL + NUMERIC + ["absences"]

X, y = df[FEATURES], df["G3"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

prep = ColumnTransformer([
    ("binary", OrdinalEncoder(categories=list(BINARY.values())), list(BINARY)),
    ("nominal", OneHotEncoder(drop="first", categories=[sorted(df[c].unique()) for c in NOMINAL]), NOMINAL),
    ("numeric", StandardScaler(), NUMERIC),
    ("log_absences", Pipeline([("log1p", FunctionTransformer(np.log1p)), ("scale", StandardScaler())]), ["absences"]),
])
model = Pipeline([("prep", prep), ("reg", LinearRegression())])
model.fit(X_train, y_train)

pred = model.predict(X_test)
print(f"Features after encoding: {model.named_steps['prep'].transform(X_train.head(1)).shape[1]}")
print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, pred)):.4f}")
print(f"Test MAE : {mean_absolute_error(y_test, pred):.4f}")
print(f"Test R2  : {r2_score(y_test, pred):.4f}")
for i in [209, 163, 642]:
    print(f"Row {i}: predicted {model.predict(X.loc[[i]])[0]:.2f}, actual {y[i]}")

joblib.dump(model, "model.joblib")
print("Saved model.joblib")
