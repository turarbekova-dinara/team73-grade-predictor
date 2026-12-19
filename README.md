# 🎓 Final Portuguese Grade Predictor - Team 73 (DataPredictors)

Streamlit app for the Introduction to Machine Learning final exam.
It predicts a student's final Portuguese grade **G3 (0–20)** with our best project model,
**Linear Regression** (Week 4: test RMSE 1.2129, MAE 0.7716, R² 0.8491).

## 🚀 Live demo
**Open the app:** https://team73-grade-predictor-qhv8l4ztsjjs2ny9bjhtju.streamlit.app
(no login; if it shows "app is asleep", click the button to wake it up and wait about 30 seconds)

**Try it in 3 steps**
1. Click **Example 1: strong student**, then **Predict final grade** → about **15.9 / 20** (the real grade was 16).
2. Click **Example 2: late improver**, then **Predict final grade** → about **8.2 / 20**, below 10, so the app shows a warning (the real grade was 11).
3. Or set your own values: move the **G1** and **G2** sliders, choose failures, absences and study time, then click **Predict final grade**.

The app also explains **how we predicted the grades** (data, analysis, preprocessing, model) and shows a **model performance** table comparing Linear Regression, SVR, KNN and the Decision Tree.

## Files
| File | What it is |
|---|---|
| `app.py` | The Streamlit app (title, inputs, Predict button, prediction) |
| `model.joblib` | Saved scikit-learn Pipeline (encoding + scaling + Linear Regression). The app only loads it, it never retrains |
| `requirements.txt` | Libraries, same scikit-learn version (1.9.1) as used to save the model |
| `train_model.py` | Re-creates `model.joblib` from `student-por.csv` (same split and model as the Week 4 notebook) |
| `student-por.csv` | UCI Student Performance dataset (Portuguese course) |

## Run locally (backup for the demo)
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Rebuild the model (optional)
```bash
python train_model.py
```

Team: Dinara Turarbekova (24B032071), Arystanbek Zhaparov (24B031779), Abylay Bakhytzhan (24B032192).
Data: Cortez, P. (2008). Student Performance. UCI Machine Learning Repository.
