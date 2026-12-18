# 🎓 Final Portuguese Grade Predictor - Team 73 (DataPredictors)

Streamlit app for the Introduction to Machine Learning final exam.
It predicts a student's final Portuguese grade **G3 (0–20)** with our best project model,
**Linear Regression** (Week 4: test RMSE 1.2129, MAE 0.7716, R² 0.8491).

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
