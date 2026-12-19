"""Team 73 (DataPredictors) - Final Portuguese grade predictor.

Loads the saved Linear Regression pipeline (model.joblib) made by train_model.py.
The model is never retrained here: the app only calls model.predict().
"""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Final Grade Predictor | Team 73", page_icon="🎓", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


model = load_model()

# ---------------------------------------------------------------- examples
# Default values = the most common value in the dataset (median for absences).
DEFAULT = {
    "school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "GT3", "Pstatus": "T",
    "Medu": 2, "Fedu": 2, "Mjob": "other", "Fjob": "other", "reason": "course", "guardian": "mother",
    "traveltime": 1, "studytime": 2, "failures": 0, "schoolsup": "no", "famsup": "yes", "paid": "no",
    "activities": "no", "nursery": "yes", "higher": "yes", "internet": "yes", "romantic": "no",
    "famrel": 4, "freetime": 3, "goout": 3, "Dalc": 1, "Walc": 1, "health": 5,
    "absences": 2, "G1": 11, "G2": 11,
}
# Real students from our test set (row index in student-por.csv).
EXAMPLES = {
    "Strong student (row 209, actual G3 = 16)": {
        "school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "LE3", "Pstatus": "T",
        "Medu": 2, "Fedu": 4, "Mjob": "services", "Fjob": "services", "reason": "course",
        "guardian": "father", "traveltime": 1, "studytime": 2, "failures": 0, "schoolsup": "no",
        "famsup": "no", "paid": "no", "activities": "yes", "nursery": "yes", "higher": "yes",
        "internet": "yes", "romantic": "yes", "famrel": 4, "freetime": 3, "goout": 2, "Dalc": 1,
        "Walc": 1, "health": 5, "absences": 8, "G1": 14, "G2": 15,
    },
    "Late improver (row 642, actual G3 = 11)": {
        "school": "MS", "sex": "F", "age": 17, "address": "U", "famsize": "GT3", "Pstatus": "T",
        "Medu": 4, "Fedu": 3, "Mjob": "teacher", "Fjob": "other", "reason": "other",
        "guardian": "mother", "traveltime": 2, "studytime": 2, "failures": 0, "schoolsup": "no",
        "famsup": "no", "paid": "no", "activities": "no", "nursery": "yes", "higher": "yes",
        "internet": "yes", "romantic": "no", "famrel": 5, "freetime": 5, "goout": 4, "Dalc": 1,
        "Walc": 1, "health": 1, "absences": 0, "G1": 6, "G2": 9,
    },
}

for k, v in DEFAULT.items():
    st.session_state.setdefault(k, v)


def fill(values):
    for k, v in values.items():
        st.session_state[k] = v


# ---------------------------------------------------------------- labels
EDU = {0: "0 - none", 1: "1 - primary (4th grade)", 2: "2 - 5th to 9th grade",
       3: "3 - secondary", 4: "4 - higher education"}
STUDY = {1: "1 - under 2 hours", 2: "2 - 2 to 5 hours", 3: "3 - 5 to 10 hours", 4: "4 - over 10 hours"}
TRAVEL = {1: "1 - under 15 min", 2: "2 - 15 to 30 min", 3: "3 - 30 min to 1 hour", 4: "4 - over 1 hour"}
JOBS = ["at_home", "health", "other", "services", "teacher"]
YN = ["no", "yes"]

# ---------------------------------------------------------------- header
st.title("🎓 Final Portuguese Grade Predictor")
st.write(
    "This app predicts a student's **final Portuguese-language grade (G3, scale 0–20)** "
    "from what the school already records: the first two period grades, past failures, "
    "study time, absences and family background. Teachers can use it to spot students "
    "heading for a low mark before the final grade is set."
)

with st.sidebar:
    st.header("About the model")
    st.markdown(
        "- **Model:** Linear Regression (scikit-learn Pipeline)\n"
        "- **Data:** UCI Student Performance, `student-por.csv`, 649 students from 2 Portuguese schools\n"
        "- **Test RMSE:** 1.21 grade points\n"
        "- **Test MAE:** 0.77 grade points\n"
        "- **Test R²:** 0.85\n"
        "- 73% of test students predicted within ±1 point\n"
        "- Mean-only guess: RMSE 3.17"
    )
    st.caption("Team 73 · DataPredictors · Dinara Turarbekova, Arystanbek Zhaparov, Abylay Bakhytzhan")

st.subheader("How we predicted the grades")
with st.expander("1. Data: what we started with", expanded=False):
    st.markdown(
        "- UCI Student Performance dataset, `student-por.csv`: **649 students, 33 columns** "
        "(32 inputs + the target G3).\n"
        "- **0 missing values** and **0 duplicate rows**, so nothing had to be filled in or removed.\n"
        "- G3 is mostly between 10 and 14 (mean 11.91). **15 students scored 0**; we kept them "
        "because 0 is a valid grade."
    )
with st.expander("2. Analysis: what the data told us"):
    st.markdown(
        "- The second period grade **G2 is the strongest sign** of the final grade "
        "(correlation r = 0.92), then G1 (r = 0.83).\n"
        "- **Past failures pull the grade down** (r = −0.39): median G3 is 12 with no failures, "
        "then 10, 9.5 and 8.5 for 1, 2 and 3 failures.\n"
        "- Study time (r = 0.25) and absences (r = −0.09) matter much less.\n"
        "- This matched our Week 1 hypothesis."
    )
with st.expander("3. Preprocessing: how we prepared the inputs"):
    st.markdown(
        "- **Absences** are very skewed (median 2, max 32), so we use `log(1 + absences)`.\n"
        "- **13 yes/no columns** (school, sex, internet…) become 0/1.\n"
        "- **Mjob, Fjob, reason, guardian** have no order, so they are one-hot encoded.\n"
        "- **Numbers are standardised** (StandardScaler).\n"
        "- **80/20 split** (`random_state=42`): 519 students to train, 130 to test. "
        "The scaler learns only from the training students, so the test set never leaks in.\n"
        "- All of this is inside one scikit-learn **Pipeline**, saved as `model.joblib`. "
        "That is why this app can take raw answers like \"GP\" or \"yes\"."
    )
with st.expander("4. Model: why Linear Regression"):
    st.markdown(
        "- We tried Linear Regression, SVR, KNN and a Decision Tree (table below).\n"
        "- Linear Regression won because the final grade follows G2 **almost on a straight line**.\n"
        "- We found that two extra features (total alcohol, average parent education) were exact "
        "sums of other columns, which made Linear Regression unstable, so we removed them "
        "for this model (**41 features**).\n"
        "- Without G1 and G2, the best test R² falls to about 0.20, so earlier grades carry most "
        "of the signal."
    )

st.subheader("Model performance")
st.write(
    "We compared four models on the same 80/20 split (130 test students) with 5-fold "
    "cross-validation on the 519 training students. **Linear Regression was the best on every "
    "metric**, so this app uses it."
)
PERF = pd.DataFrame(
    {
        "Model": ["✅ Linear Regression (used in this app)", "SVR (RBF)", "Decision Tree (depth 4)",
                  "KNN (k = 7)", "Mean-only guess (baseline)"],
        "Test RMSE": [1.2129, 1.3505, 1.3668, 1.5956, 3.1726],
        "Test MAE": [0.7716, 0.8861, 0.7870, 1.1650, 2.3946],
        "Test R²": [0.8491, 0.8130, 0.8084, 0.7389, -0.0322],
        "5-fold CV R² (mean ± sd)": ["0.8264 ± 0.0385", "0.7694 ± 0.0725", "0.7642 ± 0.0309",
                                     "0.6241 ± 0.0914", "-0.0202 ± 0.0218"],
    }
)
st.dataframe(PERF, hide_index=True, width="stretch")
st.bar_chart(PERF.iloc[:4].set_index("Model")["Test RMSE"], horizontal=True,
             x_label="Test RMSE (grade points, lower is better)", y_label="")
st.caption(
    "RMSE and MAE are errors in grade points (lower is better). R² is the share of grade "
    "variation the model explains (higher is better)."
)

st.subheader("Quick examples")
c1, c2, c3 = st.columns(3)
names = list(EXAMPLES)
c1.button("Example 1: strong student", on_click=fill, args=(EXAMPLES[names[0]],), width="stretch")
c2.button("Example 2: late improver", on_click=fill, args=(EXAMPLES[names[1]],), width="stretch")
c3.button("Reset to typical student", on_click=fill, args=(DEFAULT,), width="stretch")

# ---------------------------------------------------------------- inputs
st.subheader("1. Grades and study record")
a, b = st.columns(2)
a.slider("First period grade G1 (0–20)", 0, 20, key="G1")
b.slider("Second period grade G2 (0–20)", 0, 20, key="G2")
a.selectbox("Past class failures", [0, 1, 2, 3], key="failures",
            format_func=lambda x: "3 or more" if x == 3 else str(x))
b.number_input("School absences (days)", min_value=0, max_value=93, step=1, key="absences")
a.selectbox("Weekly study time", list(STUDY), format_func=STUDY.get, key="studytime")
b.selectbox("Wants higher education?", YN, key="higher")

st.subheader("2. Student")
a, b = st.columns(2)
a.selectbox("School", ["GP", "MS"], key="school",
            format_func={"GP": "GP - Gabriel Pereira", "MS": "MS - Mousinho da Silveira"}.get)
b.selectbox("Sex", ["F", "M"], key="sex", format_func={"F": "Female", "M": "Male"}.get)
a.number_input("Age", min_value=15, max_value=22, step=1, key="age")
b.selectbox("Home address", ["U", "R"], key="address", format_func={"U": "Urban", "R": "Rural"}.get)
a.selectbox("Home-to-school travel time", list(TRAVEL), format_func=TRAVEL.get, key="traveltime")
b.selectbox("Reason for choosing this school", ["course", "home", "reputation", "other"], key="reason")

with st.expander("3. Family background (optional, typical values are pre-filled)"):
    a, b = st.columns(2)
    a.selectbox("Family size", ["GT3", "LE3"], key="famsize",
                format_func={"GT3": "More than 3", "LE3": "3 or fewer"}.get)
    b.selectbox("Parents' status", ["T", "A"], key="Pstatus",
                format_func={"T": "Living together", "A": "Apart"}.get)
    a.selectbox("Mother's education", list(EDU), format_func=EDU.get, key="Medu")
    b.selectbox("Father's education", list(EDU), format_func=EDU.get, key="Fedu")
    a.selectbox("Mother's job", JOBS, key="Mjob")
    b.selectbox("Father's job", JOBS, key="Fjob")
    a.selectbox("Guardian", ["mother", "father", "other"], key="guardian")
    b.slider("Family relationship quality (1 bad – 5 excellent)", 1, 5, key="famrel")

with st.expander("4. Support, activities and lifestyle (optional, typical values are pre-filled)"):
    a, b = st.columns(2)
    a.selectbox("Extra school support", YN, key="schoolsup")
    b.selectbox("Family educational support", YN, key="famsup")
    a.selectbox("Paid extra classes (Portuguese)", YN, key="paid")
    b.selectbox("Extra-curricular activities", YN, key="activities")
    a.selectbox("Attended nursery school", YN, key="nursery")
    b.selectbox("Internet at home", YN, key="internet")
    a.selectbox("In a romantic relationship", YN, key="romantic")
    b.slider("Free time after school (1–5)", 1, 5, key="freetime")
    a.slider("Going out with friends (1–5)", 1, 5, key="goout")
    b.slider("Current health (1 very bad – 5 very good)", 1, 5, key="health")
    a.slider("Workday alcohol use (1 very low – 5 very high)", 1, 5, key="Dalc")
    b.slider("Weekend alcohol use (1 very low – 5 very high)", 1, 5, key="Walc")

# ---------------------------------------------------------------- predict
st.divider()
if st.button("🔮 Predict final grade", type="primary", width="stretch"):
    X = pd.DataFrame([{k: st.session_state[k] for k in DEFAULT}])
    raw = float(model.predict(X)[0])
    grade = min(max(raw, 0.0), 20.0)

    st.success(f"### Predicted final grade (G3): {grade:.1f} / 20")
    if raw != grade:
        st.caption(f"The model's raw output was {raw:.2f}; it is shown limited to the 0–20 scale.")
    if grade < 10:
        st.warning("Below 10: this student may need extra lessons or a talk with parents.")
    else:
        st.info("10 or above: on track to pass.")
    st.caption(
        f"Typical error is about ±1 grade point (average error 0.77), so the real grade is "
        f"most likely between {max(grade - 1, 0):.1f} and {min(grade + 1, 20):.1f}. "
        "Limitation: the data has no 'sat the final exam' column, so a sudden drop to 0 "
        "cannot be predicted."
    )
