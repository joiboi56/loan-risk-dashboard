"""Home Credit Default Risk dashboard. Run: streamlit run app.py

Files expected in ./data (the team's outputs, unchanged):
  application_data_clean.parquet/   folder from the ETL step
  predictions.csv                   from the ML notebook
  feature_importance.csv            from the ML notebook
  model_metrics.csv                 from the ML notebook
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

DATA = Path(__file__).parent / "data"
COLUMNS = ["SK_ID_CURR", "TARGET", "NAME_CONTRACT_TYPE", "CODE_GENDER",
           "AGE_GROUP", "AMT_CREDIT", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
           "OCCUPATION_TYPE", "DAYS_EMPLOYED_ANOM", "EMPLOYED_YEARS",
           "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "EXT_SOURCE_MEAN"]
FIVE = ["1 (lowest)", "2", "3", "4", "5 (highest)"]

st.set_page_config(page_title="Loan Default Risk", layout="wide")


@st.cache_data
def load_applications():
    df = pd.read_parquet(DATA / "application_data_clean.parquet", columns=COLUMNS)
    df["NAME_CONTRACT_TYPE"] = df["NAME_CONTRACT_TYPE"].astype(str)
    df["EMPLOYMENT"] = df["DAYS_EMPLOYED_ANOM"].map(
        {0: "Employment length recorded", 1: "Special code (pensioner / not employed)"})
    # Five equal-sized bands, fixed on the whole portfolio so filters don't move them.
    for col in ["EXT_SOURCE_MEAN", "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO"]:
        df[col + "_BAND"] = pd.qcut(df[col], 5, labels=FIVE)
    # Special-code rows hold an imputed median, so leave them out of this band.
    df["EMPLOYED_BAND"] = pd.cut(
        df["EMPLOYED_YEARS"].where(df["DAYS_EMPLOYED_ANOM"] == 0),
        [0, 2, 5, 10, 20, 100], right=False,
        labels=["under 2", "2-5", "5-10", "10-20", "20+"])
    return df


@st.cache_data
def read_file(path):
    return pd.read_csv(path) if path.endswith(".csv") else pd.read_parquet(path)


def load_optional(name):
    # Check outside the cache, so a file added later is picked up.
    path = DATA / name
    return read_file(str(path)) if path.exists() else None


if not (DATA / "application_data_clean.parquet").exists():
    st.error("Put application_data_clean.parquet inside the data folder.")
    st.stop()

apps = load_applications()
preds = load_optional("predictions.csv")
importance = load_optional("feature_importance.csv")
metrics = load_optional("model_metrics.csv")

# ---- Sidebar filters ----
st.sidebar.header("Filters")
view = apps
for label, col in [("Loan type", "NAME_CONTRACT_TYPE"), ("Age group", "AGE_GROUP"),
                   ("Gender", "CODE_GENDER"), ("Employment", "EMPLOYMENT"),
                   ("Income type", "NAME_INCOME_TYPE"),
                   ("Education", "NAME_EDUCATION_TYPE")]:
    chosen = st.sidebar.multiselect(label, sorted(apps[col].dropna().unique()),
                                    placeholder="All")
    if chosen:
        view = view[view[col].isin(chosen)]

st.title("Home Credit Default Risk")
if view.empty:
    st.warning("No applications match these filters.")
    st.stop()


def rate_chart(column, title, xlabel):
    g = (view.groupby(column, observed=True)["TARGET"]
             .agg(rate="mean", applications="size").reset_index())
    g["rate"] *= 100
    fig = px.bar(g, x=column, y="rate", hover_data=["applications"], title=title,
                 labels={"rate": "Payment difficulty (%)", column: xlabel})
    st.plotly_chart(fig, width="stretch")


overview, drivers, model, queue = st.tabs(
    ["Portfolio overview", "Risk drivers", "Model performance", "Review queue"])

with overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Applications", f"{len(view):,}")
    c2.metric("With payment difficulty", f"{int(view['TARGET'].sum()):,}")
    c3.metric("Payment difficulty rate", f"{view['TARGET'].mean():.2%}")
    c4.metric("Total credit", f"{view['AMT_CREDIT'].sum() / 1e9:,.1f} billion")

    left, right = st.columns(2)
    with left:
        rate_chart("NAME_CONTRACT_TYPE", "By loan type", "Loan type")
    with right:
        rate_chart("AGE_GROUP", "By age group", "Age group")
    options = {"Income type": "NAME_INCOME_TYPE", "Education": "NAME_EDUCATION_TYPE",
               "Occupation": "OCCUPATION_TYPE", "Gender": "CODE_GENDER"}
    pick = st.selectbox("Compare by", list(options))
    rate_chart(options[pick], f"By {pick.lower()}", pick)
    st.caption("Hover to check group sizes: small groups give unstable rates. "
               "These are associations, not causes.")

with drivers:
    left, right = st.columns(2)
    with left:
        rate_chart("EXT_SOURCE_MEAN_BAND", "External score",
                   "Fifth of portfolio by score")
        rate_chart("CREDIT_INCOME_RATIO_BAND", "Credit compared with income",
                   "Fifth of portfolio by ratio")
    with right:
        rate_chart("ANNUITY_INCOME_RATIO_BAND", "Annuity compared with income",
                   "Fifth of portfolio by ratio")
        rate_chart("EMPLOYED_BAND", "Years employed", "Years")
    rate_chart("EMPLOYMENT", "Employment record", "")

with model:
    if metrics is not None:
        st.subheader("Model comparison (test set, threshold 0.5)")
        st.dataframe(metrics.round(3), hide_index=True, width="stretch")

    if importance is not None:
        top = importance.nlargest(15, "importance").sort_values("importance")
        st.plotly_chart(px.bar(top, x="importance", y="feature", orientation="h",
                               title="Top 15 features (GBT)"), width="stretch")
    else:
        st.info("Add data/feature_importance.csv to show the feature chart.")

    if preds is None:
        st.info("Add data/predictions.csv to explore the decision threshold.")
    else:
        st.subheader("Decision threshold (GBT)")
        st.caption("Uses the whole test set; sidebar filters do not apply here.")
        t = st.slider("Flag an application when its risk score is at least",
                      0.05, 0.95, 0.50, 0.01)
        hist = preds.assign(Outcome=preds["TARGET"].map(
            {0: "No difficulty", 1: "Payment difficulty"}))
        hist["band"] = (hist["risk_score"] // 0.02) * 0.02
        hist = hist.groupby(["Outcome", "band"]).size().reset_index(name="count")
        fig = px.bar(hist, x="band", y="count", color="Outcome", barmode="overlay",
                     labels={"band": "Risk score", "count": "Applications"},
                     title="Risk score distribution")
        fig.add_vline(x=t, line_dash="dash")
        st.plotly_chart(fig, width="stretch")
        flag, actual = preds["risk_score"] >= t, preds["TARGET"] == 1
        tp, fp = int((flag & actual).sum()), int((flag & ~actual).sum())
        fn, tn = int((~flag & actual).sum()), int((~flag & ~actual).sum())
        a, b, c = st.columns(3)
        a.metric("Precision", f"{tp / (tp + fp):.1%}" if tp + fp else "n/a")
        b.metric("Recall", f"{tp / (tp + fn):.1%}" if tp + fn else "n/a")
        c.metric("Applications flagged", f"{tp + fp:,}")
        st.plotly_chart(px.imshow([[tn, fp], [fn, tp]], text_auto=",",
                                  x=["Repaid", "Default"], y=["Repaid", "Default"],
                                  labels={"x": "Predicted", "y": "Actual"}),
                        width="stretch")

with queue:
    if preds is None:
        st.info("Add data/predictions.csv to build the review queue.")
    else:
        q = view.merge(preds[["SK_ID_CURR", "risk_score"]], on="SK_ID_CURR")
        st.caption("Test-set applications, highest risk first. The score is for "
                   "ranking only; it is not a probability of default.")
        n = st.number_input("Rows to show", 10, 500, 50, 10)
        cols = ["SK_ID_CURR", "risk_score", "AMT_CREDIT",
                "NAME_CONTRACT_TYPE", "AGE_GROUP"]
        st.dataframe(q.nlargest(int(n), ["risk_score", "AMT_CREDIT"])[cols],
                     hide_index=True, width="stretch")
