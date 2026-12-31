"""Home Credit Default Risk dashboard. Run: streamlit run app.py

Files expected in ./data (the team's outputs, unchanged):
  application_data_clean.parquet/   predictions.csv
  feature_importance.csv            model_metrics.csv
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---- Theme: change these to restyle the whole app ----
GREEN, RED = "#199e70", "#e5484d"     # lower risk, higher risk
AMBER, GREY, WHITE = "#c98500", "#8b95a5", "#e8edf2"
PANEL, BORDER = "#141a22", "#26303d"
RISK_SCALE = [GREEN, "#2b3440", RED]  # green below average, red above

# Original shield-and-tick logo, drawn in code so no image file is needed.
SHIELD = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48" width="48" height="48">'
          f'<path d="M24 3 6 10v13c0 11 7.6 18.6 18 22 10.4-3.4 18-11 18-22V10z" '
          f'fill="{GREEN}"/><path d="m15 24 6.5 6.5L34 18" fill="none" stroke="#fff" '
          f'stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/></svg>')
LOGO = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 48" width="200" height="48">'
        + SHIELD.replace('width="48" height="48"', 'width="48" height="48" x="0" y="0"')
        + f'<text x="58" y="32" font-family="Arial, sans-serif" font-size="23" '
          f'font-weight="700" fill="{WHITE}">CreditLens</text></svg>')

DATA = Path(__file__).parent / "data"
COLUMNS = ["SK_ID_CURR", "TARGET", "NAME_CONTRACT_TYPE", "CODE_GENDER",
           "AGE_GROUP", "AGE_YEARS", "AMT_CREDIT", "AMT_INCOME_TOTAL",
           "AMT_ANNUITY", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
           "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE",
           "DAYS_EMPLOYED_ANOM", "EMPLOYED_YEARS", "EXT_SOURCE_MEAN"]
FIVE = ["Lowest", "Low", "Middle", "High", "Highest"]
AGES = ["18-24", "25-34", "35-44", "45-54", "55+"]
DIMENSIONS = {"Occupation": "OCCUPATION_TYPE", "Income type": "NAME_INCOME_TYPE",
              "Education": "NAME_EDUCATION_TYPE", "Family status": "NAME_FAMILY_STATUS",
              "Housing": "NAME_HOUSING_TYPE", "Gender": "CODE_GENDER"}

st.set_page_config(page_title="CreditLens | Loan Risk", page_icon="🛡️", layout="wide")

st.markdown(f"""
<style>
.block-container {{padding-top: 3.5rem; max-width: 1300px;}}
.hero {{display: flex; align-items: center; gap: 20px; border-radius: 18px;
        padding: 24px 30px; margin-bottom: 18px; border: 1px solid {BORDER};
        background: linear-gradient(115deg, #0f3d2e 0%, {PANEL} 55%, #3d1a1f 100%);}}
.hero h1 {{color: #fff; margin: 0; padding: 0; font-size: 2rem;}}
.hero p {{color: #c5ced9; margin: 6px 0 0;}}
.card {{background: {PANEL}; border: 1px solid {BORDER}; border-top: 3px solid {GREEN};
        border-radius: 14px; padding: 16px 20px; min-height: 128px;}}
.card .label {{color: #9aa6b5; font-size: .85rem;}}
.card .value {{color: #fff; font-size: 1.9rem; font-weight: 700;}}
.card .note {{color: #9aa6b5; font-size: .8rem;}}
.finding {{background: {PANEL}; color: {WHITE}; border: 1px solid {BORDER};
           border-left: 5px solid {GREEN}; border-radius: 10px;
           padding: 14px 18px; margin-bottom: 12px;}}
</style>""", unsafe_allow_html=True)


# ---------------- Data ----------------
@st.cache_data
def load_applications():
    df = pd.read_parquet(DATA / "application_data_clean.parquet", columns=COLUMNS)
    df["NAME_CONTRACT_TYPE"] = df["NAME_CONTRACT_TYPE"].astype(str)
    df["SCORE_BAND"] = pd.qcut(df["EXT_SOURCE_MEAN"], 5, labels=FIVE)
    # Special-code rows hold an imputed median, so leave them out of this band.
    df["EMPLOYED_BAND"] = pd.cut(
        df["EMPLOYED_YEARS"].where(df["DAYS_EMPLOYED_ANOM"] == 0),
        [0, 2, 5, 10, 20, 100], right=False,
        labels=["under 2", "2-5", "5-10", "10-20", "20+"])
    return df


@st.cache_data
def read_csv(path):
    return pd.read_csv(path)


def load_optional(name):
    path = DATA / name
    return read_csv(str(path)) if path.exists() else None


if not (DATA / "application_data_clean.parquet").exists():
    st.error("Put application_data_clean.parquet inside the data folder.")
    st.stop()

apps = load_applications()
preds = load_optional("predictions.csv")
importance = load_optional("feature_importance.csv")
metrics = load_optional("model_metrics.csv")


# ---------------- Helpers ----------------
def hero(title, subtitle):
    st.markdown(f'<div class="hero">{SHIELD}<div><h1>{title}</h1><p>{subtitle}</p></div></div>',
                unsafe_allow_html=True)


def cards(items):
    for col, (label, value, note) in zip(st.columns(len(items)), items):
        col.markdown(f'<div class="card"><div class="label">{label}</div>'
                     f'<div class="value">{value}</div><div class="note">{note}</div></div>',
                     unsafe_allow_html=True)


def show(fig, title=None, height=360, key=None):
    """Draw a chart inside a bordered panel."""
    fig.update_layout(height=height, margin=dict(l=10, r=30, t=10, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    with st.container(border=True):
        if title:
            st.markdown(f"**{title}**")
        st.plotly_chart(fig, width="stretch", key=key,
                        config={"displayModeBar": False})


def rates(df, column):
    g = (df.groupby(column, observed=True)["TARGET"]
           .agg(rate="mean", applications="size").reset_index())
    g["rate"] *= 100
    return g


def rate_bars(df, column, title, ranked=False, height=360):
    g = rates(df, column)
    average = df["TARGET"].mean() * 100
    if ranked:
        g = g[g["applications"] >= 100].sort_values("rate").tail(12)
    if g.empty:
        st.info(f"Not enough applications to show: {title}")
        return
    g["group"] = g[column].astype(str)
    g["label"] = g["rate"].map("{:.1f}%".format)
    x, y = ("rate", "group") if ranked else ("group", "rate")
    fig = px.bar(g, x=x, y=y, text="label", orientation="h" if ranked else "v",
                 hover_data={"applications": ":,", "label": False, "rate": ":.2f"},
                 labels={"rate": "Payment difficulty (%)", "group": ""})
    # Red marks groups riskier than the average of the current selection.
    fig.update_traces(marker_color=[RED if r > average else GREEN for r in g["rate"]],
                      textposition="outside", cliponaxis=False)
    line = dict(line_dash="dash", line_color=GREY)
    if ranked:  # plain if/else: Streamlit would print a bare expression as a second chart
        fig.add_vline(x=average, **line)
    else:
        fig.add_hline(y=average, **line)
    if not ranked:
        fig.update_yaxes(range=[0, g["rate"].max() * 1.18])
    show(fig, title, height)
    st.caption(f"Red = above the average of {average:.1f}% (dashed line). Green = at or below.")


def confusion(threshold):
    flag, actual = preds["risk_score"] >= threshold, preds["TARGET"] == 1
    return (int((flag & actual).sum()), int((flag & ~actual).sum()),
            int((~flag & actual).sum()), int((~flag & ~actual).sum()))


# ---------------- Sidebar filters ----------------
st.logo(LOGO, size="large")
st.sidebar.caption("Home Credit default risk")
view = apps
with st.sidebar.expander("Filters", expanded=True):
    for label, col in [("Loan type", "NAME_CONTRACT_TYPE"), ("Age group", "AGE_GROUP"),
                       ("Gender", "CODE_GENDER"), ("Income type", "NAME_INCOME_TYPE"),
                       ("Education", "NAME_EDUCATION_TYPE")]:
        chosen = st.multiselect(label, sorted(apps[col].dropna().unique()),
                                placeholder="All", key=col)
        if chosen:
            view = view[view[col].isin(chosen)]
st.sidebar.caption(f"{len(view):,} of {len(apps):,} applications selected")


# ---------------- Pages ----------------
def overview():
    hero("Loan Risk Overview",
         "Who has trouble repaying, and how much credit is involved")
    bad = view[view["TARGET"] == 1]
    cards([("Applications", f"{len(view):,}", "in current selection"),
           ("Payment difficulty", f"{view['TARGET'].mean():.2%}",
            f"{len(bad):,} applications"),
           ("Total credit", f"{view['AMT_CREDIT'].sum() / 1e9:,.1f} B",
            "sum of credit amounts"),
           ("Credit with difficulty", f"{bad['AMT_CREDIT'].sum() / 1e9:,.1f} B",
            f"{bad['AMT_CREDIT'].sum() / view['AMT_CREDIT'].sum():.1%} of total credit")])
    st.write("")
    left, right = st.columns([1, 2])
    with left:
        fig = go.Figure(go.Pie(labels=["No difficulty", "Payment difficulty"],
                               values=[len(view) - len(bad), len(bad)], hole=.68,
                               sort=False, marker_colors=[GREEN, RED],
                               textinfo="percent"))
        fig.add_annotation(text=f"<b>{view['TARGET'].mean():.1%}</b><br>difficulty",
                           showarrow=False, font_size=18)
        fig.update_layout(legend=dict(orientation="h"))
        show(fig, "Outcome mix")
    with right:
        rate_bars(view, "AGE_GROUP", "Payment difficulty by age")
    left, right = st.columns(2)
    with left:
        rate_bars(view, "NAME_CONTRACT_TYPE", "By loan type")
    with right:
        rate_bars(view, "EMPLOYED_BAND", "By years employed (recorded only)")


def segments():
    hero("Customer Segments", "Find the groups where risk concentrates")
    g = view.groupby(["AGE_GROUP", "SCORE_BAND"], observed=True)["TARGET"].mean() * 100
    grid = g.unstack().reindex(index=[a for a in AGES if a in g.index.get_level_values(0)])
    grid = grid[[b for b in FIVE if b in grid.columns]]
    top = max(float(grid.max().max()), 1.0)
    middle = min(max(view["TARGET"].mean() * 100 / top, 0.01), 0.99)
    fig = px.imshow(grid, text_auto=".1f", aspect="auto",
                    color_continuous_scale=list(zip([0, middle, 1], RISK_SCALE)),
                    range_color=[0, top],
                    labels=dict(x="External score (fifths of portfolio)", y="Age",
                                color="Difficulty %"))
    show(fig, "Risk heatmap: age and external score (% with payment difficulty)", 400)
    pick = st.segmented_control("Rank groups by", list(DIMENSIONS),
                                default="Occupation") or "Occupation"
    rate_bars(view, DIMENSIONS[pick], f"Highest-risk groups: {pick.lower()}",
              ranked=True, height=430)
    st.caption("Shows up to 12 groups with at least 100 applications. "
               "These are associations, not causes.")


def performance():
    hero("Model Performance", "Gradient-Boosted Trees against two other models")
    st.caption("This page uses the test set, so the sidebar filters do not apply.")
    if preds is None or metrics is None:
        st.info("Add predictions.csv and model_metrics.csv to the data folder.")
        return
    scores = preds.sort_values("risk_score", ascending=False)
    found = scores["TARGET"].cumsum() / scores["TARGET"].sum() * 100
    share = pd.Series(range(1, len(scores) + 1), index=scores.index) / len(scores) * 100
    top10 = found.iloc[len(scores) // 10]
    best = metrics.loc[metrics["ROC-AUC"].idxmax()]
    cards([("Best model", "GBT", best["Model"]),
           ("ROC-AUC", f"{best['ROC-AUC']:.3f}", "0.5 is random, 1.0 is perfect"),
           ("Recall", f"{best['Recall']:.1%}", "of difficulty cases caught at 0.50"),
           ("Top 10% by score", f"{top10:.0f}%", "of all difficulty cases found there")])
    st.write("")
    left, right = st.columns(2)
    with left:
        long = metrics.melt("Model", ["ROC-AUC", "Recall", "Precision", "F1"],
                            var_name="Metric", value_name="Score")
        fig = px.bar(long, x="Metric", y="Score", color="Model", barmode="group",
                     color_discrete_sequence=[GREY, AMBER, GREEN])
        fig.update_layout(xaxis_title="", legend=dict(orientation="h", title="", y=1.15))
        show(fig, "Model comparison (threshold 0.50)")
    with right:
        step = max(len(scores) // 400, 1)
        fig = go.Figure()
        fig.add_scatter(x=share.iloc[::step], y=found.iloc[::step], name="GBT model",
                        line=dict(color=GREEN, width=3))
        fig.add_scatter(x=[0, 100], y=[0, 100], name="Random order",
                        line=dict(color=GREY, dash="dash"))
        fig.update_layout(xaxis_title="Applications reviewed (%)",
                          yaxis_title="Difficulty cases found (%)",
                          legend=dict(orientation="h", y=1.15))
        show(fig, "Gains: how much review effort finds the risk")

    st.subheader("Threshold simulator")
    t = st.slider("Flag an application when its risk score is at least",
                  0.05, 0.95, 0.50, 0.01)
    tp, fp, fn, tn = confusion(t)
    cards([("Flagged for review", f"{tp + fp:,}", f"{(tp + fp) / len(preds):.0%} of test set"),
           ("Caught", f"{tp:,}", f"recall {tp / (tp + fn):.1%}"),
           ("Missed", f"{fn:,}", "difficulty cases not flagged"),
           ("Precision", f"{tp / (tp + fp):.1%}" if tp + fp else "n/a",
            f"{fp:,} flagged without difficulty")])
    st.write("")
    left, right = st.columns(2)
    with left:
        fig = px.imshow([[tn, fp], [fn, tp]], text_auto=",", aspect="auto",
                        x=["Not flagged", "Flagged"],
                        y=["No difficulty", "Difficulty"],
                        color_continuous_scale=[PANEL, GREEN])
        fig.update_coloraxes(showscale=False)
        show(fig, "Confusion matrix")
    with right:
        if importance is not None:
            top = importance.nlargest(10, "importance").sort_values("importance")
            fig = px.bar(top, x="importance", y="feature", orientation="h",
                         labels={"importance": "Importance", "feature": ""})
            fig.update_traces(marker_color=GREEN)
            show(fig, "Top 10 model drivers")


def review():
    hero("Review Centre", "Decide which applications staff should check first")
    if preds is None:
        st.info("Add predictions.csv to the data folder.")
        return
    q = view.merge(preds[["SK_ID_CURR", "risk_score"]], on="SK_ID_CURR")
    if q.empty:
        st.warning("No test-set applications match these filters.")
        return
    q = q.sort_values(["risk_score", "AMT_CREDIT"], ascending=False)
    queue_tab, lookup_tab = st.tabs(["Priority queue", "Applicant lookup"])
    with queue_tab:
        a, b = st.columns(2)
        minimum = a.slider("Minimum risk score", 0.0, 0.95, 0.70, 0.01)
        capacity = b.number_input("Cases staff can review", 10, 5000, 100, 10)
        chosen = q[q["risk_score"] >= minimum].head(int(capacity))
        table = chosen[["SK_ID_CURR", "risk_score", "AMT_CREDIT", "NAME_CONTRACT_TYPE",
                        "AGE_GROUP", "OCCUPATION_TYPE"]]
        table.columns = ["Application", "Risk score", "Credit amount", "Loan type",
                         "Age", "Occupation"]
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "Application": st.column_config.NumberColumn(format="%d"),
            "Risk score": st.column_config.ProgressColumn(
                min_value=0, max_value=1, format="%.2f"),
            "Credit amount": st.column_config.NumberColumn(format="localized")})
        st.download_button("Download this list (CSV)", table.to_csv(index=False),
                           "review_queue.csv", "text/csv")
    with lookup_tab:
        ids = q["SK_ID_CURR"].head(500).tolist()
        chosen_id = st.selectbox("Application ID (500 highest scores in selection)", ids)
        row = q[q["SK_ID_CURR"] == chosen_id].iloc[0]
        left, right = st.columns(2)
        with left:
            higher = (preds["risk_score"] < row["risk_score"]).mean()
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=row["risk_score"],
                number=dict(valueformat=".2f"),
                gauge=dict(axis=dict(range=[0, 1]),
                           bar=dict(color=RED if row["risk_score"] >= 0.5 else GREEN),
                           threshold=dict(value=0.5, line=dict(color=WHITE, width=4)))))
            show(fig, "Risk score (line marks 0.50)", 300)
            st.caption(f"Higher than {higher:.0%} of test applications. "
                       "The score ranks risk; it is not a probability.")
        with right:
            profile = pd.DataFrame({
                "Item": ["Age", "Credit amount", "Annual income", "Annuity",
                         "External score"],
                "This applicant": [f"{row['AGE_YEARS']:.0f}", f"{row['AMT_CREDIT']:,.0f}",
                                   f"{row['AMT_INCOME_TOTAL']:,.0f}",
                                   f"{row['AMT_ANNUITY']:,.0f}",
                                   f"{row['EXT_SOURCE_MEAN']:.2f}"],
                "Portfolio median": [f"{apps[c].median():,.2f}" if c == "EXT_SOURCE_MEAN"
                                     else f"{apps[c].median():,.0f}" for c in
                                     ["AGE_YEARS", "AMT_CREDIT", "AMT_INCOME_TOTAL",
                                      "AMT_ANNUITY", "EXT_SOURCE_MEAN"]]})
            with st.container(border=True):
                st.markdown("**Profile compared with the portfolio**")
                st.dataframe(profile, hide_index=True, width="stretch")


def insights():
    hero("Insights and Recommendations", "What the lender should do next")
    st.caption("Figures on this page describe the whole portfolio.")
    score = rates(apps, "SCORE_BAND").set_index("SCORE_BAND")["rate"]
    age = rates(apps, "AGE_GROUP").set_index("AGE_GROUP")["rate"]
    job = rates(apps, "EMPLOYED_BAND").set_index("EMPLOYED_BAND")["rate"]
    findings = [
        ("External score separates risk strongly",
         f"The lowest fifth has {score['Lowest']:.1f}% payment difficulty; the highest "
         f"fifth has {score['Highest']:.1f}%.",
         "Send low-score applications to manual review."),
        ("Younger applicants have more difficulty",
         f"The rate is {age['18-24']:.1f}% at ages 18-24 and {age['55+']:.1f}% at 55+.",
         "Offer repayment reminders and guidance. Do not reject people because of age."),
        ("Short employment goes with higher risk",
         f"Under 2 years: {job['under 2']:.1f}%. 20 years or more: {job['20+']:.1f}%.",
         "Ask for extra proof of stable income where employment is short."),
        ("The model should assist, not decide",
         "At a 0.50 threshold most flagged applicants do not have difficulty.",
         "Set the threshold by review capacity, and check gender fairness before use."),
    ]
    for title, evidence, action in findings:
        st.markdown(f'<div class="finding"><b>{title}</b><br>{evidence}<br>'
                    f'<b>Action:</b> {action}</div>', unsafe_allow_html=True)


pages = st.navigation([
    st.Page(overview, title="Overview", icon=":material/dashboard:", default=True),
    st.Page(segments, title="Customer segments", icon=":material/groups:"),
    st.Page(performance, title="Model performance", icon=":material/monitoring:"),
    st.Page(review, title="Review centre", icon=":material/fact_check:"),
    st.Page(insights, title="Insights", icon=":material/lightbulb:"),
])
if view.empty:
    st.warning("No applications match these filters.")
    st.stop()
pages.run()
