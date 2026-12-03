import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="ISAA | Ian Statistical & Actuarial Analytics", layout="wide")

st.markdown("""
<style>
    [data-testid="stSidebar"] { background-color: #163a4a; }
    [data-testid="stSidebar"] * { color: #e8f1f5 !important; }
    .hero-card {
        background: linear-gradient(120deg, #164b5e 0%, #206a7d 100%);
        padding: 22px 26px;
        border-radius: 10px;
        color: #ffffff;
        margin-bottom: 18px;
    }
    .hero-card h2 { margin: 0 0 6px 0; color: #ffffff; }
    .hero-card p { margin: 0; color: #d8ecf2; font-size: 14px; }
</style>
""", unsafe_allow_html=True)

def make_bundled_data(n=200):
    rng = np.random.default_rng(42)
    ids = np.arange(1, n + 1)
    female = rng.integers(0, 2, size=n)
    race = rng.choice(["White", "Black", "Hispanic", "Asian"], size=n, p=[0.5, 0.2, 0.15, 0.15])
    ses = rng.choice(["Low", "Middle", "High"], size=n, p=[0.25, 0.5, 0.25])
    schtyp = rng.choice(["Public", "Private"], size=n, p=[0.75, 0.25])
    prog = rng.choice(["General", "Academic", "Vocation"], size=n, p=[0.25, 0.5, 0.25])
    base = 48 + np.where(ses == "High", 6, np.where(ses == "Middle", 2, 0)) + np.where(prog == "Academic", 5, 0)
    read = np.clip(rng.normal(base, 9, n), 25, 80).round(1)
    write = np.clip(rng.normal(base + 1 + 2 * female, 9, n), 25, 80).round(1)
    math = np.clip(rng.normal(base + 1.5, 9.5, n), 25, 80).round(1)
    science = np.clip(rng.normal(base + 0.5, 9, n), 25, 80).round(1)
    socst = np.clip(rng.normal(base, 9.5, n), 25, 80).round(1)
    age = rng.integers(18, 70, size=n)
    policy_duration_yrs = np.round(rng.exponential(7.5, size=n) + 0.5, 2)
    claim_event = rng.binomial(1, np.clip(0.12 + (age - 18) * 0.009, 0.08, 0.85), size=n)
    claim_amount = np.round(rng.gamma(2.2, (900 + (80 - math) * 35 + np.where(ses == "High", 1200, 0)) / 2.2), 2)
    return pd.DataFrame({
        "id": ids, "female": female, "race": race, "ses": ses, "schtyp": schtyp, "prog": prog,
        "read": read, "write": write, "math": math, "science": science, "socst": socst,
        "Age": age, "Policy_Duration_Yrs": policy_duration_yrs,
        "Claim_Event": claim_event, "Claim_Amount": claim_amount
    })

if "bundled_df" not in st.session_state:
    st.session_state.bundled_df = make_bundled_data(200)
if "uploaded_df" not in st.session_state:
    st.session_state.uploaded_df = None
if "last_upload_name" not in st.session_state:
    st.session_state.last_upload_name = None

st.sidebar.markdown("### ISAA | ANALYTICS WORKFLOW")
stage = st.sidebar.radio(
    "Workflow Stages",
    [
        "1 · Data & cleaning",
        "2 · Exploratory analysis",
        "3 · Statistical inference",
        "4 · Supervised machine learning",
        "5 · Unsupervised clustering",
        "6 · Interpretation & guidance"
    ],
    label_visibility="collapsed"
)

st.markdown("""
<div class="hero-card">
    <h2>Ian Statistical &amp; Actuarial Analytics | Workflow</h2>
    <p>Upload any CSV or Excel dataset (such as hsb.csv) or use the bundled dataset for data cleaning, EDA, inference, actuarial modeling, ML, and clustering.</p>
</div>
""", unsafe_allow_html=True)

st.markdown("### Dataset source")
up_file = st.file_uploader("Upload a CSV or Excel dataset (e.g., hsb.csv)", type=["csv", "xlsx"])
if up_file is not None and up_file.name != st.session_state.last_upload_name:
    st.session_state.uploaded_df = pd.read_csv(up_file) if up_file.name.lower().endswith(".csv") else pd.read_excel(up_file)
    st.session_state.last_upload_name = up_file.name

b1, b2, b3 = st.columns([1.2, 1.2, 2.6])
if b1.button("Restore bundled dataset"):
    st.session_state.uploaded_df = None
    st.session_state.last_upload_name = None
b2.download_button(
    "Download sample CSV",
    data=st.session_state.bundled_df.to_csv(index=False),
    file_name="hsb_sample.csv",
    mime="text/csv"
)
dedup = b3.checkbox("Remove duplicate IDs (keep first)", value=True)
impute_mode = st.selectbox("Missing value handling", ["Keep as-is", "Fill numeric with median", "Drop rows with missing values"])
st.button("Update data quality and cleaning results", type="primary")

active_source = st.session_state.uploaded_df if st.session_state.uploaded_df is not None else st.session_state.bundled_df
df = active_source.copy()
if dedup and "id" in df.columns:
    df = df.drop_duplicates(subset=["id"], keep="first")
elif dedup:
    df = df.drop_duplicates(keep="first")

num_all = df.select_dtypes(include=np.number).columns.tolist()
if impute_mode == "Fill numeric with median":
    for c in num_all:
        df[c] = df[c].fillna(df[c].median())
elif impute_mode == "Drop rows with missing values":
    df = df.dropna()

num_cols = df.select_dtypes(include=np.number).columns.tolist()
cat_cols = [c for c in df.columns if c not in num_cols]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Active dataset", st.session_state.last_upload_name if st.session_state.uploaded_df is not None else "Bundled (200 rows)")
m2.metric("Observations", df.shape[0])
m3.metric("Variables", df.shape[1])
m4.metric("Missing cells", int(df.isna().sum().sum()))

if stage == "1 · Data & cleaning":
    st.subheader("Modules 1–3: Schema Audit, IQR Outliers & Data Preview")
    st.dataframe(pd.DataFrame({
        "Column": df.columns,
        "Type": df.dtypes.astype(str).values,
        "Missing": df.isnull().sum().values,
        "Unique": df.nunique().values
    }), use_container_width=True)
    if num_cols:
        iqr_rows = []
        for c in num_cols:
            q1, q3 = df[c].quantile([0.25, 0.75])
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            iqr_rows.append({"Variable": c, "IQR Lower": round(lo, 2), "IQR Upper": round(hi, 2), "Outliers": int(((df[c] < lo) | (df[c] > hi)).sum())})
        st.dataframe(pd.DataFrame(iqr_rows), use_container_width=True)
    st.dataframe(df.head(15), use_container_width=True)

elif stage == "2 · Exploratory analysis":
    st.subheader("Modules 4–7: Descriptive Moments, Distributions, Scatter/OLS & Group Breakdown")
    if num_cols:
        desc = df[num_cols].describe().T
        desc["Skew"] = df[num_cols].skew()
        desc["Kurtosis"] = df[num_cols].kurt()
        st.dataframe(desc.round(3), use_container_width=True)
        d_col = st.selectbox("Distribution variable", num_cols)
        st.plotly_chart(px.histogram(df, x=d_col, marginal="box", nbins=25, color_discrete_sequence=["#164b5e"]), use_container_width=True)
    if len(num_cols) >= 2:
        c1, c2 = st.columns(2)
        xv = c1.selectbox("X variable", num_cols, index=0)
        yv = c2.selectbox("Y variable", num_cols, index=min(1, len(num_cols) - 1))
        st.plotly_chart(px.scatter(df, x=xv, y=yv, color=cat_cols[0] if cat_cols else None, trendline="ols"), use_container_width=True)
    if cat_cols and num_cols:
        gc = st.selectbox("Group column", cat_cols)
        gn = st.selectbox("Numeric summary column", num_cols)
        st.dataframe(df.groupby(gc)[gn].agg(["count", "mean", "std", "median"]).round(2).reset_index(), use_container_width=True)

elif stage == "3 · Statistical inference":
    st.subheader("Modules 8–11: Correlation, OLS Regression, t-Test, ANOVA & Actuarial Survival/Severity")
    if len(num_cols) >= 2:
        corr = df[num_cols].corr()
        st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="Tealrose", zmin=-1, zmax=1), use_container_width=True)
        y_col = st.selectbox("OLS Dependent variable (Y)", num_cols, index=min(1, len(num_cols) - 1))
        x_cols = st.multiselect("OLS Predictors (X)", [c for c in num_cols if c != y_col], default=[c for c in num_cols if c != y_col][:2])
        if x_cols:
            sub = df[[y_col] + x_cols].dropna()
            fit = sm.OLS(sub[y_col], sm.add_constant(sub[x_cols])).fit()
            st.write(f"**R²:** `{fit.rsquared:.4f}` | **Adj. R²:** `{fit.rsquared_adj:.4f}` | **F p-value:** `{fit.f_pvalue:.4g}`")
            st.dataframe(pd.DataFrame({"Coef": fit.params, "StdErr": fit.bse, "t": fit.tvalues, "p_value": fit.pvalues}).round(4), use_container_width=True)
    if num_cols:
        tv = st.selectbox("One-sample t-test variable", num_cols)
        mu = st.number_input("Hypothesized mean", value=float(df[tv].mean().round(2)))
        t_s, p_s = stats.ttest_1samp(df[tv].dropna(), mu)
        st.write(f"**One-sample t-test:** `t = {t_s:.4f}`, `p = {p_s:.4g}`")
    if cat_cols and num_cols:
        ac = st.selectbox("ANOVA factor", cat_cols)
        an = st.selectbox("ANOVA outcome", num_cols, key="anova_y")
        grps = [g[an].dropna().values for _, g in df.groupby(ac) if len(g[an].dropna()) > 1]
        if len(grps) >= 2:
            f_s, p_a = stats.f_oneway(*grps)
            st.write(f"**One-way ANOVA:** `F = {f_s:.4f}`, `p = {p_a:.4g}`")
    if len(num_cols) >= 2:
        st.markdown("#### Actuarial Survival Curve & Gamma Severity Fit")
        dur_default = num_cols.index("Policy_Duration_Yrs") if "Policy_Duration_Yrs" in num_cols else min(2, len(num_cols) - 1)
        sev_default = num_cols.index("Claim_Amount") if "Claim_Amount" in num_cols else min(1, len(num_cols) - 1)
        d_col_s = st.selectbox("Duration / Time variable (t)", num_cols, index=dur_default)
        s_col_s = st.selectbox("Severity / Outcome variable", num_cols, index=sev_default)
        ts = np.sort(df[d_col_s].dropna().unique())
        if len(ts) > 1:
            sp = [float(np.mean(df[d_col_s].dropna() > t)) for t in ts]
            fig_s = go.Figure(go.Scatter(x=ts, y=sp, mode="lines", line_shape="hv", name="S(t)"))
            fig_s.update_layout(xaxis_title=d_col_s, yaxis_title="Survival S(t)")
            st.plotly_chart(fig_s, use_container_width=True)
        sev = df[s_col_s].dropna()
        sev = sev[sev > 0]
        if len(sev) > 5:
            a_hat, _, sc_hat = stats.gamma.fit(sev, floc=0)
            st.write(f"**Gamma Fit ({s_col_s}):** shape ($\\alpha$) = `{a_hat:.3f}`, scale ($\\theta$) = `{sc_hat:.2f}`, mean = `{a_hat * sc_hat:.2f}`")

elif stage == "4 · Supervised machine learning":
    st.subheader("Module 12: Supervised Machine Learning (Regression & Classification)")
    task = st.radio("Task type", ["Regression (Numeric Target)", "Classification (Binary Target)"], horizontal=True)
    if task.startswith("Regression") and len(num_cols) >= 2:
        target = st.selectbox("Target", num_cols, index=min(1, len(num_cols) - 1))
        feats = st.multiselect("Features", [c for c in num_cols if c != target], default=[c for c in num_cols if c != target][:3])
        if feats:
            dml = df[[target] + feats].dropna()
            X_tr, X_te, y_tr, y_te = train_test_split(dml[feats], dml[target], test_size=0.25, random_state=42)
            rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_tr, y_tr)
            preds = rf.predict(X_te)
            c1, c2 = st.columns(2)
            c1.metric("Test R²", f"{r2_score(y_te, preds):.4f}")
            c2.metric("Test RMSE", f"{np.sqrt(mean_squared_error(y_te, preds)):.2f}")
    elif task.startswith("Classification") and len(num_cols) >= 2:
        bin_cands = [c for c in num_cols if df[c].nunique() == 2]
        if bin_cands:
            yt = st.selectbox("Binary target", bin_cands)
            xf = st.multiselect("Numeric predictors", [c for c in num_cols if c != yt], default=[c for c in num_cols if c != yt][:3])
            if xf:
                dcl = df[[yt] + xf].dropna()
                X_tr, X_te, y_tr, y_te = train_test_split(dcl[xf], dcl[yt], test_size=0.25, random_state=42)
                clf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_tr, y_tr)
                st.metric("Test Accuracy", f"{accuracy_score(y_te, clf.predict(X_te)):.4f}")
        else:
            st.info("No binary numeric column found in the active dataset.")

elif stage == "5 · Unsupervised clustering":
    st.subheader("Module 13: Unsupervised K-Means Clustering")
    if len(num_cols) >= 2:
        k_feats = st.multiselect("Variables to cluster", num_cols, default=num_cols[:min(3, len(num_cols))])
        k_val = st.slider("Number of clusters (k)", min_value=2, max_value=6, value=3)
        if len(k_feats) >= 2:
            dcl = df[k_feats].dropna()
            scaled = StandardScaler().fit_transform(dcl)
            labels = KMeans(n_clusters=k_val, n_init=10, random_state=42).fit_predict(scaled)
            plot_df = dcl.copy()
            plot_df["Cluster"] = labels.astype(str)
            st.plotly_chart(px.scatter(plot_df, x=k_feats[0], y=k_feats[1], color="Cluster"), use_container_width=True)
            st.dataframe(plot_df.groupby("Cluster")[k_feats].mean().round(2), use_container_width=True)

else:
    st.subheader("Modules 14–15: Interpretation, Guidance & Executive Report")
    notes = [
        f"Active dataset has {df.shape[0]} rows and {df.shape[1]} columns with {int(df.isna().sum().sum())} remaining missing values.",
        "Upload any CSV (such as hsb.csv) or Excel file at the top to run all workflow stages on your own data.",
        "Use Stages 4–5 for predictive holdout validation and segment discovery alongside actuarial survival/severity checks."
    ]
    if len(num_cols) >= 2:
        cmat = df[num_cols].corr().abs().copy()
        for i in range(len(cmat)):
            cmat.iloc[i, i] = 0.0
        pair = cmat.unstack().idxmax()
        notes.append(f"Highest pairwise numeric correlation is between '{pair[0]}' and '{pair[1]}' (|r| = {cmat.unstack().max():.3f}).")
    for n_item in notes:
        st.write(f"- {n_item}")
    report = "ISAA WORKFLOW REPORT\n" + "=" * 40 + "\n" + "\n".join(notes)
    st.download_button("Download summary report (.txt)", data=report, file_name="ISAA_Workflow_Report.txt", mime="text/plain")