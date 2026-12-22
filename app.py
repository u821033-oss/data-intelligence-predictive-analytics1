import pandas as pd, plotly.express as px, streamlit as st
import analytics as an, pipeline as pl

st.set_page_config(page_title="Electricity Demand Intelligence", layout="wide")

@st.cache_data(show_spinner="Loading data")
def load():
    good, rejected = pl.build()
    return good, rejected, pl.quality(good, rejected)

try:
    df, rejected, q = load()
except Exception as e:
    st.error(f"Could not load data: {e}. Check your connection and reload.")
    st.stop()

st.title("Electricity demand intelligence")
st.caption("Source: Our World in Data, Energy dataset (CC BY 4.0). Annual values.")
names = sorted(df.dropna(subset=["electricity_demand"]).country.unique())
country = st.sidebar.selectbox("Country", names, index=names.index("Saudi Arabia") if "Saudi Arabia" in names else 0)
lo, hi = int(df.year.min()), int(df.year.max())
a, b = st.sidebar.slider("Years", lo, hi, (lo, hi)) if lo < hi else (lo, hi)
view = df[(df.country == country) & df.year.between(a, b)]
s = view.set_index("year").electricity_demand.dropna()
if s.empty:
    st.warning("No demand data for these years. Widen the range.")
    st.stop()

tabs = st.tabs(["Overview", "Quality", "Ranking", "Anomalies", "Forecast", "Data"])
with tabs[0]:
    c = st.columns(3)
    c[0].metric(f"Demand {s.index[-1]} (TWh)", f"{s.iloc[-1]:,.1f}",
                f"{100*(s.iloc[-1]/s.iloc[-2]-1):.1f}%" if len(s) > 1 else None)
    last = view.iloc[-1]
    for col, label, key in [(c[1], "Renewable share %", "renewables_share_elec"), (c[2], "gCO2/kWh", "carbon_intensity_elec")]:
        col.metric(f"{label}, {last.year:.0f}", "n/a" if pd.isna(last[key]) else f"{last[key]:.1f}")
    st.plotly_chart(px.line(s, markers=True, labels={"value": "TWh"}))
with tabs[1]:
    st.metric("Quality score", f"{q['score']:.1f}/100")
    st.write("Weights: completeness 50%, uniqueness 25%, validity 25%.")
    st.dataframe(pd.Series(q, name="value"))
    st.dataframe(view[pl.METRICS].isna().sum().rename("missing values"))
    st.dataframe(rejected.reason.value_counts())
with tabs[2]:
    st.dataframe(an.run_sql(df, "Largest consumers, latest year"), hide_index=True)
with tabs[3]:
    st.write("Years whose growth has a median/MAD robust z-score above 3.5.")
    st.dataframe(an.anomalies(s))
with tabs[4]:
    f = an.backtest(s)
    if f is None:
        st.info("At least 15 years are needed. Widen the range.")
    else:
        st.write(f"Holdout {f['period']}. Method used: {f['best']}. No confidence interval is claimed.")
        st.dataframe(f["scores"])
        st.plotly_chart(px.line(pd.DataFrame({"observed": s, "forecast": f["forecast"]}), markers=True))
with tabs[5]:
    st.dataframe(view, hide_index=True)
    st.download_button("Download data (CSV)", view.to_csv(index=False), "data.csv")
    st.download_button("Download report (Markdown)", an.report(country, s, q), "report.md")
