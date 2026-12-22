import numpy as np, pandas as pd, duckdb

SQL = {
 "Demand growth by country": """
   SELECT country, year, electricity_demand AS twh,
     100*(electricity_demand / NULLIF(LAG(electricity_demand) OVER w, 0) - 1) AS yoy_pct
   FROM energy WINDOW w AS (PARTITION BY country ORDER BY year) ORDER BY country, year""",
 "Largest consumers, latest year": """
   SELECT country, year, electricity_demand AS twh,
     RANK() OVER (ORDER BY electricity_demand DESC) AS rank
   FROM energy WHERE electricity_demand IS NOT NULL
     AND year = (SELECT MAX(year) - 1 FROM energy) ORDER BY rank LIMIT 15""",
}

def run_sql(df, name):
    with duckdb.connect() as con:
        con.register("energy", df)
        return con.execute(SQL[name]).df()

def anomalies(series, threshold=3.5):
    """Robust z-score (median/MAD) of year-on-year % change. series is indexed by year."""
    g = series.dropna().pct_change().dropna() * 100
    mad = (g - g.median()).abs().median()
    spread = mad / 0.6745 if mad > 0 else 1.2533 * (g - g.median()).abs().mean()
    z = (g - g.median()) / spread if spread > 0 else g * 0
    out = pd.DataFrame({"growth_pct": g, "robust_z": z})
    return out[out.robust_z.abs() > threshold]

def backtest(series, test=5, horizon=3):
    """Chronological holdout: linear trend (last 10 train years) vs last-value baseline."""
    s = series.dropna()
    if len(s) < test + 10:
        return None
    train, hold = s.iloc[:-test], s.iloc[-test:]
    def trend(hist, years):
        h = hist.iloc[-10:]
        return np.polyval(np.polyfit(h.index, h.values, 1), years)
    preds = {"baseline": np.repeat(train.iloc[-1], test), "trend": trend(train, hold.index)}
    def score(p):
        e = hold.values - p
        return {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e**2).mean()),
                "MAPE %": 100*np.abs(e / hold.values).mean()}
    scores = pd.DataFrame({k: score(v) for k, v in preds.items()}).T
    best = scores.MAE.idxmin()
    years = np.arange(s.index[-1] + 1, s.index[-1] + 1 + horizon)
    values = trend(s, years) if best == "trend" else np.repeat(s.iloc[-1], horizon)
    return {"scores": scores, "best": best, "forecast": pd.Series(values, index=years),
            "period": f"{hold.index[0]}-{hold.index[-1]}"}

def report(country, series, q):
    s = series.dropna()
    a, f = anomalies(s), backtest(s)
    lines = [f"# {country}: electricity demand report", "## Observed",
             f"- {s.iloc[-1]:.1f} TWh in {s.index[-1]}; {s.iloc[0]:.1f} TWh in {s.index[0]}.",
             "## Statistical findings",
             f"- Unusual growth years: {', '.join(map(str, a.index)) or 'none'} (robust z > 3.5).",
             f"- Dataset quality score: {q['score']:.1f}/100."]
    if f:
        lines.append(f"- Holdout {f['period']}: {f['best']} had lower MAE "
                     f"({f['scores'].MAE[f['best']]:.2f} TWh).")
    lines += ["## Interpretation and recommendation",
              "- Check flagged years against national sources before using them in planning.",
              "## Limitations", "- Annual data; accuracy is not independently verified; no causal claims."]
    return "\n".join(lines)
