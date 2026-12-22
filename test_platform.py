"""Uses SYNTHETIC fixtures, never presented as real observations."""
import duckdb, numpy as np, pandas as pd, pytest
import analytics as an, pipeline as pl

def synthetic():
    y = np.arange(2000, 2021)
    d = pd.DataFrame({"country": "Testland", "iso_code": "TST", "year": y})
    for c in pl.METRICS:
        d[c] = 50.0 + np.arange(len(y))
    return d

def test_schema():
    with pytest.raises(ValueError):
        pl.clean(synthetic().drop(columns="year"))

def test_cleaning_and_quality():
    d = synthetic()
    d.loc[1, "population"] = -1
    d = pd.concat([d, d.iloc[[5]]])
    good, bad = pl.clean(d)
    assert sorted(bad.reason) == ["duplicate", "out of range"]
    assert len(good) + len(bad) == len(d)
    assert 0 < pl.quality(good, bad)["score"] < 100

def test_pipeline_sql_forecast_report(tmp_path):
    db = str(tmp_path / "t.duckdb")
    good, bad = pl.build(synthetic(), db)
    with duckdb.connect(db) as con:
        assert con.execute("select count(*) from energy").fetchone()[0] == 21
    for name in an.SQL:
        assert len(an.run_sql(good, name))
    s = good.set_index("year").electricity_demand
    f = an.backtest(s)
    assert f["best"] == "trend" and f["scores"].MAE["trend"] < 1e-6
    assert "Testland" in an.report("Testland", s, pl.quality(good, bad))

def test_anomaly():
    g = [1.02, 1.03] * 6
    g[6] = 1.5
    s = pd.Series(100 * np.cumprod(g), index=range(2000, 2012))
    assert list(an.anomalies(s).index) == [2006]

def test_app_smoke(monkeypatch):
    from streamlit.testing.v1 import AppTest
    good, bad = pl.clean(synthetic())
    monkeypatch.setattr(pl, "build", lambda: (good, bad))
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not at.exception and at.title
