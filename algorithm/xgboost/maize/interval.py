"""Shared interval features. Disease indices use 0..100 throughout."""
import numpy as np
import pandas as pd
from .features import FEATURES, REQUIRED_WEATHER, stage_code

HISTORY = ["previous_index", "index_lag2", "index_lag3", "previous_gap",
           "previous_delta", "previous_growth_rate", "gap_days", "previous_stage"]
COLUMNS = HISTORY + ["gdd_cum", "hist_temp", "hist_rain", "hist_rh",
                     "interval_temp", "interval_rain", "interval_rh", "interval_gdd",
                     "wet_days", "rain_days", "temp_std"]

# The three shared columns use the interval definition, including 28 days + lead for GDD.
WEATHER_COLUMNS = [name for name in FEATURES if name not in COLUMNS]
FULL_COLUMNS = FEATURES + [name for name in COLUMNS if name not in FEATURES]
assert len(FULL_COLUMNS) == len(set(FULL_COLUMNS)) == 84


def weather_frame(daily):
    w = daily.set_index("date")[REQUIRED_WEATHER].sort_index().astype(float).asfreq("D")
    w["heat"] = (w.temperature - 10).clip(lower=0)
    return w


def records(frame, target, date="date", stage="生育期"):
    if frame.empty:
        return []
    df = pd.DataFrame({"day": pd.to_datetime(frame[date]),
                       "value": pd.to_numeric(frame[target], errors="coerce"),
                       "stage": frame[stage].map(stage_code) if stage in frame else np.nan})
    grouped = df.groupby("day").mean().reset_index()
    grouped["stage"] = grouped.stage.ffill()
    return list(grouped.dropna(subset=["value"]).itertuples(index=False, name=None))


def cumulative_gdd(temperatures):
    """Match c_feature_engineering.add_process_features, including float32."""
    values = np.asarray(temperatures, dtype=np.float32)
    return float(np.maximum(values - 10.0, 0.0).sum())


def build(w, prior, end, gdd):
    end = pd.Timestamp(end)
    day, value, stage = prior[-1]
    gap = (end-day).days
    if gap <= 0:
        raise ValueError("Target must follow observation")
    x = dict.fromkeys(COLUMNS, np.nan)
    x.update(previous_index=value, gap_days=gap, previous_stage=stage)
    if len(prior) >= 2:
        prev, v, _ = prior[-2]
        days = (day-prev).days
        x.update(index_lag2=v, previous_gap=days, previous_delta=value-v,
                 previous_growth_rate=(value-v)/days)
    if len(prior) >= 3:
        x["index_lag3"] = prior[-3][1]
    x["gdd_cum"] = gdd
    hist = w.loc[day-pd.Timedelta(days=13):day]
    part = w.loc[day+pd.Timedelta(days=1):end]
    if len(hist) == 14:
        x.update(hist_temp=hist.temperature.mean(skipna=False),
                 hist_rain=hist.precipitation.sum(min_count=14),
                 hist_rh=hist.relative_humidity.mean(skipna=False))
    if len(part) == gap:
        t, h, r = part.temperature, part.relative_humidity, part.precipitation
        x.update(interval_temp=t.mean(skipna=False), interval_rh=h.mean(skipna=False),
                 interval_rain=r.sum(min_count=gap), interval_gdd=part.heat.sum(min_count=gap),
                 wet_days=(h >= 90).sum() if h.notna().all() else np.nan,
                 rain_days=(r > 0).sum() if r.notna().all() else np.nan,
                 temp_std=t.std(ddof=0, skipna=False))
    return x


def design(sources, table, target):
    # Simulate the earliest issue date in a 7-day forecast after the last survey.
    rows = {}
    for daily, surveys in sources:
        for site, block in daily.groupby("site_id"):
            w = weather_frame(block)
            history = records(surveys[surveys.site_id == site], target)
            for i, (day, _, _) in enumerate(history[1:], 1):
                lead = min(7, (day - history[i-1][0]).days)
                start = day - pd.Timedelta(days=27 + lead)
                temp = w.temperature.loc[start:day]
                gdd = cumulative_gdd(temp) if len(temp) == 28 + lead else np.nan
                rows[site, day] = build(w, history[:i], day, gdd)
    return pd.DataFrame([rows[r.site_id, r.date] for r in table.itertuples()],
                        columns=COLUMNS, index=table.index, dtype=float)


def full_design(sources, table, target):
    history = design(sources, table, target)
    return pd.concat([table[WEATHER_COLUMNS], history], axis=1)[FULL_COLUMNS].astype(float)

