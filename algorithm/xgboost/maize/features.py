from pathlib import Path
import numpy as np
import pandas as pd

REQUIRED_WEATHER = ["temperature", "precipitation", "relative_humidity"]


WEATHER_COLUMNS = {
    "气温(℃)": "temperature",
    "地温(℃)": "ground_temperature",
    "降水量(mm)": "precipitation",
    "风速(m/s)": "wind_speed",
    "气压(hPa)": "pressure",
    "太阳辐射(W/m²)": "radiation",
    "相对湿度(%)": "relative_humidity",
    "比湿(kg/kg)": "specific_humidity",
    "土壤湿度(m³/m³)": "soil_moisture",
}


TARGET_COLUMNS = {
    "大斑发病率（%）": "blight_incidence",
    "大斑病情指数": "blight_index",
    "灰斑发病率（%）": "gray_incidence",
    "灰斑病情指数": "gray_index",
    "白斑发病率（%）": "white_incidence",
    "白斑病情指数": "white_index",
}


TARGETS = [name for name in TARGET_COLUMNS.values() if name.endswith("_index")]


WEATHER = list(WEATHER_COLUMNS.values())


WINDOWS = (7, 14, 21, 28)
LOOKBACK = max(WINDOWS)
EXTREME_SOURCE = {
    "temperature": ("2m气温{}值(K)", 1, -273.15),
    "wind_speed": ("10m风速{}值(m/s)", 1, 0),
    "pressure": ("地面气压{}值(Pa)", 0.01, 0),
    "specific_humidity": ("2m比湿{}值(kg/kg)", 1, 0),
    "radiation": ("短波辐射{}值(W/m2)", 1, 0),
    "precipitation": ("24小时内{}降水量(mm)", 1, 0),
}
EXTREMES = [f"{name}_{op}" for name in EXTREME_SOURCE for op in ("min", "max")]
STAGES = ["previous_stage"]


def stage_code(value):
    """Ordered V1..V20, VT=21, R1..R6=22..27. Unknown labels stay missing."""
    import re

    label = str(value).upper().replace(" ", "").replace("漿", "浆")
    label = re.sub(r"[-~～]+", "-", label)
    label = re.sub(r"([VR])([0-9]+)-(?=[0-9])", lambda m: m[0] + m[1], label)
    if label in ("TV", "R1前", "R1前抽雄"):
        return 21.0
    codes = []
    for token in re.findall(r"VT|V[0-9]+|R[0-9]+", label):
        if token == "VT":
            codes.append(21)
        elif token.startswith("V") and 1 <= int(token[1:]) <= 20:
            codes.append(int(token[1:]))
        elif token.startswith("R") and 1 <= int(token[1:]) <= 6:
            codes.append(21 + int(token[1:]))
    if not codes:
        for names, code in [
            (("抽雄",), 21),
            (("吐丝", "授粉", "散粉"), 22),
            (("乳熟",), 24),
            (("蜡熟", "腊熟"), 26),
            (("完熟",), 27),
        ]:
            if any(name in label for name in names):
                codes.append(code)
    return float(np.mean(codes)) if codes else np.nan


def cached_daily(folder):
    daily = pd.read_csv(folder / "weather_daily.csv", parse_dates=["date"])
    if not {*EXTREMES, "relative_humidity_min", "relative_humidity_max"}.issubset(daily):
        hourly = pd.read_csv(folder / "weather_hourly_clean.csv", parse_dates=["date"])
        daily = add_daily_ranges(daily, hourly)
    return daily


def numeric_values(series):
    return pd.to_numeric(
        series.astype("string")
        .str.strip()
        .str.replace("%", "", regex=False)
        .str.replace("％", "", regex=False),
        errors="coerce",
    ).replace([np.inf, -np.inf], np.nan)


def date_values(series):
    def parse(value):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return pd.to_datetime(value, unit="D", origin="1899-12-30", errors="coerce")
        return pd.to_datetime(value, errors="coerce")

    return pd.to_datetime(series.map(parse)).dt.normalize()


def add_daily_ranges(daily, hourly):
    hourly = hourly.copy()
    hourly["date"] = pd.to_datetime(hourly.date).dt.normalize()
    ranges = hourly.groupby(["site_id", "date"])[["temperature", "relative_humidity"]].agg(
        lambda s: s.max() - s.min() if s.count() >= 24 else np.nan
    )
    ranges.columns = ["temperature_range", "humidity_range"]
    grouped = hourly.groupby(["site_id", "date"])[list(EXTREME_SOURCE)]
    stats = grouped.agg(["min", "max"])
    stats.columns = EXTREMES
    ranges = ranges.join(stats).join(hourly.groupby(["site_id", "date"]).relative_humidity.agg(["min", "max"]).add_prefix("relative_humidity_"))
    return daily.drop(columns=list(ranges), errors="ignore").merge(
        ranges.reset_index(), on=["site_id", "date"], how="left", validate="one_to_one"
    )


def clean_weather(path: Path, out: Path) -> pd.DataFrame:
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = wb.active
    rows = sheet.iter_rows(values_only=True)
    header = list(next(rows))
    required = ["地点号", "气象日期", "小时", *WEATHER_COLUMNS]
    missing = set(required) - set(header)
    if missing:
        raise ValueError(f"Weather columns missing: {missing}")
    positions = {name: header.index(name) for name in required}
    frames = []
    batch = []
    for row in rows:
        batch.append(
            {name: row[pos] if pos < len(row) else None for name, pos in positions.items()}
        )
        if len(batch) >= 50000:
            frames.append(pd.DataFrame(batch))
            batch = []
    if batch:
        frames.append(pd.DataFrame(batch))
    wb.close()
    if not frames:
        raise ValueError("Empty weather workbook")
    hourly = pd.concat(frames, ignore_index=True).rename(columns=WEATHER_COLUMNS)
    hourly = hourly.rename(columns={"地点号": "site_id", "气象日期": "date", "小时": "hour"})
    hourly["site_id"] = hourly.site_id.astype("string").str.strip()
    hourly["date"] = date_values(hourly.date)
    hourly["hour"] = pd.to_numeric(hourly.hour, errors="coerce")
    for col in WEATHER:
        hourly[col] = numeric_values(hourly[col])
    hourly = hourly.dropna(subset=["site_id", "date", "hour"])
    hourly = hourly[hourly.hour.between(0, 23)]
    for col in ["precipitation", "wind_speed", "radiation", "soil_moisture", "specific_humidity"]:
        hourly.loc[hourly[col] < 0, col] = np.nan
    hourly.loc[~hourly.relative_humidity.between(0, 100), "relative_humidity"] = np.nan
    hourly = hourly.drop_duplicates(["site_id", "date", "hour"], keep="last")
    hourly.to_csv(out / "weather_hourly_clean.csv", index=False, encoding="utf-8-sig")
    hourly["high_humidity_hour"] = (hourly.relative_humidity >= 80).where(
        hourly.relative_humidity.notna()
    )
    hourly["hot_hour"] = (hourly.temperature >= 30).where(hourly.temperature.notna())
    agg = {c: "mean" for c in WEATHER}
    agg["precipitation"] = lambda x: x.sum(min_count=1)
    agg.update(high_humidity_hour="sum", hot_hour="sum", hour="nunique")
    daily = (
        hourly.groupby(["site_id", "date"], as_index=False)
        .agg(agg)
        .rename(columns={"hour": "observed_hours"})
    )
    daily = add_daily_ranges(daily, hourly)
    daily.to_csv(out / "weather_daily.csv", index=False, encoding="utf-8-sig")
    return daily


def clean_disease(path: Path, out: Path) -> pd.DataFrame:
    df = pd.read_excel(path).rename(
        columns={"地点号": "site_id", "调查日期": "date", **TARGET_COLUMNS}
    )
    df["record_id"] = np.arange(2, len(df) + 2)
    required = ["site_id", "date", *TARGETS]
    if set(required) - set(df):
        raise ValueError(f"Disease columns missing: {set(required)-set(df)}")
    df["site_id"] = df.site_id.astype("string").str.strip()
    df["date"] = date_values(df.date)
    quality = []
    for col in TARGETS:
        raw = df[col].copy()
        df[col] = numeric_values(df[col])
        invalid = raw.notna() & (df[col].isna() | ~df[col].between(0, 100))
        for idx in df.index[invalid]:
            quality.append(
                {
                    "源表行号": int(df.at[idx, "record_id"]),
                    "字段": col,
                    "原值": str(raw.at[idx]),
                    "处理": "无法解析或超出0～100，置为空",
                }
            )
        df.loc[~df[col].between(0, 100), col] = np.nan
    for idx in df.index[df.site_id.isna() | df.date.isna()]:
        quality.append(
            {
                "源表行号": int(df.at[idx, "record_id"]),
                "字段": "地点号/日期",
                "原值": "",
                "处理": "关键字段缺失，删除该行",
            }
        )
    df = df.dropna(subset=["site_id", "date"])
    df["replicate_id_same_day"] = df.groupby(["site_id", "date"]).cumcount() + 1
    pd.DataFrame(quality, columns=["源表行号", "字段", "原值", "处理"]).to_csv(
        out / "survey_audit.csv", index=False, encoding="utf-8-sig"
    )
    # Distinct plots at one site/date are retained in this raw cleaned table.
    df.to_csv(out / "disease_clean.csv", index=False, encoding="utf-8-sig")
    return df


TARGET_NAMES = {
    "blight_incidence": "大斑病发病株率（%）",
    "blight_index": "大斑病病情指数",
    "gray_incidence": "灰斑病发病株率（%）",
    "gray_index": "灰斑病病情指数",
    "white_incidence": "白斑病发病株率（%）",
    "white_index": "白斑病病情指数",
}


TARGET_COLUMNS_2025 = {
    "大斑病发病株率": "blight_incidence",
    "大斑病病情指数": "blight_index",
    "灰斑病发病株率": "gray_incidence",
    "灰斑病病情指数": "gray_index",
    "白斑病发病株率": "white_incidence",
    "白斑病病情指数": "white_index",
}


def numeric(series):
    return pd.to_numeric(
        series.astype("string").str.strip().str.replace("%", "", regex=False), errors="coerce"
    ).astype(float)


def excel_dates(series):
    return pd.to_datetime(
        numeric(series), unit="D", origin="1899-12-30", errors="coerce"
    ).dt.normalize()


def weather_2025(path):
    with pd.ExcelFile(path) as book:
        return _weather_2025_sheets(book)


def _weather_2025_sheets(book):
    if len(book.sheet_names) < 12:
        raise ValueError("2025气象文件需要站点表和11个逐日气象工作表")
    blocks = []
    for number, sheet in enumerate(book.sheet_names[1:12], start=1):
        raw = pd.read_excel(book, sheet_name=sheet)
        columns = {
            "日期",
            "2m气温平均值(K)",
            "2m气温最大值(K)",
            "2m气温最小值(K)",
            "24小时内降水量之和(mm)",
            "2m比湿平均值(kg/kg)",
            "地面气压平均值(Pa)",
            "5cm土壤温度(K)",
            "10m风速平均值(m/s)",
            "短波辐射平均值(W/m2)",
            "土壤湿度(m3 m-3)",
        }
        if columns - set(raw):
            raise ValueError(f"{sheet}缺少字段：{sorted(columns - set(raw))}")
        frame = pd.DataFrame({"site_id": f"2025-{number:02d}", "date": excel_dates(raw["日期"])})
        frame["temperature"] = numeric(raw["2m气温平均值(K)"]) - 273.15
        frame["ground_temperature"] = numeric(raw["5cm土壤温度(K)"]) - 273.15
        frame["precipitation"] = numeric(raw["24小时内降水量之和(mm)"])
        frame["wind_speed"] = numeric(raw["10m风速平均值(m/s)"])
        frame["pressure"] = numeric(raw["地面气压平均值(Pa)"]) / 100
        frame["radiation"] = numeric(raw["短波辐射平均值(W/m2)"])
        frame["specific_humidity"] = numeric(raw["2m比湿平均值(kg/kg)"])
        frame["soil_moisture"] = numeric(raw["土壤湿度(m3 m-3)"])
        vapour = (
            frame.specific_humidity * frame.pressure / (0.622 + 0.378 * frame.specific_humidity)
        )
        saturation = 6.112 * np.exp(17.67 * frame.temperature / (frame.temperature + 243.5))
        frame["relative_humidity"] = (100 * vapour / saturation).where(lambda s: s.between(0, 100))
        frame["temperature_range"] = numeric(raw["2m气温最大值(K)"]) - numeric(
            raw["2m气温最小值(K)"]
        )
        for name, (pattern, scale, offset) in EXTREME_SOURCE.items():
            for op, label in [("min", "最小"), ("max", "最大")]:
                frame[f"{name}_{op}"] = numeric(raw[pattern.format(label)]) * scale + offset
        for op, label in [("avg", "平均"), ("max", "最大"), ("min", "最小")]:
            frame["surface_temp_" + op] = numeric(raw[f"地表温度{label}值(K)"]) - 273.15
        frame["soil_rel_humidity"] = numeric(raw["0-10cm土壤相对湿度(percent)"])
        frame["humidity_range"] = np.nan
        frame["observed_hours"] = np.nan
        frame["high_humidity_hour"] = np.nan
        frame["hot_hour"] = np.nan
        blocks.append(
            frame[
                [
                    "site_id",
                    "date",
                    *WEATHER,
                    *EXTREMES, "surface_temp_avg", "surface_temp_max", "surface_temp_min", "soil_rel_humidity",
                    "temperature_range",
                    "humidity_range",
                    "observed_hours",
                    "high_humidity_hour",
                    "hot_hour",
                ]
            ]
        )
    result = pd.concat(blocks, ignore_index=True).dropna(subset=["date"])
    if result.duplicated(["site_id", "date"]).any():
        raise ValueError("2025气象文件包含同地点同日期重复记录")
    return result


def disease_2025(path):
    raw = pd.read_excel(path)
    required = {"序号", "时间", *(k for k, v in TARGET_COLUMNS_2025.items() if v in TARGETS)}
    if required - set(raw):
        raise ValueError(f"2025调查文件缺少字段：{sorted(required - set(raw))}")
    result = raw.rename(columns=TARGET_COLUMNS_2025).copy()
    site = pd.to_numeric(result["序号"], errors="coerce")
    if site.isna().any() or (~site.between(1, 11)).any() or (site % 1 != 0).any():
        raise ValueError("2025调查文件的站点序号必须为1～11的整数")
    result["site_id"] = site.map(lambda value: f"2025-{int(value):02d}")
    result["date"] = excel_dates(result["时间"])
    if result.date.isna().any():
        raise ValueError("2025调查文件含无法解析的日期")
    for target in TARGETS:
        result[target] = numeric(result[target]).where(lambda values: values.between(0, 100))
    return result


def numeric_features(frame, columns):
    """Give XGBoost float columns with numpy NaN for missing values."""
    return frame.loc[:, columns].apply(pd.to_numeric, errors="coerce").astype("float64")


BASE = """
wind_speed wind_speed_max wind_speed_min precipitation_max precipitation_min precipitation
relative_humidity relative_humidity_max relative_humidity_min temperature temperature_max
temperature_min soil_moisture surface_temp_avg surface_temp_max surface_temp_min
pressure pressure_max pressure_min radiation radiation_max radiation_min soil_rel_humidity
ground_temperature
""".split()
ENGINEERED = """
previous_stage gdd_cum rain_sum_7d rain_sum_14d rain_sum_21d rain_sum_28d
rainy_streak_days rain_gap_days temp_7d_mean temp_14d_mean temp_21d_mean temp_28d_mean
temp_range_24h_c rh_7d_mean rh_14d_mean rh_21d_mean rh_28d_mean humidity_range_daily
soil_rel_humidity_7d_mean soil_rel_humidity_14d_mean soil_rel_humidity_21d_mean soil_rel_humidity_28d_mean
wind_7d_mean wind_28d_mean is_weak_wind_day weak_wind_streak_days radiation_7d_mean
radiation_28d_mean low_radiation_streak_days hot_streak_days cold_streak_days
optimal_temp_streak_days high_humidity_streak_days high_humidity_7d_count high_humidity_28d_count
heavy_rain_7d_count heavy_rain_28d_count heavy_rain_streak_days max_single_day_rain_7d
max_single_day_rain_28d hot_humid_streak_days optimal_temp_humid_streak_days weak_wind_humid_streak_days
""".split()
FEATURES = BASE + ENGINEERED + ["previous_index"]
assert len(set(FEATURES)) == len(FEATURES) == 68


def model_inputs(rows, target, columns):
    if list(columns) != FEATURES or target not in TARGETS:
        raise ValueError("Expected a 68-feature disease index model")
    return numeric_features(rows.assign(previous_index=rows["start_" + target]), FEATURES)


def model_weather(daily):
    pieces = []
    for site, block in daily.groupby("site_id"):
        f = block.set_index("date").sort_index().asfreq("D").reindex(columns=BASE).copy()
        t, h, r = f.temperature, f.relative_humidity, f.precipitation
        w, rad = f.wind_speed, f.radiation
        f["required_weather_days"] = f[REQUIRED_WEATHER].notna().all(axis=1).rolling(28).sum()
        f["gdd_cum"] = (t-10).clip(lower=0).groupby(f.index.year).cumsum()
        f["temp_range_24h_c"] = f.temperature_max - f.temperature_min
        f["humidity_range_daily"] = f.relative_humidity_max - f.relative_humidity_min
        wet, heavy = h >= 90, r >= 25
        weak, hot, optimal = w < 3, t >= 28, t.between(25, 28)
        f["is_weak_wind_day"] = weak.astype(float).where(w.notna())
        for n in WINDOWS:
            f[f"rain_sum_{n}d"] = r.rolling(n).sum()
            for key, values in [("temp", t), ("rh", h), ("soil_rel_humidity", f.soil_rel_humidity)]:
                f[f"{key}_{n}d_mean"] = values.rolling(n).mean()
        for n in (7, 28):
            f[f"wind_{n}d_mean"] = w.rolling(n).mean()
            f[f"radiation_{n}d_mean"] = rad.rolling(n).mean()
            f[f"high_humidity_{n}d_count"] = wet.where(h.notna()).rolling(n).sum()
            f[f"heavy_rain_{n}d_count"] = heavy.where(r.notna()).rolling(n).sum()
            f[f"max_single_day_rain_{n}d"] = r.rolling(n).max()
        dates = f.index.to_series()
        f["rain_gap_days"] = (dates - dates.where(r > 0).ffill()).dt.days.where(r.notna())
        for key, flag, valid in [
            ("rainy", r > 0, r.notna()), ("weak_wind", weak, w.notna()),
            ("low_radiation", rad < 100, rad.notna()), ("hot", hot, t.notna()),
            ("cold", t < 18, t.notna()), ("optimal_temp", optimal, t.notna()),
            ("high_humidity", wet, h.notna()), ("heavy_rain", heavy, r.notna()),
            ("hot_humid", hot & wet, t.notna() & h.notna()),
            ("optimal_temp_humid", optimal & wet, t.notna() & h.notna()),
            ("weak_wind_humid", weak & wet, w.notna() & h.notna()),
        ]:
            flag = flag & valid
            f[key+"_streak_days"] = flag.groupby((~flag).cumsum()).cumsum().where(valid)
        pieces.append(f.assign(site_id=site).reset_index())
    return pd.concat(pieces, ignore_index=True)


def training_table(daily, disease):
    survey = (
        disease.groupby(["site_id", "date"], as_index=False)[TARGETS]
        .mean()
        .sort_values(["site_id", "date"])
    )
    stage = disease["生育期"].map(stage_code)
    stage_table = stage.groupby([disease.site_id, disease.date]).mean()
    survey["stage"] = stage_table.reindex(
        pd.MultiIndex.from_frame(survey[["site_id", "date"]])
    ).to_numpy()
    keys = survey.site_id

    def previous(values):
        return values.groupby(keys).ffill().groupby(keys).shift()

    survey["previous_stage"] = previous(survey.stage)
    survey = survey.drop(columns="stage")
    weather = model_weather(daily)
    # 按站点、按每个目标寻找严格早于当前日期的有效调查。
    for target in TARGETS:
        known_date = survey.date.where(survey[target].notna())
        prior_date = known_date.groupby(survey.site_id).ffill().groupby(survey.site_id).shift(1)
        prior = survey.groupby("site_id")[target].ffill().groupby(survey.site_id).shift(1)
        survey[f"start_{target}"] = prior
        survey[f"gap_{target}"] = (survey.date - prior_date).dt.days
    result = survey.merge(weather, on=["site_id", "date"], how="left", validate="one_to_one")
    return result[result.required_weather_days == LOOKBACK].copy(), BASE + ENGINEERED
