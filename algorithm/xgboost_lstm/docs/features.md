# LSTM 与 XGBoost 融合模型输入特征清单

五折共 15 个模型，按模型保存的输入顺序列出。每种病害使用 28 × 16 的逐日序列和 38 维表格输入。

## 逐日气象序列（含目标日及此前 27 天）

|序号|特征|字段|
|---:|---|---|
|1|日平均风速|`wind_avg`|
|2|日最大风速|`wind_max`|
|3|日最小风速|`wind_min`|
|4|日内最大降水量|`precip_max`|
|5|日内最小降水量|`precip_min`|
|6|日累计降水量|`precip_sum`|
|7|日平均相对湿度|`relative_humidity`|
|8|日最大相对湿度|`relative_humidity_max`|
|9|日最小相对湿度|`relative_humidity_min`|
|10|日平均气温|`temp_avg_c`|
|11|日最高气温|`temp_max_c`|
|12|日最低气温|`temp_min_c`|
|13|土壤水分|`soil_moisture`|
|14|日平均气压|`pressure_kpa`|
|15|日最高气压|`pressure_max_kpa`|
|16|日最低气压|`pressure_min_kpa`|

## 表格分支前 36 项

|序号|特征|字段|
|---:|---|---|
|1|累积有效积温|`gdd_cum`|
|2|生育期编码|`stage_code`|
|3|21天累计降水量|`rain_21d_sum`|
|4|7天累计降水量|`rain_7d_sum`|
|5|14天累计降水量|`rain_14d_sum`|
|6|28天累计降水量|`rain_28d_sum`|
|7|连续降水天数|`rainy_streak_days`|
|8|连续无雨天数|`rain_gap_days`|
|9|21天平均气温|`temp_21d_mean`|
|10|7天平均气温|`temp_7d_mean`|
|11|14天平均气温|`temp_14d_mean`|
|12|28天平均气温|`temp_28d_mean`|
|13|当日气温极差|`temp_range_24h_c`|
|14|21天平均相对湿度|`rh_21d_mean`|
|15|7天平均相对湿度|`rh_7d_mean`|
|16|14天平均相对湿度|`rh_14d_mean`|
|17|28天平均相对湿度|`rh_28d_mean`|
|18|当日相对湿度极差|`humidity_range_daily`|
|19|7天平均风速|`wind_7d_mean`|
|20|28天平均风速|`wind_28d_mean`|
|21|当日弱风标记|`is_weak_wind_day`|
|22|连续弱风天数|`weak_wind_streak_days`|
|23|连续高温天数|`hot_streak_days`|
|24|连续低温天数|`cold_streak_days`|
|25|连续适温天数|`optimal_temp_streak_days`|
|26|连续高湿天数|`high_humidity_streak_days`|
|27|7天高湿日数|`high_humidity_7d_count`|
|28|28天高湿日数|`high_humidity_28d_count`|
|29|7天强降水日数|`heavy_rain_7d_count`|
|30|28天强降水日数|`heavy_rain_28d_count`|
|31|连续强降水天数|`heavy_rain_streak_days`|
|32|7天最大单日降水量|`max_single_day_rain_7d`|
|33|28天最大单日降水量|`max_single_day_rain_28d`|
|34|连续高温高湿天数|`hot_humid_streak_days`|
|35|连续适温高湿天数|`optimal_temp_humid_streak_days`|
|36|连续弱风高湿天数|`weak_wind_humid_streak_days`|

## 表格分支第 37、38 项

取前一次有效调查的发病株率与病情指数，分别除以 100。下表为读取的上一条调查记录字段。

|模型|37 发病株率|38 病情指数|
|---|---|---|
|灰斑病|`gray_incidence`|`gray_index`|
|大斑病|`blight_incidence`|`blight_index`|
|白斑病|`white_incidence`|`white_index`|

## 残差回归器

每个 XGBoost 回归器按顺序接收 24 维神经网络融合表示及 38 维标准化表格输入，共 62 维。融合表示由网络学习，没有逐维对应的气象变量名。

## 过程特征定义

低温、适温和高温分别使用日均气温低于 18 ℃、25～28 ℃、高于 28 ℃。高湿为日均相对湿度至少 90%，弱风为日均风速不超过 3 m/s。降水日要求日累计降水量大于 0.1 mm，强降水日要求至少 25 mm。积温以 10 ℃ 为基温，自可用气象序列起点累积。以上为实验代码中的特征定义。
