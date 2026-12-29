# 玉米叶斑病预测 · XGBoost

独立 XGBoost 使用 84 维输入，不含海拔。大斑病、灰斑病和白斑病分别预测自最近一次实测以来的病情指数增量。每个目标日独立计算，日均温低于 10℃ 时输出 0。

## 快速开始

在项目虚拟环境中进入 train.py 所在目录。训练使用 2025 年两份原始表、2026 年清洗缓存及 legacy_backup/ 下的旧模型。旧模型仅用于指标对比。

```powershell
python -B train.py
python -B -m unittest discover -s tests
```

重新训练会更新 outputs_84/ 中的同名文件。应用从 ../models/Xgboost/ 加载三个模型包。测试会对比该目录中的正式模型与 outputs_84/predictions.csv 的留站预测。

## 数据文件

| data/raw/ 下的文件 | 原始文件名 |
|---|---|
| survey_2025.xlsx | 2025定点监测叶斑病调查数据.xlsx |
| weather_daily_2025.xlsx | 2025年定点监测气象数据.xlsx |
| survey_2026.xlsx | 2026玉米叶斑病定点监测数据1111_含地点号.xlsx |
| weather_hourly_2026.xlsx | 叶斑病定点监测气象数据_逐小时.xlsx |

## 项目结构

- train.py 固定使用 [maize/interval.py](maize/interval.py) 的 FULL_COLUMNS。原有 68 列与区间模型 19 列合并，重叠的 previous_index、previous_stage、gdd_cum 采用区间模型的定义。积温计算使用发布前 28 天至目标日的气温。
- data/processed/ 保存 2026 年逐日及逐小时气象、调查数据和清洗记录。
- outputs_84/ 保存三个留站模型包、原生模型、参数与特征顺序（selection.json）、逐条预测（predictions.csv）和评估指标（metrics.csv）。new 列对应 84 维预测。

## 验证与分级

按年度站点编号分五折，用所有折外样本的平均绝对误差选参。留站实验保留定2026-021 至 023 用于测试。跨年实验用 2025 年训练、2026 年测试。回测采用实况气象和上次有效调查值。

三种病害的平均 MAE 为留站 0.1083、留站训练集内五折验证 1.8775、跨年 2.3604。每种病害只有 14 条留站样本，其中白斑病实测值全部为零。线上等级由 ../a_config.py 中的 classify_risk 计算。
