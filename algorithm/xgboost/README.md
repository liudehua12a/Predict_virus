# 玉米叶斑病预测 · XGBoost

合并 2025、2026 年数据，采用 69 个输入特征，对大斑病、灰斑病和白斑病分别训练发病株率及病情指数的日变化率模型。

## 快速开始

使用 Python 3.12，在 train.py 所在目录运行。完整包包含原始数据、2026 年清洗缓存和已训练模型。源码包需要先将下表四份 Excel 放入 data/raw/。

```powershell
python -m pip install -r requirements.txt
python -B -m unittest
python -B train.py
```

首次运行会清洗数据。已有缓存时可用以下命令跳过 2026 年清洗，2025 年仍读取原始 Excel。重新训练会更新 outputs/ 中的同名文件。

```powershell
python -B train.py --cached-2026 --trials 40 --max-rounds 300
```

## 数据文件

| data/raw/ 下的文件 | 原始文件名 |
|---|---|
| survey_2025.xlsx | 2025定点监测叶斑病调查数据.xlsx |
| weather_daily_2025.xlsx | 2025年定点监测气象数据.xlsx |
| survey_2026.xlsx | 2026玉米叶斑病定点监测数据1111_含地点号.xlsx |
| weather_hourly_2026.xlsx | 叶斑病定点监测气象数据_逐小时.xlsx |

## 项目结构

- train.py 为唯一训练入口。maize/features.py 负责清洗和特征工程，maize/training.py 负责样本构建、参数和模型导出。
- tests/ 保存特征和等级边界测试。[特征说明](docs/features.md) 列出全部 69 项输入。
- data/processed/ 保存 2026 年逐日及逐小时气象、调查数据和清洗记录。
- outputs/models/ 保存六个 XGBoost 模型、配置和三个 joblib 模型包（.pt）。
- outputs/trials/ 保存各目标的 Optuna 搜索记录。
- outputs/reports/ 包含 cross_validation.md、metrics.json、best_parameters.json、di_predictions.csv 和 di_confusion_matrix.csv。

## 验证与分级

按年度站点编号分五折，用五折等权平均 MAE 选择超参数及轮数，再对整个开发集重训。2026 年 021–023 站点仅参与最终测试。历史实验已查看过这些站点的结果。评估使用截至调查日的实况气象和上次有效调查值。

最终病情指数按舍入前 DI 分级。DI ≤ 5 为低，5 < DI ≤ 30 为中，DI > 30 为高。混淆矩阵行为实测，列为预测。当前测试样本的实测等级均为低。
