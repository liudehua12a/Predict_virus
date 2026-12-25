# 玉米叶斑病 LSTM 与 XGBoost 融合模型

使用 Python 3.12，在本目录下运行。完整包可先验证已训练模型，再按需重训。只加载可信来源的模型。

```powershell
python -m pip install -r requirements.txt
python -B verify_fusion.py
python -B location_cv.py
```

location_cv.py 是按地点分组五折训练入口。train_joint.py 提供数据准备，单独运行会执行另一套固定站点实验。01 至 04 的文件名用于动态导入，请保持不变。
2025 年调查和气象 Excel 放在 data/，2026 年已清洗的 disease_clean.csv 和 weather_hourly_clean.csv 放在 data/processed/。不需要另一个项目。源码包需自行补齐上述数据，训练后才能验证。
results_location_cv/ 下的 joint_*.pt 对应五折三种病害。weights.csv 是验证集确定的增量权重，必须与模型一同保留。split.csv 记录站点分组，predictions.csv 保存逐次预测，metrics.csv 保存各目标的评价结果。重训会更新同名文件。
verify_fusion.py 对当前数据集复核 1548 条预测、权重及 MAE。换数据后需调整该脚本的记录数检查。已提供的模型是交叉验证模型，没有额外的全量部署模型。
