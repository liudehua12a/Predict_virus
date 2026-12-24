# 天气数据定时更新交接说明

## 1. 文档用途

本文说明项目每天如何从和风天气获取未来预报和前一日实况，并将整理后的日尺度天气数据写入SQLite数据库。新接手人员可据此维护Windows任务计划、检查运行日志、处理常见失败。

天气更新任务负责维护气象数据，不会在任务运行时训练LSTM或XGBoost模型，也不会自动执行病害预测。在线预测会读取本任务写入的天气记录。



说明：

1. > [!NOTE]
   >
   > **和风天气的 JWT 相关密钥，自行去申请；申请后，将项目内已有的“和风天气”的 JWT 私钥文件和相关配置替换掉。**----- 后续现有密钥将无法使用，请尽快替换。

2. 该文档内的图片在Typora内显示正常。

第1点内的相关文件和内容，如图所示：

![image-20261224180344790](C:\Users\897\AppData\Roaming\Typora\typora-user-images\image-20261224180344790.png)

![image-20261224180306728](C:\Users\897\AppData\Roaming\Typora\typora-user-images\image-20261224180306728.png)

![image-20261224180421044](C:\Users\897\AppData\Roaming\Typora\typora-user-images\image-20261224180421044.png)

## 2. 数据流概览

项目每天更新两类数据。

1. **未来天气预报**：按启用点位读取经纬度，调用和风天气逐小时预报接口，获取168小时数据，保留完整自然日并聚合为日记录。
2. **历史天气订正**：调用和风天气历史逐小时接口，获取前一日实况，将其聚合为日记录并更新数据库中同点位、同日期的预报记录。

整体数据流如下。

```text
site_info启用点位及经纬度
        ↓
和风天气逐小时接口
        ↓
小时数据标准化与完整日筛选
        ↓
日尺度聚合
        ↓
weather_daily按site_id和date插入或更新
        ↓
在线预测读取预报天气与历史天气
```

## 3. 代码入口与文件

| 文件 | 用途 |
|---|---|
| `scripts/run_forecast_task.py` | 未来168小时预报任务入口 |
| `scripts/run_history_override_task.py` | 前一日历史天气订正任务入口 |
| `scripts/r_weather_schedule_service.py` | 点位循环、接口调用、完整日筛选、聚合和入库流程 |
| `algorithm/h_qweather_api.py` | 和风天气接口调用、响应标准化及小时转日聚合 |
| `algorithm/k_weather_data_storage.py` | 数据库连接、天气日表读取、来源优先级和upsert写入 |
| `scripts/utils/logger.py` | 生成每日任务日志 |
| `algorithm/ed25519-private.pem` | JWT签名私钥文件，运行账号必须有读取权限 |

任务入口脚本只运行一次后退出，持续定时由Windows任务计划程序负责。仓库内没有保存Windows任务计划程序的触发器配置。

## 4. 定时任务与执行顺序

现有运行日志样例显示，未来预报任务约在每天23:55运行，历史订正任务约在次日02:00运行。最终执行时间、触发器和任务名称以运行机器上的Windows任务计划程序为准，请在下方补充实际配置截图。

建议保持预报任务先运行、历史订正任务后运行。这样预报任务先写入未来日期的天气，次日历史任务再用实际天气订正前一天。

### 4.1 未来预报任务

执行文件为 `scripts/run_forecast_task.py`。程序从 `site_info` 中读取 `is_active = 1` 且经纬度完整的点位。每个点位请求168小时逐小时预报，按自然日统计小时数，只保留达到24小时要求的完整日期，再聚合为日尺度数据。

聚合后的记录写入 `weather_daily`，数据来源标记为 `forecast_hourly`。每个点位通常生成未来7个完整自然日的记录。遇到接口无数据或没有完整日时，该点位会记录跳过信息。

### 4.2 前一日历史订正任务

执行文件为 `scripts/run_history_override_task.py`。程序根据运行机器本地日期确定前一天，逐点请求历史逐小时天气。接口数据达到24小时要求后聚合为一条日记录，写入 `weather_daily`，来源标记为 `history`。

历史记录的来源优先级高于预报记录，因此会更新同一 `site_id` 和日期上的预报数据。若历史小时数不足或接口未返回数据，该点位会写入跳过日志，需要检查后决定是否手动补跑。

### 4.3 Windows任务计划程序配置

![image-20261224180549287](C:\Users\897\AppData\Roaming\Typora\typora-user-images\image-20261224180549287.png)

两个任务都应使用项目Python环境、对应入口脚本和项目根目录作为“起始于”目录。项目根目录示例为 `E:\CDUT\CLZY\workplace\Predict_virus`，其他部署位置请使用实际路径。

**未来预报任务的操作参数示例及图片：**

![image-20261224180654456](C:\Users\897\AppData\Roaming\Typora\typora-user-images\image-20261224180654456.png)

![image-20261224180714252](C:\Users\897\AppData\Roaming\Typora\typora-user-images\image-20261224180714252.png)

![image-20261224180745969](C:\Users\897\AppData\Roaming\Typora\typora-user-images\image-20261224180745969.png)

- 程序或脚本：`E:\CDUT\CLZY\workplace\Predict_virus\.venv\Scripts\python.exe` 

- 添加参数：`scripts\run_forecast_task.py`

- 起始于：`E:\CDUT\CLZY\workplace\Predict_virus`

  ![image-20261224181045459](C:\Users\897\AppData\Roaming\Typora\typora-user-images\image-20261224181045459.png)

以上参数为示例，以实际路径为准。



**历史订正任务的操作参数示例及图片：**

- 程序或脚本：`E:\CDUT\CLZY\workplace\Predict_virus\.venv\Scripts\python.exe`
- 添加参数：`scripts\run_history_override_task.py`
- 起始于：`E:\CDUT\CLZY\workplace\Predict_virus`

以上参数为示例，以实际路径为准。

![image-20261224181058457](C:\Users\897\AppData\Roaming\Typora\typora-user-images\image-20261224181058457.png)

![image-20261224181107869](C:\Users\897\AppData\Roaming\Typora\typora-user-images\image-20261224181107869.png)



使用其他Python环境时，应将程序路径改为该环境的Python可执行文件。两个任务的“起始于”均建议设为项目根目录，因为日志模块按相对路径写入项目的 `logs` 目录。

## 5. 数据库位置与写入规则

### 5.1 数据库路径

当前 `txr` 开发环境解析到的数据库为：

```text
E:\CDUT\CLZY\workplace\Predict_virus\algorithm\data\nky-CornPre.db
```

代码通过 `algorithm/k_weather_data_storage.py` 获取数据库路径。若存在 `algorithm/data/config.ini` 且设置了 `[database] db_path`，该配置会覆盖开发环境默认路径。接手时请先确认实际任务运行环境解析到的数据库路径，避免任务写入另一份数据库。

### 5.2 写入表和字段

天气日记录写入 `weather_daily` 表，以 `site_id` 和 `date` 作为唯一组合。记录包括风速、降水、空气湿度、气温、土壤湿度、地表温度、气压、太阳辐射、土壤相对湿度、土壤温度、数据来源和更新时间等字段。

入库采用插入或更新方式。同一地点、同一日期已存在时，程序根据数据来源优先级决定是否覆盖。

| 数据来源 | 优先级 | 含义 |
|---|---:|---|
| `mock` | 1 | 模拟数据 |
| `forecast_daily` | 2 | 日尺度预报数据 |
| `forecast_hourly` | 3 | 逐小时预报聚合数据 |
| `history` | 4 | 历史实况聚合数据 |

新数据来源优先级低于数据库已有记录时会跳过写入。优先级相同或更高时允许更新。因此，历史实况可以订正预报，较低优先级的预报不会覆盖已入库历史实况。

## 6. 手动运行与补跑

在项目根目录打开PowerShell，使用项目虚拟环境运行任务。

```powershell
.\.venv\Scripts\python.exe .\scripts\run_forecast_task.py
.\.venv\Scripts\python.exe .\scripts\run_history_override_task.py
```

补跑前先判断缺少的是未来预报还是前一日历史实况。只运行对应入口脚本，完成后检查日志和数据库记录。补跑历史任务会覆盖同日期、同点位的较低优先级预报数据。

## 7. 每日检查清单

每天至少完成以下检查。

1. 确认 `logs/forecast_YYYYMMDD.log` 和 `logs/history_YYYYMMDD.log` 已生成。
2. 搜索日志中的 `[失败]`、`跳过`、`错误`，并逐点核对，不只看任务计划程序的“上次运行结果”。
3. 检查每个启用点位是否有预报完成记录，预报日期是否覆盖未来完整自然日，插入、更新、跳过数量是否合理。
4. 检查历史任务是否成功处理前一天，正常情况下应有24小时历史数据并聚合为日记录。
5. 检查数据库 `weather_daily` 中各点位的 `data_source`、日期范围和记录数量。
6. 检查在线预测是否仍能读取所需的未来预报日记录。

可在数据库工具中使用以下查询检查数据概况。

```sql
SELECT site_id, data_source, COUNT(*) AS day_count,
       MIN(date) AS first_date, MAX(date) AS latest_date
FROM weather_daily
GROUP BY site_id, data_source
ORDER BY site_id, data_source;
```

任务函数会逐点捕获并记录异常，因此某个点位失败时，整批任务仍可能继续处理其他点位。日志末尾出现“所有点位执行完成”并不能单独证明所有点位都成功。Windows任务计划程序的运行状态也不能代替逐点日志检查。

## 8. 常见故障处理

| 现象 | 检查方向 |
|---|---|
| 没有生成日志 | 检查任务计划触发器、Python路径、脚本参数、运行账号权限和“起始于”目录 |
| 日志提示密钥读取失败或接口认证失败 | 确认运行账号可读取 `algorithm/ed25519-private.pem`，检查和风天气账号配置及系统时间 |
| 所有点位数为0 | 检查实际连接的数据库是否正确，确认 `site_info` 有启用记录且经纬度完整 |
| 预报小时数据为空或完整日不足 | 检查网络连通、和风天气接口响应、点位坐标和接口配额 |
| 历史小时数不足24 | 查看接口响应日期和小时数，记录该点位并在数据可用后补跑 |
| 数据库中没有更新 | 确认任务连接的数据库路径，查看日志中的插入、更新和跳过统计，并检查来源优先级 |
| 在线预测提示未来预报日表缺失 | 按报错中的点位和日期检查 `weather_daily` 中 `forecast_hourly` 或 `forecast_daily` 数据，再决定是否补跑预报任务 |
| 数据库被占用或写入失败 | 检查是否有多个任务实例同时运行、程序是否正在执行数据库维护，并查看日志堆栈 |

## 9. 交接和维护注意事项

- 新增或调整点位时，核对 `site_info` 的启用状态、经纬度和对应批次信息。
- 更换运行账号时，确认其有项目目录读取权限、`logs` 写入权限、数据库写入权限和私钥读取权限。
- 不要把私钥内容复制到README、聊天记录或普通工单中。
- 不要直接用其他Git分支的整个数据库文件覆盖当前数据库。需要迁移数据时先备份，再按表和字段核对后迁移。
- 修改字段、数据来源优先级或聚合方式后，应同步复核在线预测对未来天气数据的读取条件。
- 任务计划程序截图应展示实际部署机器上的触发器和操作配置。本文的运行时间来自现有日志样例，最终以实际任务计划为准。
