from pathlib import Path
import sys
import sqlite3
import pandas as pd
from datetime import datetime, timedelta
import os

# Matplotlib 图片标注组件
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
# PIL 用于高质量图片读取
from PIL import Image

# 引入打包路径兼容工具
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pyinstaller_utils as pkgutil

# 项目根目录（兼容打包后路径）
ROOT_DIR = pkgutil.get_root_path()
ALGORITHM_DIR = ROOT_DIR / "algorithm"

# 把 algorithm 目录加入导入路径，使内部模块可相互引用
sys.path.insert(0, str(ALGORITHM_DIR))

# 统一数据库路径（兼容打包后路径）
DB_PATH = pkgutil.get_db_path()


def get_connection():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def _normalize_ui_date(value):
    """Normalize DB, Python, and Excel serial dates to YYYY-MM-DD for chart alignment."""
    if value is None:
        return None
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m-%d")

    text = str(value).strip()
    if not text:
        return None

    try:
        serial = float(text)
        if serial > 30000:
            return (datetime(1899, 12, 30) + timedelta(days=serial)).strftime("%Y-%m-%d")
    except Exception:
        pass

    try:
        return pd.to_datetime(text, errors="raise").strftime("%Y-%m-%d")
    except Exception:
        return None


def _weather_icon_key_from_humidity(humidity):
    """Use the same humidity threshold as the existing weather display."""
    try:
        humidity_value = float(humidity)
    except Exception:
        humidity_value = 0.0
    if humidity_value > 80:
        return "rain"
    if humidity_value > 50:
        return "cloud"
    return "sun"


def get_recent_observation_context(site_id: int, batch_id: int, before_date: str, limit: int = 3):
    """Read the latest real survey records before prediction start for the selected region."""
    before_date_norm = _normalize_ui_date(before_date)
    if not before_date_norm:
        return []

    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT
                observation_id,
                survey_date,
                gray_index,
                blight_index,
                white_index
            FROM disease_observation
            WHERE site_id = ?
              AND batch_id = ?
            ;
            """,
            (site_id, batch_id),
        ).fetchall()

    latest_by_date = {}
    for row in rows:
        survey_date = _normalize_ui_date(row["survey_date"])
        if not survey_date or survey_date >= before_date_norm:
            continue
        current = latest_by_date.get(survey_date)
        if current is None or int(row["observation_id"]) > int(current["observation_id"]):
            latest_by_date[survey_date] = {
                "observation_id": row["observation_id"],
                "date": survey_date,
                "gray": row["gray_index"],
                "blight": row["blight_index"],
                "white": row["white_index"],
            }

    return sorted(latest_by_date.values(), key=lambda item: item["date"])[-limit:]


def get_weather_data_for_dates(site_id: int, dates):
    """Fetch weather rows by exact dates so history and forecast points share one x-axis."""
    normalized_dates = []
    for date_text in dates:
        normalized = _normalize_ui_date(date_text)
        if normalized and normalized not in normalized_dates:
            normalized_dates.append(normalized)
    if not normalized_dates:
        return {}

    placeholders = ",".join(["?"] * len(normalized_dates))
    sql = f"""
        SELECT date, temp_avg_c, relative_humidity
        FROM weather_daily
        WHERE site_id = ?
          AND date IN ({placeholders})
        ORDER BY date ASC
    ;
    """

    with get_connection() as conn:
        rows = conn.execute(sql, (site_id, *normalized_dates)).fetchall()

    weather_by_date = {}
    for row in rows:
        date_text = _normalize_ui_date(row["date"])
        weather_by_date[date_text] = {
            "date": date_text,
            "temp": row["temp_avg_c"],
            "humidity": row["relative_humidity"],
            "icon": _weather_icon_key_from_humidity(row["relative_humidity"]),
        }
    return weather_by_date


def import_site_batch(file_path: str):
    """
    导入点位 + 批次基础信息表
    这里改成函数内再导入，避免启动 UI 时加载整套算法
    """
    from algorithm import q_site_batch_import_service as site_batch_service
    return site_batch_service.import_site_batch_excel(file_path)


def import_observation(file_path: str):
    """
    导入真实调查表：只入库，不触发预测/重算
    """
    from algorithm import o_observation_import_service as observation_service
    return observation_service.import_observation_only(file_path)


def run_prediction(site_id: int, batch_id: int, model_type: str = "LSTM"):
    """
    触发单个 site + batch 的在线预测
    这里改成函数内再导入，避免启动 UI 时加载整套算法
    """
    import n_online_prediction_service as prediction_service
    return prediction_service.run_online_prediction_for_today(
        site_id=site_id,
        batch_id=batch_id,
        model_type=model_type,
        today_date=None,
        forecast_days=7,
    )


def list_site_batch_pairs():
    """
    启动 UI 时只读取 site + batch 列表，不导入 torch / 模型 / 天气模块
    """
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT
                s.site_id,
                s.site_name,
                b.batch_id,
                b.batch_name
            FROM survey_batch b
            JOIN site_info s
              ON b.site_id = s.site_id
            WHERE b.is_active = 1
            ORDER BY s.site_name, b.batch_name
        """).fetchall()

    return [dict(r) for r in rows]


def risk_label_from_value(value):
    from a_config import classify_risk
    return classify_risk(value)


def draw_disease_levels(ax):
    from a_config import DI_THRESHOLDS
    bounds = (0, *DI_THRESHOLDS, 100)
    colors = ("#ffffff", "#bce8ca", "#daed90", "#ffe078", "#f9a864", "#ef7777")
    for low, high, color in zip(bounds, bounds[1:], colors):
        ax.axhspan(low, high, facecolor=color, alpha=0.42, zorder=0)
    ax.set_yticks([0, 10, 20, 40, 60, 80, 100])
    ax.set_ylabel("病情指数 (%)")


def build_ui_result_from_dataframe(df, site_id, batch_id, model_type):
    """
    把 prediction.py 风格 DataFrame 转成前端可视化需要的 results_by_disease 结构
    
    参数:
        df: DataFrame 预测结果
        site_id: 站点 ID
        batch_id: 批次 ID
        model_type: 模型类型
    
    返回:
        dict: 前端可视化需要的结果结构
    """
    if df is None or len(df) == 0:
        return {
            'site_id': site_id,
            'batch_id': batch_id,
            'model_type': model_type,
            'predict_dates': [],
            'prediction_run_id': f'ui_{datetime.now().strftime("%Y%m%d%H%M%S")}',
            'results_by_disease': {'gray': [], 'blight': [], 'white': []},
        }

    from a_config import is_index_only
    index_only = is_index_only(model_type)
    work = df.copy()
    work['date'] = pd.to_datetime(work['date'], errors='coerce').dt.strftime('%Y-%m-%d')
    work = work.sort_values('date')

    mapping = {
        'gray': {'cn': '灰斑病', 'prob_col': '灰斑病_发病概率(%)'},
        'blight': {'cn': '大斑病', 'prob_col': '大斑病_发病概率(%)'},
        'white': {'cn': '白斑病', 'prob_col': '白斑病_发病概率(%)'},
    }

    results_by_disease = {}
    for disease_key, conf in mapping.items():
        col = conf['prob_col']
        if index_only:
            col = next((k for k in (f"{disease_key}_index", f"{conf['cn']}_病情指数(%)", col)
                        if k in work), col)
        disease_rows = []
        prev_value = 0.0
        for _, row in work.iterrows():
            cur_value = float(row.get(col, 0.0) or 0.0)
            disease_rows.append({
                'date': row['date'],
                'site_id': site_id,
                'disease_key': disease_key,
                'disease_cn': conf['cn'],
                'prev_target_1_name': f'{disease_key}_incidence',
                'prev_target_2_name': f'{disease_key}_index',
                'prev_target_1_value': round(prev_value, 4),
                'prev_target_2_value': round(prev_value, 4),
                'pred_target_1_name': f'{disease_key}_incidence',
                'pred_target_2_name': f'{disease_key}_index',
                'pred_target_1_value': round(cur_value, 4),
                'pred_target_2_value': round(cur_value, 4),
                'pred_target_1_risk': risk_label_from_value(cur_value),
                'pred_target_2_risk': risk_label_from_value(cur_value),
                'pred_overall_risk': risk_label_from_value(cur_value),
            })
            if index_only:
                disease_rows[-1] = {k: v for k, v in disease_rows[-1].items() if "target_1" not in k}
            prev_value = cur_value
        results_by_disease[disease_key] = disease_rows

    predict_dates = [d for d in work['date'].tolist() if isinstance(d, str)]
    return {
        'site_id': site_id,
        'batch_id': batch_id,
        'model_type': model_type,
        'predict_dates': predict_dates,
        'prediction_run_id': f'ui_{datetime.now().strftime("%Y%m%d%H%M%S")}',
        'results_by_disease': results_by_disease,
    }


def normalize_prediction_result_for_ui(result, site_id, batch_id, model_type):
    """
    统一预测结果格式，确保前端图表可显示
    兼容：
    1) 在线服务返回的标准 dict（含 results_by_disease）
    2) prediction.py 返回的 DataFrame
    3) dict 中携带 records/predictions 列表
    
    参数:
        result: 预测结果（可能是 dict、DataFrame 或其他格式）
        site_id: 站点 ID
        batch_id: 批次 ID
        model_type: 模型类型
    
    返回:
        dict: 统一格式的预测结果
    """
    if isinstance(result, dict) and isinstance(result.get('results_by_disease'), dict):
        return result

    if isinstance(result, pd.DataFrame):
        return build_ui_result_from_dataframe(result, site_id, batch_id, model_type)

    if isinstance(result, dict):
        if isinstance(result.get('predictions'), pd.DataFrame):
            return build_ui_result_from_dataframe(result['predictions'], site_id, batch_id, model_type)

        records = result.get('predictions')
        if records is None:
            records = result.get('records')
        if isinstance(records, list) and records:
            try:
                df = pd.DataFrame(records)
                return build_ui_result_from_dataframe(df, site_id, batch_id, model_type)
            except Exception:
                pass

    raise ValueError('预测结果格式不支持前端展示，请检查返回数据结构。')


def visualize_prediction(figure, canvas, prediction_result, site_id):
    """
    可视化三种病害的预测结果为曲线图 (现代生态农场风 - 浅色模式)
    """
    # 清空图表
    figure.clear()

    # 设置画板外围背景色为浅灰绿 (完美融入 PyQt 主窗口浅色背景)
    figure.patch.set_facecolor('#F4F7F4')

    # 获取三种病害的数据
    results_by_disease = prediction_result.get('results_by_disease', {})

    # [修改] 病害配置 - 针对纯白背景，使用自然、清晰的色彩
    diseases = {
        'blight': {'name': '大斑病', 'color': '#FA8C16'},  # 沉稳的深蓝色
        'gray': {'name': '灰斑病', 'color': '#64748B'},  # 生机盎然的绿色
        'white': {'name': '白斑病', 'color': '#E2E8F0'}  # 温暖的橘黄色
    }

    # 创建子图，设置双y轴
    ax1 = figure.add_subplot(111)
    ax2 = ax1.twinx()

    # 设置坐标系内部背景色 (纯白色，让数据展示更干净)
    ax1.set_facecolor('#FFFFFF')

    # 字体颜色改为深灰/浅灰，适应白底
    ax1.set_title('未来一周病害发病程度与天气预测', fontsize=18, fontweight='bold', color='#333333', pad=45)
    ax1.set_xlabel('日期', fontsize=12, color='#666666')
    ax1.set_ylabel('发病程度', fontsize=12, color='#666666')
    ax2.set_ylabel('平均温度 (°C)', color='#1890FF', fontsize=12)

    draw_disease_levels(ax1)

    max_val = 0
    global_dates = []
    global_x = []
    tooltip_data = []

    # --- 2. 绘制病害曲线 ---
    for disease_key, disease_info in diseases.items():
        disease_data = results_by_disease.get(disease_key, [])
        if disease_data:
            if not global_dates:
                global_dates = [item['date'] for item in disease_data]
                global_x = list(range(len(global_dates)))

            values = [item['pred_target_2_value'] for item in disease_data]

            edge_color = '#94A3B8' if disease_key == 'white' else disease_info['color']

            ax1.plot(global_x, values, marker='o', linestyle='-', color=disease_info['color'],
                     label=disease_info['name'], linewidth=2.5, markersize=7,
                     markerfacecolor='white', markeredgecolor=edge_color, markeredgewidth=2)

            tooltip_data.append({
                'name': disease_info['name'],
                'values': values,
                'color': disease_info['color']
            })

            if values:
                max_val = max(max_val, max(values))

    # --- 3. 绘制天气曲线 ---
    from algorithm.k_weather_data_storage import get_weather_data
    weather_data = get_weather_data(site_id, 7)
    weather_temps = []
    weather_icons = []
    if weather_data and global_x:
        weather_temps = [item['temp'] for item in weather_data]
        weather_icons = [item['icon'] for item in weather_data]

        # [修改] 温度虚线颜色改为标准的 '#1890FF'，点内部填充改为 'white'
        ax2.plot(global_x, weather_temps, marker='s', linestyle='--', color='#1890FF',
                 label='平均温度', linewidth=1.2, markersize=5, markerfacecolor='white',
                 markeredgewidth=1.2)
        ax2.tick_params(axis='y', colors='#1890FF')

        ICON_DIR = pkgutil.get_data_path("algorithm/data/weather")
        WEATHER_ICON_MAP = {
            '☁': 'cloud1.png',
            '☂': 'rain1.png',
            '☀': 'sun.png',
        }
        ICON_ZOOM = 0.1
        _icon_cache = {}

        def _get_icon_image(icon_key):
            if icon_key not in _icon_cache:
                filename = WEATHER_ICON_MAP.get(icon_key)
                if filename:
                    icon_path = ICON_DIR / filename
                    if icon_path.exists():
                        from PIL import Image
                        from matplotlib.offsetbox import OffsetImage
                        img = Image.open(icon_path).convert('RGBA')
                        _icon_cache[icon_key] = OffsetImage(img, zoom=ICON_ZOOM)
                    else:
                        return None
                else:
                    return None
            return _icon_cache[icon_key]

        for i, temp in enumerate(weather_temps):
            # [修改] 天气文字颜色改为 '#1890FF'
            ax2.text(global_x[i], temp + 0.3, f'{temp:.1f}°C',
                     ha='center', va='bottom', fontsize=12, color='#1890FF', zorder=10)

            if i < len(weather_icons):
                from matplotlib.offsetbox import AnnotationBbox
                icon_img = _get_icon_image(weather_icons[i])
                if icon_img is not None:
                    ab = AnnotationBbox(
                        icon_img, xy=(global_x[i], temp + 0.3), xybox=(30, 0),
                        xycoords='data', boxcoords='offset points',
                        frameon=False, zorder=10
                    )
                    ax2.add_artist(ab)

    # --- 4. 设置坐标轴和图例 ---
    if global_x:
        ax1.set_xticks(global_x)
        date_labels = [date[5:] for date in global_dates]
        ax1.set_xticklabels(date_labels, rotation=0, ha='center', fontsize=10)

    max_val = max_val - max_val % 10 + 15 if max_val > 0 else 100
    ax1.set_ylim(0, max(100, max_val))

    if weather_data:
        ax2.set_ylim(min(weather_temps) - 1, max(weather_temps) + 5)

    # 去除上和右边框
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    # [修改] 将底边和左边的坐标轴线改为浅灰色
    ax1.spines['bottom'].set_color('#CCCCCC')
    ax1.spines['left'].set_color('#CCCCCC')
    ax2.spines['bottom'].set_color('#CCCCCC')
    ax2.spines['left'].set_color('#CCCCCC')

    # [修改] 刻度文字颜色改为深灰
    ax1.tick_params(axis='x', colors='#666666')
    ax1.tick_params(axis='y', colors='#666666')

    # [修改] 图例文字颜色改回深灰 '#333333'
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower center',
               bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False,
               fontsize=12, handletextpad=0.5, columnspacing=1.5,
               labelcolor='#333333')

    figure.tight_layout(rect=[0, 0.03, 1, 1])

    # ====== 5. 交互式悬停提示框逻辑 ======
    # [修改] 游标线改为柔和的灰色
    v_line = ax1.axvline(x=0, color='#999999', linestyle=':', alpha=0.8, zorder=5)
    v_line.set_visible(False)

    # [修改] 提示框改为白底深色字，带绿色边框
    annot = ax1.annotate(
        "", xy=(0, 0), xytext=(15, 15),
        textcoords="offset points",
        bbox=dict(boxstyle="round,pad=0.6", fc="#FFFFFF", ec="#4CAF50", lw=1.5, alpha=0.95),
        zorder=100, fontsize=12, color="#333333"
    )
    annot.set_visible(False)

    def hover(event):
        if event.inaxes in (ax1, ax2) and global_x:
            x_idx = int(round(event.xdata))

            if 0 <= x_idx < len(global_x):
                v_line.set_xdata([x_idx, x_idx])
                v_line.set_visible(True)

                date_str = global_dates[x_idx]
                tooltip_text = f""

                for item in tooltip_data:
                    val = item['values'][x_idx]
                    tooltip_text += f"{item['name']}: {val:.4f}% ({risk_label_from_value(val)})\n"

                annot.xy = (x_idx, event.ydata)
                annot.set_text(tooltip_text.strip())
                annot.set_visible(True)

                canvas.draw_idle()
                return

        if annot.get_visible():
            annot.set_visible(False)
            v_line.set_visible(False)
            canvas.draw_idle()

    hover_cid = figure.canvas.mpl_connect("motion_notify_event", hover)
    canvas.draw()

    return hover_cid


def visualize_prediction_with_history(figure, canvas, prediction_result, site_id):
    """
    Visualize recent real survey history and the future prediction on one chart.
    """
    figure.clear()
    figure.patch.set_facecolor('#F4F7F4')

    results_by_disease = prediction_result.get('results_by_disease', {})
    batch_id = prediction_result.get('batch_id')

    diseases = {
        'blight': {'name': '大斑病', 'color': '#FA8C16'},
        'gray': {'name': '灰斑病', 'color': '#64748B'},
        'white': {'name': '白斑病', 'color': '#E2E8F0'},
    }

    prediction_dates = []
    for disease_rows in results_by_disease.values():
        if disease_rows:
            prediction_dates = [_normalize_ui_date(item.get('date')) for item in disease_rows]
            prediction_dates = [date_text for date_text in prediction_dates if date_text]
            break
    history_rows = []
    if batch_id is not None and prediction_dates:
        history_rows = get_recent_observation_context(
            site_id=site_id,
            batch_id=int(batch_id),
            before_date=prediction_dates[0],
            limit=3,
        )

    # The x-axis is a shared timeline: real survey dates first, prediction dates second.
    history_dates = [row['date'] for row in history_rows]
    display_dates = history_dates + [d + '(当前日期)' if i == 0 else d for i, d in enumerate(prediction_dates)]
    global_dates = history_dates + prediction_dates
    global_x = list(range(len(global_dates)))
    prediction_start_idx = len(history_dates)

    ax1 = figure.add_subplot(111)
    ax2 = ax1.twinx()

    ax1.set_facecolor('#FFFFFF')
    ax1.set_title('未来一周病害发病程度与天气预测', fontsize=18, fontweight='bold', color='#333333', pad=38)
    ax1.set_xlabel('日期', fontsize=12, color='#666666')
    ax1.set_ylabel('发病程度', fontsize=12, color='#666666')
    ax2.set_ylabel('平均温度 (°C)', color='#1890FF', fontsize=12)

    draw_disease_levels(ax1)

    max_val = 0
    tooltip_data = {}

    # Historical real survey values use dashed lines; prediction values keep solid lines.
    for disease_key, disease_info in diseases.items():
        prediction_rows = results_by_disease.get(disease_key, [])
        prediction_by_date = {
            _normalize_ui_date(item.get('date')): item.get('pred_target_2_value')
            for item in prediction_rows
        }

        history_values = [row.get(disease_key) for row in history_rows]
        prediction_values = [prediction_by_date.get(date_text) for date_text in prediction_dates]
        all_values = history_values + prediction_values

        edge_color = '#94A3B8' if disease_key == 'white' else disease_info['color']

        history_x = global_x[:prediction_start_idx]
        if history_x:
            # Extend the dashed real-survey segment to the first prediction point
            # so the historical and forecast curves stay visually connected.
            bridge_x = history_x[:]
            bridge_values = history_values[:]
            if prediction_values:
                bridge_x = bridge_x + [global_x[prediction_start_idx]]
                bridge_values = bridge_values + [prediction_values[0]]

            ax1.plot(bridge_x, bridge_values, marker='o', linestyle='--',
                     color=disease_info['color'], linewidth=2.0, markersize=6,
                     markerfacecolor='white', markeredgecolor=edge_color,
                     markeredgewidth=1.8, alpha=0.95)

        prediction_x = global_x[prediction_start_idx:]
        if prediction_x:
            ax1.plot(prediction_x, prediction_values, marker='o', linestyle='-',
                     color=disease_info['color'], label=disease_info['name'],
                     linewidth=2.5, markersize=7, markerfacecolor='white',
                     markeredgecolor=edge_color, markeredgewidth=2)

        tooltip_data[disease_key] = {
            'name': disease_info['name'],
            'values': all_values,
            'color': disease_info['color'],
        }

        numeric_values = [float(v) for v in all_values if v is not None]
        if numeric_values:
            max_val = max(max_val, max(numeric_values))

    if prediction_start_idx > 0 and prediction_start_idx < len(global_x):
        ax1.axvline(x=prediction_start_idx - 0.5, color='#999999',
                    linestyle=':', alpha=0.8, linewidth=1.5, zorder=4)

    weather_by_date = get_weather_data_for_dates(site_id, global_dates)
    weather_points = [weather_by_date.get(date_text) for date_text in global_dates]
    weather_temps = [
        None if item is None or item.get('temp') is None else float(item['temp'])
        for item in weather_points
    ]

    if global_x and any(temp is not None for temp in weather_temps):
        ax2.plot(global_x, weather_temps, marker='s', linestyle='--', color='#1890FF',
                 label='平均温度', linewidth=1.2, markersize=5,
                 markerfacecolor='white', markeredgewidth=1.2)
        ax2.tick_params(axis='y', colors='#1890FF')

        ICON_DIR = pkgutil.get_data_path("algorithm/data/weather")
        WEATHER_ICON_MAP = {
            'cloud': 'cloud1.png',
            'rain': 'rain1.png',
            'sun': 'sun.png',
        }
        ICON_ZOOM = 0.1
        _icon_cache = {}

        def _get_icon_image(icon_key):
            if icon_key not in _icon_cache:
                filename = WEATHER_ICON_MAP.get(icon_key)
                if not filename:
                    return None
                icon_path = ICON_DIR / filename
                if not icon_path.exists():
                    return None
                img = Image.open(icon_path).convert('RGBA')
                _icon_cache[icon_key] = OffsetImage(img, zoom=ICON_ZOOM)
            return _icon_cache[icon_key]

        for i, temp in enumerate(weather_temps):
            if temp is None:
                continue
            ax2.text(global_x[i], temp + 0.3, f'{temp:.1f}°C',
                     ha='center', va='bottom', fontsize=12, color='#1890FF', zorder=10)

            icon_key = weather_points[i].get('icon') if weather_points[i] else None
            icon_img = _get_icon_image(icon_key)
            if icon_img is not None:
                ab = AnnotationBbox(
                    icon_img, xy=(global_x[i], temp + 0.3), xybox=(30, 0),
                    xycoords='data', boxcoords='offset points',
                    frameon=False, zorder=10
                )
                ax2.add_artist(ab)

    if global_x:
        ax1.set_xticks(global_x)
        ax1.set_xticklabels([d[5:] for d in display_dates],
                            rotation=0, ha='center', fontsize=10)

    max_val = max_val - max_val % 10 + 15 if max_val > 0 else 100
    ax1.set_ylim(0, max(100, max_val))

    valid_weather_temps = [temp for temp in weather_temps if temp is not None]
    if valid_weather_temps:
        ax2.set_ylim(min(valid_weather_temps) - 1, max(valid_weather_temps) + 5)

    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    ax1.spines['bottom'].set_color('#CCCCCC')
    ax1.spines['left'].set_color('#CCCCCC')
    ax2.spines['bottom'].set_color('#CCCCCC')
    ax2.spines['left'].set_color('#CCCCCC')

    ax1.tick_params(axis='x', colors='#666666')
    ax1.tick_params(axis='y', colors='#666666')

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower center',
               bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=False,
               fontsize=12, handletextpad=0.5, columnspacing=1.5,
               labelcolor='#333333')

    figure.tight_layout(rect=[0, 0, 0.98, 1.0])

    v_line = ax1.axvline(x=0, color='#999999', linestyle=':', alpha=0.8, zorder=5)
    v_line.set_visible(False)

    annot = ax1.annotate(
        "", xy=(0, 0), xytext=(15, 15),
        textcoords="offset points",
        bbox=dict(boxstyle="round,pad=0.6", fc="#FFFFFF", ec="#4CAF50", lw=1.5, alpha=0.95),
        zorder=100, fontsize=12, color="#333333"
    )
    annot.set_visible(False)

    def hover(event):
        if event.inaxes in (ax1, ax2) and global_x and event.xdata is not None:
            x_idx = int(round(event.xdata))

            if 0 <= x_idx < len(global_x):
                v_line.set_xdata([x_idx, x_idx])
                v_line.set_visible(True)

                tooltip_lines = []
                for item in tooltip_data.values():
                    value = item['values'][x_idx]
                    if value is None:
                        continue
                    tooltip_lines.append(f"{item['name']}: {float(value):.4f}% ({risk_label_from_value(value)})")

                annot.xy = (x_idx, event.ydata)
                annot.set_text("\n".join(tooltip_lines))
                annot.set_visible(bool(tooltip_lines))

                canvas.draw_idle()
                return

        if annot.get_visible():
            annot.set_visible(False)
            v_line.set_visible(False)
            canvas.draw_idle()

    hover_cid = figure.canvas.mpl_connect("motion_notify_event", hover)
    canvas.draw()

    return hover_cid
