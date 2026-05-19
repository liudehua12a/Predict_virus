# -*- coding: utf-8 -*-
"""
预测历史管理模块
负责保存预测图表到数据库，以及读取历史记录
"""
import sqlite3
import io
from datetime import datetime
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pyinstaller_utils as pkgutil

DB_PATH = pkgutil.get_db_path()


def ensure_table_exists():
    """确保预测历史表存在"""
    conn = sqlite3.connect(str(DB_PATH))
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            history_id INTEGER PRIMARY KEY AUTOINCREMENT,
            site_id INTEGER NOT NULL,
            batch_id INTEGER NOT NULL,
            site_name TEXT NOT NULL,
            batch_name TEXT NOT NULL,
            model_type TEXT NOT NULL,
            predict_time TEXT NOT NULL,
            chart_image BLOB,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_prediction_history_time
        ON prediction_history(predict_time DESC);
    """)
    conn.close()


def save_prediction_history(site_id: int, batch_id: int, site_name: str,
                           batch_name: str, model_type: str, chart_image_bytes: bytes):
    """
    保存预测历史记录

    参数:
        site_id: 点位ID
        batch_id: 批次ID
        site_name: 点位名称
        batch_name: 批次名称
        model_type: 模型类型
        chart_image_bytes: 图表图片的字节数据

    返回:
        int: 新记录的history_id
    """
    ensure_table_exists()
    conn = sqlite3.connect(str(DB_PATH))
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    predict_time = now  # 预测时间就是当前时间
    cursor = conn.execute("""
        INSERT INTO prediction_history
            (site_id, batch_id, site_name, batch_name, model_type, predict_time, chart_image, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (site_id, batch_id, site_name, batch_name, model_type, predict_time, chart_image_bytes, now))
    conn.commit()
    history_id = cursor.lastrowid
    conn.close()
    return history_id


def get_prediction_history(limit: int = 100):
    """
    获取预测历史记录列表

    参数:
        limit: 返回记录数量限制

    返回:
        list: 历史记录列表，每条记录是 dict
    """
    ensure_table_exists()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        SELECT history_id, site_id, batch_id, site_name, batch_name,
               model_type, predict_time, created_at
        FROM prediction_history
        ORDER BY predict_time DESC
        LIMIT ?
    """, (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_history_chart_image(history_id: int):
    """
    获取指定历史记录的图表图片

    参数:
        history_id: 历史记录ID

    返回:
        bytes: 图片字节数据，如果不存在返回 None
    """
    ensure_table_exists()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    row = conn.execute("""
        SELECT chart_image FROM prediction_history WHERE history_id = ?
    """, (history_id,)).fetchone()
    conn.close()
    if row and row['chart_image']:
        return row['chart_image']
    return None


def delete_prediction_history(history_id: int):
    """
    删除指定的历史记录

    参数:
        history_id: 历史记录ID
    """
    ensure_table_exists()
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("DELETE FROM prediction_history WHERE history_id = ?", (history_id,))
    conn.commit()
    conn.close()


def figure_to_bytes(figure) -> bytes:
    """
    将 matplotlib Figure 对象转换为字节数据

    参数:
        figure: matplotlib Figure 对象

    返回:
        bytes: PNG 格式的图片字节数据
    """
    buf = io.BytesIO()
    figure.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    return buf.read()