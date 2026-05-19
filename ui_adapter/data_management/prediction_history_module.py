# -*- coding: utf-8 -*-
"""
预测历史模块
显示预测历史记录，包括点位名称、批次名称、预测时间、预测图表
"""
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTableWidget,
    QTableWidgetItem, QPushButton, QHeaderView,
    QMessageBox, QLabel, QGraphicsScene, QGraphicsView,
    QGraphicsPixmapItem
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap, QImage
import sqlite3
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import pyinstaller_utils as pkgutil
from .base import ManagementModule
from .dialogs.chart_viewer_dialog import ChartViewerDialog

DB_PATH = pkgutil.get_db_path()


class PredictionHistoryModule(ManagementModule):
    MODULE_NAME = "预测历史"
    MODULE_ID = "prediction_history"

    COLUMNS = ["点位名称", "批次名称", "模型类型", "预测时间", "操作"]

    def __init__(self, parent=None):
        super().__init__(parent)
        self._all_rows = []
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(8)

        # 工具栏
        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)

        self.info_label = QLabel("显示所有预测记录")
        self.info_label.setStyleSheet("color: #64748B; font-size: 14px;")
        toolbar.addWidget(self.info_label)

        toolbar.addStretch()

        refresh_btn = QPushButton("🔄 刷新")
        refresh_btn.setStyleSheet("""
            QPushButton {
                background-color: #FFFFFF;
                border: 1px solid #4CAF50;
                padding: 6px 12px;
                border-radius: 4px;
                color: #4CAF50;
            }
            QPushButton:hover {
                background-color: #E8F5E9;
            }
        """)
        refresh_btn.clicked.connect(self.refresh)
        toolbar.addWidget(refresh_btn)

        layout.addLayout(toolbar)

        # 表格
        self.table = QTableWidget()
        self.table.setColumnCount(len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setStyleSheet("""
            QTableWidget {
                background-color: white;
                border: 1px solid #E2E8F0;
                border-radius: 6px;
            }
            QTableWidget::item {
                padding: 4px;
            }
            QHeaderView::section {
                background-color: #F1F5F9;
                font-weight: bold;
                color: #334155;
            }
        """)

        # 设置列宽
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.table.setColumnWidth(4, 180)

        layout.addWidget(self.table)

    def refresh(self):
        self._load_data()

    def _load_data(self):
        from ui_adapter.prediction_history_db import (
            ensure_table_exists, get_prediction_history
        )
        ensure_table_exists()
        self._all_rows = get_prediction_history(limit=200)
        self._display_rows(self._all_rows)

    def _display_rows(self, rows):
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            self.table.setItem(i, 0, QTableWidgetItem(row["site_name"] or ""))
            self.table.setItem(i, 1, QTableWidgetItem(row["batch_name"] or ""))
            self.table.setItem(i, 2, QTableWidgetItem(row["model_type"] or ""))
            self.table.setItem(i, 3, QTableWidgetItem(row["predict_time"] or ""))

            # 操作按钮
            btn_widget = QWidget()
            btn_layout = QHBoxLayout(btn_widget)
            btn_layout.setContentsMargins(4, 2, 4, 2)
            btn_layout.setSpacing(8)
            btn_layout.setAlignment(Qt.AlignCenter)

            # 查看图片按钮
            view_btn = QPushButton("查看图表")
            view_btn.setMinimumWidth(60)
            view_btn.setStyleSheet("""
                QPushButton {
                    padding: 4px 8px;
                    font-size: 14px;
                    border: 1px solid #4CAF50;
                    border-radius: 4px;
                    background-color: white;
                    color: #4CAF50;
                }
                QPushButton:hover {
                    background-color: #E8F5E9;
                }
            """)
            view_btn.clicked.connect(lambda _, r=row: self._on_view_chart(r))
            btn_layout.addWidget(view_btn)

            # 删除按钮
            del_btn = QPushButton("删除")
            del_btn.setMinimumWidth(45)
            del_btn.setStyleSheet("""
                QPushButton {
                    padding: 4px 8px;
                    font-size: 14px;
                    border: 1px solid #EF4444;
                    border-radius: 4px;
                    background-color: white;
                    color: #EF4444;
                }
                QPushButton:hover {
                    background-color: #FEF2F2;
                }
            """)
            del_btn.clicked.connect(lambda _, r=row: self._on_delete(r))
            btn_layout.addWidget(del_btn)

            self.table.setCellWidget(i, 4, btn_widget)
            self.table.setRowHeight(i, 40)

    def _on_view_chart(self, row):
        """查看图表大图"""
        from ui_adapter.prediction_history_db import get_history_chart_image
        history_id = row["history_id"]
        image_bytes = get_history_chart_image(history_id)
        if image_bytes is None:
            QMessageBox.warning(self, "提示", "未找到该记录的图表图片")
            return

        title = f"{row['site_name']} - {row['batch_name']} ({row['predict_time']})"
        dlg = ChartViewerDialog(image_bytes, title, self)
        dlg.exec_()

    def _on_delete(self, row):
        """删除历史记录"""
        reply = QMessageBox.question(
            self, "确认删除",
            f"确定要删除该预测记录吗？\n"
            f"点位：{row['site_name']}\n"
            f"批次：{row['batch_name']}\n"
            f"时间：{row['predict_time']}",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            from ui_adapter.prediction_history_db import delete_prediction_history
            try:
                delete_prediction_history(row["history_id"])
                QMessageBox.information(self, "删除成功", "预测记录已删除")
                self.refresh()
            except Exception as e:
                QMessageBox.warning(self, "删除失败", f"删除记录时出错：\n{str(e)}")