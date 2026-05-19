# -*- coding: utf-8 -*-
"""
图表查看器弹窗
用于显示预测图表大图，支持保存图片
"""
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel,
                              QPushButton, QGraphicsScene, QGraphicsView,
                              QGraphicsPixmapItem, QFileDialog, QMessageBox,
                              QSizePolicy)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap, QImage


class ChartViewerDialog(QDialog):
    def __init__(self, image_bytes: bytes, title: str = "预测图表", parent=None):
        super().__init__(parent)
        self.image_bytes = image_bytes
        self.setWindowTitle(title)
        self.setMinimumSize(900, 650)
        self._chart_item = None
        self._init_ui()

    def _init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(8)

        info_layout = QHBoxLayout()
        info_layout.addStretch()
        self.info_label = QLabel(self.windowTitle())
        self.info_label.setStyleSheet("color: #334155; font-size: 18px;")
        info_layout.addWidget(self.info_label)
        info_layout.addStretch()
        main_layout.addLayout(info_layout)

        self.graphics_view = QGraphicsView()
        self.graphics_view.setAlignment(Qt.AlignCenter)
        self.graphics_view.setBackgroundBrush(Qt.white)
        self.graphics_view.setStyleSheet("border: 1px solid #E2E8F0; border-radius: 6px;")
        self.graphics_view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        scene = QGraphicsScene()
        qimage = QImage.fromData(self.image_bytes)
        if not qimage.isNull():
            pixmap = QPixmap.fromImage(qimage)
            item = QGraphicsPixmapItem(pixmap)
            scene.addItem(item)
            self.graphics_view.setScene(scene)
            self.graphics_view.fitInView(item, Qt.KeepAspectRatio)
            self._chart_item = item

        main_layout.addWidget(self.graphics_view, 1)

        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        save_btn = QPushButton("保存图片")
        save_btn.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                padding: 8px 20px;
                border-radius: 6px;
                font-size: 18px;
            }
            QPushButton:hover {
                background-color: #388E3C;
            }
        """)
        save_btn.clicked.connect(self._on_save)
        btn_layout.addWidget(save_btn)

        close_btn = QPushButton("关闭")
        close_btn.setStyleSheet("""
            QPushButton {
                background-color: #FFFFFF;
                border: 1px solid #CBD5E1;
                color: #334155;
                padding: 8px 20px;
                border-radius: 6px;
                font-size: 18px;
            }
            QPushButton:hover {
                background-color: #F1F5F9;
            }
        """)
        close_btn.clicked.connect(self.accept)
        btn_layout.addWidget(close_btn)

        main_layout.addLayout(btn_layout)

        self.setStyleSheet("""
            QDialog {
                background-color: #F4F7F4;
            }
        """)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._chart_item is not None and self.graphics_view.scene():
            self.graphics_view.fitInView(self._chart_item, Qt.KeepAspectRatio)

    def _on_save(self):
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "保存预测图表",
            "prediction_chart.png",
            "PNG图片 (*.png);;JPEG图片 (*.jpg)"
        )
        if not save_path:
            return
        try:
            with open(save_path, 'wb') as f:
                f.write(self.image_bytes)
            QMessageBox.information(self, "保存成功", "图片已保存到：\n" + save_path)
        except Exception as e:
            QMessageBox.warning(self, "保存失败", "保存图片时出错：\n" + str(e))