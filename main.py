import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['OMP_NUM_THREADS'] = '1'
import sys

# 修复 PyInstaller 打包后 xgboost 找不到 DLL 的问题
# sys.base_prefix 在 frozen 状态下指向临时解压目录，需要指向真实 conda 环境
if getattr(sys, 'frozen', False):
    sys.base_prefix = sys.prefix

import torch
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QLabel, QComboBox, QPushButton,
                             QFileDialog, QMessageBox, QGroupBox, QStackedWidget,
                             QSpacerItem, QGraphicsOpacityEffect)
from PyQt5.QtCore import Qt, QTimer, QPropertyAnimation, QEasingCurve
from PyQt5.QtGui import QPainter, QPainterPath, QPen, QColor, QBrush
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from ui_adapter import adapter
from ui_adapter.data_management.window import DataManagementWindow
from ui_adapter.data_management.site_module import SiteManagementModule
from ui_adapter.data_management.batch_module import BatchManagementModule
from ui_adapter.data_management.staleness_module import DataStalenessModule
from ui_adapter.data_management.prediction_history_module import PredictionHistoryModule
import pyinstaller_utils as pkgutil


def ensure_qt_platform_plugin_path():
    """确保 Qt 平台插件路径可用（Windows 常见问题修复）"""
    if os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH"):
        return
    try:
        import PyQt5
        plugin_path = os.path.join(
            os.path.dirname(PyQt5.__file__), "Qt5", "plugins", "platforms"
        )
        if os.path.isdir(plugin_path):
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = plugin_path
    except Exception:
        pass


# 步骤卡片类
class StepCard(QWidget):
    def __init__(self, number, icon, description, parent=None):
        super().__init__(parent)
        self.setObjectName("StepCard")
        self.setProperty("class", "StepCard")
        self.setFixedSize(360, 240)
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(8)

        # 步骤编号 - 绿色圆形徽章
        number_label = QLabel(str(number), self)
        number_label.setObjectName("StepNumber")
        number_label.setProperty("class", "StepNumber")
        number_label.setAlignment(Qt.AlignCenter)
        number_label.setFixedSize(50, 50)

        # 步骤图标
        icon_label = QLabel(icon, self)
        icon_label.setObjectName("StepIcon")
        icon_label.setProperty("class", "StepIcon")
        icon_label.setAlignment(Qt.AlignCenter)
        icon_label.setFixedHeight(55)

        # 步骤描述
        desc_label = QLabel(description, self)
        desc_label.setObjectName("StepDescription")
        desc_label.setProperty("class", "StepDescription")
        desc_label.setAlignment(Qt.AlignCenter)
        desc_label.setWordWrap(True)
        desc_label.setStyleSheet("font-size: 27px; line-height: 1.4;")

        layout.addWidget(number_label, alignment=Qt.AlignCenter)
        layout.addWidget(icon_label, alignment=Qt.AlignCenter)
        layout.addWidget(desc_label, alignment=Qt.AlignCenter)


# 连接箭头组件
class ArrowWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(60, 40)

    def paintEvent(self, event):
        # 兜底导入，避免运行时出现 QPainter 未定义
        from PyQt5.QtGui import QPainter, QPainterPath, QPen, QColor

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor("#4CAF50"), 3, Qt.SolidLine, Qt.RoundCap))
        painter.setBrush(QColor("#4CAF50"))

        # 绘制箭头：直线 + 箭头头部
        painter.drawLine(10, 20, 45, 20)

        # 箭头三角形
        path = QPainterPath()
        path.moveTo(45, 20)
        path.lineTo(35, 12)
        path.lineTo(35, 28)
        path.closeSubpath()
        painter.drawPath(path)


# 流程步骤组件（包含卡片和箭头）
class StepFlowWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

    def setup_steps(self):
        main_layout = QHBoxLayout(self)
        main_layout.setAlignment(Qt.AlignCenter)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(20, 20, 20, 20)

        steps_data = [
            ("1", "<span style='font-size: 36px;'>📊</span>", "点击左上角【导入Excel数据】\n加载历史危害数据"),
            ("2", "<span style='font-size: 36px;'>🔍</span>", "在下拉框选择对应的\n【预测模型】和【目标区域】"),
            ("3", "<span style='font-size: 36px;'>▶</span>", "点击【开始预测】\n获取未来一周的疾病危害趋势图表"),
        ]

        for i, (num, icon, desc) in enumerate(steps_data):
            card = StepCard(num, icon, desc)
            main_layout.addWidget(card)

            if i < len(steps_data) - 1:
                arrow = ArrowWidget()
                main_layout.addWidget(arrow)

        return main_layout


# 进度条弹窗类
class ProgressDialog(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.Dialog)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedSize(400, 200)
        self.progress_value = 0
        self.status_texts = [
            (0, 30, "正在加载历史数据..."),
            (30, 80, "预测模型正在预测计算中..."),
            (80, 100, "正在生成图表..."),
        ]
        self.current_status = ""
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)
        layout.setContentsMargins(30, 30, 30, 30)
        layout.setSpacing(15)

        # 标题
        self.title_label = QLabel("模型预测中", self)
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setStyleSheet("""
            font-size: 24px;
            font-weight: bold;
            color: #1B5E20;
            background-color: transparent;
        """)

        # 进度条容器
        self.progress_container = QWidget(self)
        self.progress_container.setFixedHeight(30)
        self.progress_container.setStyleSheet("""
            QWidget {
                background-color: #E8F5E9;
                border-radius: 15px;
                border: none;
            }
        """)

        progress_layout = QVBoxLayout(self.progress_container)
        progress_layout.setContentsMargins(3, 3, 3, 3)

        # 进度条
        self.progress_bar = QWidget(self.progress_container)
        self.progress_bar.setFixedHeight(24)
        self.progress_bar.setStyleSheet("""
            QWidget {
                background-color: #52c41a;
                border-radius: 12px;
            }
        """)
        self.progress_bar.setFixedWidth(0)

        progress_layout.addWidget(self.progress_bar)

        # 百分比标签
        self.percent_label = QLabel("0%", self)
        self.percent_label.setAlignment(Qt.AlignCenter)
        self.percent_label.setStyleSheet("""
            font-size: 18px;
            font-weight: bold;
            color: #52c41a;
            background-color: transparent;
        """)

        # 状态提示文字
        self.status_label = QLabel("正在加载历史数据...", self)
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("""
            font-size: 18px;
            color: #666666;
            background-color: transparent;
        """)

        layout.addWidget(self.title_label)
        layout.addWidget(self.progress_container)
        layout.addWidget(self.percent_label)
        layout.addWidget(self.status_label)

    def update_progress(self, value):
        """更新进度条"""
        self.progress_value = min(100, max(0, value))
        self.progress_bar.setFixedWidth(int(self.progress_container.width() * self.progress_value / 100))
        self.percent_label.setText(f"{self.progress_value}%")

        # 更新状态文字
        for start, end, text in self.status_texts:
            if start <= self.progress_value <= end:
                if self.current_status != text:
                    self.current_status = text
                    self.status_label.setText(text)
                break

    def show_with_animation(self):
        """显示并淡入"""
        # 居中显示
        if self.parent():
            parent_rect = self.parent().geometry()
            self.move(
                parent_rect.center().x() - self.width() // 2,
                parent_rect.center().y() - self.height() // 2
            )

        self.opacity_effect = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self.opacity_effect)
        self.opacity_effect.setOpacity(0)

        self.show()

        self.animation = QPropertyAnimation(self.opacity_effect, b"opacity")
        self.animation.setDuration(300)
        self.animation.setStartValue(0)
        self.animation.setEndValue(1)
        self.animation.setEasingCurve(QEasingCurve.InOutQuad)
        self.animation.start()

    def hide_with_animation(self, callback=None):
        """淡出并隐藏"""
        self.animation = QPropertyAnimation(self.opacity_effect, b"opacity")
        self.animation.setDuration(300)
        self.animation.setStartValue(1)
        self.animation.setEndValue(0)
        self.animation.setEasingCurve(QEasingCurve.InOutQuad)
        self.animation.finished.connect(lambda: self._on_fade_out_finished(callback))
        self.animation.start()

    def _on_fade_out_finished(self, callback=None):
        self.close()
        if callback:
            callback()


# 欢迎引导页面类
class WelcomeWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        # 给当前页面设置专属的 ObjectName，这是背景图能生效的关键
        self.setObjectName("myWelcomePage")
        self.init_ui()

    def init_ui(self):
        """初始化引导页面"""
        # 设置布局
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)
        layout.setContentsMargins(50, 50, 50, 50)
        layout.setSpacing(30)

        # 顶部图标和标题
        header_layout = QVBoxLayout()
        header_layout.setAlignment(Qt.AlignCenter)
        header_layout.setSpacing(15)

        title_label = QLabel('欢迎使用玉米病害智能预测软件', self)
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("""
            font-size: 54px;
            font-weight: bold;
            color: #1B5E20; /* 深绿色 */
            letter-spacing: 2px;
        """)
        # 设置 header_layout 的边距：左, 上, 右, 下
        header_layout.setContentsMargins(0, 70, 0, 0)
        header_layout.addWidget(title_label)
        layout.addLayout(header_layout)

        # 操作步骤提示 - 流程步骤组件（带连接箭头）
        step_flow = StepFlowWidget()
        step_flow.setup_steps()

        # 使用响应式自适应布局：左右添加可伸缩空间
        steps_container = QHBoxLayout()
        steps_container.setAlignment(Qt.AlignCenter)
        steps_container.addStretch(1)
        steps_container.addWidget(step_flow)
        steps_container.addStretch(1)

        layout.addLayout(steps_container)

        # 底部版权信息
        footer_label = QLabel('© 2026病害预测软件', self)
        footer_label.setAlignment(Qt.AlignCenter)
        footer_label.setStyleSheet("""
            font-size: 18px;
            color: #000000; /* 适应浅色背景的深灰色 */
            margin-top: 150px;
        """)
        layout.addWidget(footer_label)

        # 2. 拼接图片的绝对路径（兼容打包后路径）
        # 使用 .as_posix() 转换为正斜杠格式，确保 Qt CSS 正确解析
        bg_path = pkgutil.get_data_path('algorithm/data/imgs/background/224.jpg').as_posix()

        # 4. 强制生效背景
        self.setAttribute(Qt.WA_StyledBackground, True)

        # 5. 设置针对白色系背景的 QSS
        self.setStyleSheet(f"""
            #myWelcomePage {{
                border-image: url('{bg_path}');
            }}

            #myWelcomePage QLabel {{
                border-image: none;
                background-color: transparent;
                color: #333333; /* 文字改回深色 */
            }}

            /* 步骤卡片 - 白色玻璃拟物化风格 */
            #myWelcomePage .StepCard {{
                border-image: none;
                background-color: rgba(255, 255, 255, 0.90);
                border: 2px solid #E8F5E9;
                border-radius: 12px;
            }}

            #myWelcomePage .StepCard:hover {{
                border-image: none;
                background-color: rgba(255, 255, 255, 0.98);
                border: 2px solid #4CAF50;
            }}

            /* 步骤数字徽章 - 绿色实心圆形 */
            #myWelcomePage .StepNumber {{
                background-color: #4CAF50;
                color: white;
                border-radius: 18px;
                font-size: 18px;
                font-weight: bold;
            }}

            /* 步骤图标 */
            #myWelcomePage .StepIcon {{
                background-color: transparent;
            }}

            /* 步骤描述文字 */
            #myWelcomePage .StepDescription {{
                color: #333333;
                font-size: 27px;
                background-color: transparent;
            }}
        """)


# 主应用类
class DiseasePredictionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.site_batch_rows = []
        self.init_ui()

    def init_ui(self):
        """初始化用户界面"""
        self.setWindowTitle('玉米病害预测软件')
        # 获取屏幕对象
        screen = QApplication.primaryScreen().geometry()
        # 设置窗口为屏幕宽度的 80%，高度的 80%
        width = int(screen.width() * 0.8)
        height = int(screen.height() * 0.8)
        self.setGeometry(100, 100, width, height)

        # 设置全局样式表 - 现代简约生态风主题 (去除了所有冲突的深色配置)
        self.setStyleSheet("""
            /* 主窗口和全局背景：极浅的生态灰绿 */
            QMainWindow, QWidget {
                background-color: #F4F7F4; 
                color: #2C3E50; 
                font-family: "Microsoft YaHei UI", "PingFang SC", "SimHei", sans-serif;
                font-size: 32px;
            }

            /* 顶部控制面板：纯白卡片 + 细微边框 */
            #controlPanel {
                background-color: #FFFFFF;
                border-radius: 8px;
                padding: 16px;
                border: 1px solid #E2E8F0;
            }

            /* 下拉框样式：干净的白底灰边 */
            QComboBox {
                background-color: #FFFFFF;
                border: 1px solid #CBD5E1;
                border-radius: 6px;
                padding: 10px 20px;
                color: #334155;
                font-size: 33px;
            }
            QComboBox:hover, QComboBox:focus {
                border-color: #4CAF50; /* 悬浮时显示自然绿 */
            }
            QComboBox::drop-down { border: none; width: 30px; }
            QComboBox::down-arrow {
                image: none;
                border-left: 5px solid transparent;
                border-right: 5px solid transparent;
                border-top: 6px solid #4CAF50;
                margin-right: 8px;
            }
            QComboBox QAbstractItemView {
                background-color: #FFFFFF;
                border: 1px solid #4CAF50;
                selection-background-color: #E8F5E9;
                selection-color: #1B5E20;
            }

            /* 普通按钮：白底绿字 */
            QPushButton {
                background-color: #FFFFFF;
                border: 1px solid #4CAF50;
                border-radius: 6px;
                padding: 8px 16px;
                color: #4CAF50;
                font-weight: bold;
                min-width: 100px;
            }
            QPushButton:hover {
                background-color: #E8F5E9; /* 浅绿悬浮背景 */
            }

            /* 返回首页按钮：白底绿字 */
            QPushButton#backBtn {
                background-color: #FFFFFF;
                border: 1px solid #4CAF50;
                border-radius: 6px;
                padding: 8px 16px;
                color: #4CAF50;
                font-weight: bold;
            }
            QPushButton#backBtn:hover {
                background-color: #E8F5E9;
            }

            /* 标签样式 */
            QLabel {
                background-color: transparent;
                color: #334155;
                font-weight: bold;
            }

            /* 弹出框和文件对话框 */
            QMessageBox, QFileDialog {
                background-color: #F4F7F4;
            }
            QMessageBox QLabel {
                color: #2C3E50;
            }
        """)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(16)

        # 顶部功能区 - 卡片化设计（两行布局）
        control_panel = QWidget()
        control_panel.setObjectName("controlPanel")
        control_panel.setMinimumHeight(120)
        top_layout = QVBoxLayout(control_panel)
        top_layout.setContentsMargins(10, 10, 10, 10)
        top_layout.setSpacing(16)

        # 第一行：导入Excel | 数据管理 | 预测模型（平均分布，两端有元素）
        row1 = QHBoxLayout()
        row1.setSpacing(40)
        row1.setContentsMargins(5, 5, 5, 5)

        # 返回首页按钮（隐藏但保留位置）
        self.back_btn = QPushButton('🔙 返回')
        self.back_btn.setObjectName("backBtn")
        self.back_btn.clicked.connect(self.go_home)
        self.back_btn.setVisible(False)
        self.back_btn.setStyleSheet("font-size:33px;")
        row1.addWidget(self.back_btn)

        # Excel导入按钮
        self.import_btn = QPushButton('📊 导入病害调查数据(Excel格式)')
        self.import_btn.setStyleSheet("font-size:33px;")
        self.import_btn.setObjectName("importBtn")
        self.import_btn.clicked.connect(self.import_excel)
        row1.addWidget(self.import_btn)

        # 数据管理按钮
        self.data_mgmt_btn = QPushButton('🗂️ 数据管理')
        self.data_mgmt_btn.setStyleSheet("font-size:33px;")

        self.data_mgmt_btn.setObjectName("dataMgmtBtn")
        self.data_mgmt_btn.clicked.connect(self.open_data_management)
        row1.addWidget(self.data_mgmt_btn)

        # 模型选择
        model_layout = QHBoxLayout()
        model_layout.setSpacing(8)
        model_label = QLabel('预测模型:')
        model_label.setStyleSheet("font-weight:bold;font-size:33px;")
        self.model_combo = QComboBox()
        self.model_combo.setStyleSheet("font-size:33px;")
        self.model_combo.addItems(['XGBoost', 'LSTM', 'LSTM-XGBoost 融合模型'])
        model_layout.addWidget(model_label)
        model_layout.addWidget(self.model_combo)
        row1.addLayout(model_layout)

        top_layout.addLayout(row1)

        # 第二行：目标区域(站点+批次下拉) | 开始预测（两端对齐，无空白）
        row2 = QHBoxLayout()
        row2.setSpacing(40)
        row2.setContentsMargins(5, 5, 5, 5)

        # 区域选择
        area_layout = QHBoxLayout()
        area_layout.setSpacing(8)
        area_label = QLabel('目标区域:')
        area_label.setStyleSheet("font-weight:bold;font-size:33px;")
        self.area_combo = QComboBox()
        self.area_combo.setStyleSheet("font-size:33px;")
        self.batch_combo = QComboBox()
        self.batch_combo.setStyleSheet("font-size:33px;")

        # 初始化区域选项
        self.update_area_options()

        # 区域选择联动
        self.area_combo.currentIndexChanged.connect(self.update_batch_options)

        area_layout.addWidget(area_label)
        area_layout.addWidget(self.area_combo)
        area_layout.addWidget(self.batch_combo)
        row2.addLayout(area_layout)

        # 预测按钮
        self.predict_btn = QPushButton('▶ 开始预测')
        self.predict_btn.setStyleSheet("font-size:33px;")
        self.predict_btn.setObjectName("predictBtn")
        self.predict_btn.clicked.connect(self.start_prediction)
        row2.addWidget(self.predict_btn)

        top_layout.addLayout(row2)

        main_layout.addWidget(control_panel)

        # 创建堆叠窗口用于管理引导页和图表
        self.stacked_widget = QStackedWidget()

        # 创建欢迎引导页
        self.welcome_widget = WelcomeWidget()

        # 创建图表容器
        self.chart_widget = QWidget()
        chart_layout = QVBoxLayout(self.chart_widget)
        # [新增这一行] 消除 PyQt 布局自带的四周空白边距
        chart_layout.setContentsMargins(0, 0, 0, 0)

        # 图表区域
        self.figure = plt.figure(figsize=(10, 6))
        self.canvas = FigureCanvas(self.figure)
        chart_layout.addWidget(self.canvas)

        # 添加到堆叠窗口
        self.stacked_widget.addWidget(self.welcome_widget)  # 索引 0
        self.stacked_widget.addWidget(self.chart_widget)  # 索引 1

        # 默认显示欢迎页
        self.stacked_widget.setCurrentIndex(0)
        self.stacked_widget.currentChanged.connect(self.on_page_changed)

        main_layout.addWidget(self.stacked_widget)

    def go_home(self):
        """返回首页"""
        self.stacked_widget.setCurrentIndex(0)

    def on_page_changed(self, index):
        """页面切换时控制返回按钮的显示"""
        self.back_btn.setVisible(index != 0)

    def update_area_options(self):
        """更新区域选项（改为从 adapter 读取真实 site + batch）"""
        self.site_batch_rows = adapter.list_site_batch_pairs()

        # 一级下拉框显示 site_name
        site_names = sorted(list({row["site_name"] for row in self.site_batch_rows}))

        self.area_combo.blockSignals(True)
        self.area_combo.clear()
        self.area_combo.addItems(site_names)
        self.area_combo.blockSignals(False)

        self.update_batch_options()

    def update_batch_options(self):
        """根据选中的点位更新批次选项"""
        selected_site_name = self.area_combo.currentText()

        matched_rows = [
            row for row in self.site_batch_rows
            if row["site_name"] == selected_site_name
        ]

        self.batch_combo.clear()

        for row in matched_rows:
            # 下拉框显示 batch_name，但把真正的 site_id / batch_id 挂在 itemData 上
            self.batch_combo.addItem(
                row["batch_name"],
                {
                    "site_id": row["site_id"],
                    "site_name": row["site_name"],
                    "batch_id": row["batch_id"],
                    "batch_name": row["batch_name"],
                }
            )

    def open_data_management(self):
        window = DataManagementWindow(self)
        window.register_module(SiteManagementModule())
        window.register_module(BatchManagementModule())
        window.register_module(DataStalenessModule())
        window.register_module(PredictionHistoryModule())
        window.data_updated.connect(self.update_area_options)
        window.exec_()

    def import_excel(self):
        """弹出选择对话框：下载模板或直接导入"""
        from PyQt5.QtWidgets import QDialog, QVBoxLayout, QLabel, QPushButton, QHBoxLayout

        dialog = QDialog(self)
        dialog.setWindowTitle('导入Excel数据')
        dialog.setMinimumWidth(400)
        dialog.setStyleSheet("""
            QDialog {
                background-color: #F4F7F4;
            }
            QLabel#titleLabel {
                font-size: 18px;
                font-weight: bold;
                color: #1B5E20;
            }
            QPushButton {
                background-color: #FFFFFF;
                border: 1px solid #4CAF50;
                border-radius: 6px;
                padding: 10px 20px;
                color: #4CAF50;
                font-weight: bold;
                font-size: 18px;
                min-width: 140px;
            }
            QPushButton:hover {
                background-color: #E8F5E9;
            }
            QPushButton#cancelBtn {
                border-color: #CBD5E1;
                color: #64748B;
            }
            QPushButton#cancelBtn:hover {
                background-color: #F1F5F9;
            }
        """)

        layout = QVBoxLayout(dialog)
        layout.setSpacing(20)

        title = QLabel('请选择操作')
        title.setObjectName("titleLabel")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        desc = QLabel('您可以下载标准 Excel 模板后再填充数据，\n也可以直接导入已有的数据文件。')
        desc.setAlignment(Qt.AlignCenter)
        desc.setStyleSheet("font-size: 18px; color: #334155;")
        layout.addWidget(desc)

        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(12)

        download_btn = QPushButton('📥 下载Excel模板')
        import_btn = QPushButton('📤 直接导入数据')
        cancel_btn = QPushButton('取消')
        cancel_btn.setObjectName("cancelBtn")

        btn_layout.addWidget(download_btn)
        btn_layout.addWidget(import_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)

        def on_download():
            dialog.accept()
            # 兼容打包后路径的模板文件
            template_path = pkgutil.get_data_path('algorithm/data/调查数据表--模板.xlsx')
            save_path, _ = QFileDialog.getSaveFileName(
                self,
                '保存Excel模板',
                '调查数据表--模板.xlsx',
                'Excel文件 (*.xlsx)'
            )
            if not save_path:
                return
            try:
                import shutil
                shutil.copy(template_path, save_path)
                QMessageBox.information(self, '下载成功', 'Excel 模板已保存到指定位置！')
            except Exception as e:
                QMessageBox.critical(self, '下载失败', f'模板保存失败：\n{str(e)}')

        def on_import():
            dialog.accept()
            file_path, _ = QFileDialog.getOpenFileName(
                self,
                '选择真实调查Excel文件',
                'algorithm/data',
                'Excel文件 (*.xlsx *.xls)'
            )
            if not file_path:
                return
            try:
                adapter.import_observation(file_path)
                QMessageBox.information(self, '导入成功', '真实调查数据导入成功！')
                self.update_area_options()
            except Exception as e:
                QMessageBox.critical(self, '导入失败', f'真实调查数据导入失败：\n{str(e)}')

        download_btn.clicked.connect(on_download)
        import_btn.clicked.connect(on_import)
        cancel_btn.clicked.connect(dialog.reject)

        dialog.exec_()

    def start_prediction(self):
        """开始预测（接入真实算法）"""
        selected_data = self.batch_combo.currentData()

        if not selected_data:
            QMessageBox.warning(self, '警告', '请选择目标批次！')
            return

        site_id = selected_data["site_id"]
        batch_id = selected_data["batch_id"]
        model_type = self.model_combo.currentText()

        # 创建进度条弹窗
        self.progress_dialog = ProgressDialog(self)
        self.progress_dialog.show_with_animation()

        # 保存参数
        self._pending_prediction = {
            "site_id": site_id,
            "batch_id": batch_id,
            "model_type": model_type,
        }

        # 启动进度条模拟
        self._progress_timer = QTimer(self)
        self._progress_timer.timeout.connect(lambda: self._update_progress_step())
        self._progress_timer.start(10)  # 每10ms更新一次，约1秒完成

        self._progress_step = 0
        self._progress_target = 95  # 进度条先到95%

    def _update_progress_step(self):
        """逐步更新进度条"""
        self._progress_step += 1
        # 使用缓动曲线让进度增长更自然
        progress = int(self._progress_target * (1 - (1 - self._progress_step / 100) ** 3))
        self.progress_dialog.update_progress(progress)

        if self._progress_step >= 100:
            self._progress_timer.stop()
            # 进度到达目标后，短暂停留然后执行真实预测
            QTimer.singleShot(1, self._execute_real_prediction)

    def _execute_real_prediction(self):
        """执行真实预测逻辑"""
        site_id = self._pending_prediction["site_id"]
        batch_id = self._pending_prediction["batch_id"]
        model_type = self._pending_prediction["model_type"]

        try:
            result = adapter.run_prediction(site_id, batch_id, model_type=model_type)

            # 统一结果结构，兼容不同预测引擎返回格式
            from ui_adapter.adapter import normalize_prediction_result_for_ui
            result = normalize_prediction_result_for_ui(
                result=result,
                site_id=site_id,
                batch_id=batch_id,
                model_type=model_type,
            )

            print("===== 预测结果 =====")
            print(f"model_type={model_type}")
            print(result)

            # 进度条到100%
            self.progress_dialog.update_progress(100)

            # 保存预测结果和site_id到实例变量
            self.prediction_result = result
            self.current_site_id = site_id

            # 保存点位和批次名称到预测记录中
            selected_data = self.batch_combo.currentData()
            self._pending_prediction["site_name"] = selected_data.get("site_name", "")
            self._pending_prediction["batch_name"] = selected_data.get("batch_name", "")

            # 短暂停留后切换页面
            QTimer.singleShot(1, self._on_prediction_complete)

        except Exception as e:
            import traceback
            traceback.print_exc()

            self.progress_dialog.hide_with_animation()

            message = str(e)
            if isinstance(e, OSError) and "c10.dll" in message:
                message = (
                    "PyTorch DLL 加载失败（c10.dll）。\n"
                    "请确认安装的是与当前 Python/系统匹配的 PyTorch 版本，"
                    "并确保已安装 VC++ 运行库。"
                )
            elif isinstance(e, ValueError) and "未来预报日表" in message:
                message = f"{message}\n请先执行 forecast 入库。"

            QMessageBox.critical(
                self,
                '错误',
                f"预测失败：\n{message}"
            )

    def _on_prediction_complete(self):
        """预测完成，隐藏进度条并切换页面"""
        def _do_switch():
            self.stacked_widget.setCurrentIndex(1)
            self.update_visualization()
            # 更新完图表后再保存预测历史
            self._save_prediction_history(
                self.prediction_result,
                self.current_site_id,
                self._pending_prediction["batch_id"],
                self._pending_prediction["model_type"]
            )

        self.progress_dialog.hide_with_animation(_do_switch)

    def update_visualization(self):
        """更新可视化图表，显示三种病害的预测结果"""
        if not hasattr(self, 'prediction_result'):
            return

        # 调用 adapter 中的可视化方法
        from ui_adapter.adapter import visualize_prediction_with_history

        # 确保不会重复绑定事件
        if hasattr(self, 'hover_cid'):
            self.figure.canvas.mpl_disconnect(self.hover_cid)

        # 调用可视化函数
        self.hover_cid = visualize_prediction_with_history(
            figure=self.figure,
            canvas=self.canvas,
            prediction_result=self.prediction_result,
            site_id=self.current_site_id
        )

    def _save_prediction_history(self, result, site_id, batch_id, model_type):
        """保存预测历史记录"""
        try:
            from ui_adapter.prediction_history_db import (
                figure_to_bytes, save_prediction_history
            )
            # 获取点位和批次名称（从下拉框数据中获取）
            site_name = self._pending_prediction.get("site_name", "")
            batch_name = self._pending_prediction.get("batch_name", "")

            # 将图表转换为字节数据
            chart_bytes = figure_to_bytes(self.figure)

            # 保存到数据库
            save_prediction_history(
                site_id=site_id,
                batch_id=batch_id,
                site_name=site_name,
                batch_name=batch_name,
                model_type=model_type,
                chart_image_bytes=chart_bytes
            )
            print(f"[预测历史] 已保存记录：{site_name} - {batch_name}")
        except Exception as e:
            # 保存失败不应该影响预测流程，只打印日志
            import traceback
            print(f"[预测历史] 保存失败：{e}")
            traceback.print_exc()


if __name__ == '__main__':
    ensure_qt_platform_plugin_path()
    app = QApplication(sys.argv)
    window = DiseasePredictionApp()
    window.show()
    sys.exit(app.exec_())
