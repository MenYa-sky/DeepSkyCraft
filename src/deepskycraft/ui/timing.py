"""Interactive timing for photographic templates."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QRectF, QPointF, Signal, Slot
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QWidget, QDialog, QVBoxLayout, QHBoxLayout, QDoubleSpinBox, QComboBox,
    QLabel, QPushButton, QDialogButtonBox,
)
from scipy.interpolate import PchipInterpolator

from ..motion import PACED_CAMERAS, suggest_duration
from . import theme


class SpeedGraph(QWidget):
    """Nine handles on the time axis. Height denotes a relative speed."""
    changed = Signal()

    def __init__(self, curve, parent=None):
        super().__init__(parent)
        self.values = list(curve or (1.,)*9)
        self.active = 4
        self.setMinimumSize(460, 172)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("速度曲线，左右选择节点，上下调速")
        self.setCursor(Qt.CursorShape.CrossCursor)

    def plot(self):
        return QRectF(38, 14, self.width()-68, self.height()-42)

    @property
    def curve(self):
        return () if min(self.values) == max(self.values) > 0 else tuple(self.values)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(theme.INPUT))
        box = self.plot()

        def point(t, speed):
            return QPointF(box.left()+t*box.width(), box.bottom()-speed*box.height()/3.)

        for i in range(4):
            painter.setPen(QColor(theme.LINE))
            painter.drawLine(point(0, i), point(1, i))
            painter.setPen(QColor(theme.MUTED))
            painter.drawText(QPointF(7, point(0, i).y()+4), f"{i}×")
        for i in range(5):
            painter.drawText(QPointF(point(i/4, 0).x()-13, self.height()-7), f"{25*i}%")
        grid = np.linspace(0., 1., 9)
        curve = PchipInterpolator(grid, self.values)
        path = QPainterPath(point(0., self.values[0]))
        for t in np.linspace(0., 1., 161):
            path.lineTo(point(t, float(curve(t))))
        painter.setPen(QPen(QColor(theme.GOLD), 2))
        painter.drawPath(path)
        for i, v in enumerate(self.values):
            painter.setBrush(QColor(theme.GOLD if i == self.active else theme.PANEL))
            painter.drawEllipse(point(i/8, v), 5., 5.)

    def set_speed(self, value):
        self.values[self.active] = round(min(3., max(0., value)), 2)
        self.changed.emit()
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            box = self.plot()
            self.active = max(0, min(8, round(8*(event.position().x()-box.x())/box.width())))
            self.mouseMoveEvent(event)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton:
            box = self.plot()
            self.set_speed(3*(box.bottom()-event.position().y())/box.height())

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            self.active = max(0, min(8, self.active + (1 if key == Qt.Key.Key_Right else -1)))
            self.update()
            self.changed.emit()
        elif key in (Qt.Key.Key_Down, Qt.Key.Key_Up):
            self.set_speed(self.values[self.active] + (.1 if key == Qt.Key.Key_Up else -.1))
        else:
            super().keyPressEvent(event)


class TimingDialog(QDialog):
    def __init__(self, parent, camera, path=None, stars=None, size=(1920, 1080)):
        super().__init__(parent)
        self.setWindowTitle("镜头时长与速度曲线")
        self.setMinimumWidth(528)
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        row = QHBoxLayout()
        self.duration = QDoubleSpinBox()
        self.duration.setRange(min(.5, camera.duration_sec), max(120., camera.duration_sec))
        self.duration.setDecimals(2)
        self.duration.setSingleStep(.5)
        self.duration.setSuffix(" 秒")
        self.duration.setValue(camera.duration_sec)
        self.duration.setAccessibleName("自定义片长")
        row.addWidget(QLabel("镜头时长"))
        row.addWidget(self.duration)
        self.frames = QLabel()
        row.addWidget(self.frames)
        row.addStretch()
        layout.addLayout(row)
        self.style_choice = QComboBox()
        for title, tag in (("舒缓", "calm"), ("电影感", "film"), ("快速穿越", "fast")):
            self.style_choice.addItem(title, tag)
        self.style_choice.setCurrentIndex(1)
        self.advice = QLabel()
        self.apply_time = QPushButton("采用建议")
        choices = QHBoxLayout()
        for w in (self.style_choice, self.advice, self.apply_time):
            choices.addWidget(w)
        layout.addLayout(choices)
        self.note = QLabel()
        self.note.setObjectName("muted")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        # The graph follows playback time. Projects store control points in
        # forward order so the direction switch always reverses the whole shot.
        self._reverse = camera.reverse_motion and not camera.authored
        self.graph = SpeedGraph(camera.speed_curve[::-1] if self._reverse else camera.speed_curve)
        self.graph.setEnabled(camera.camera_mode in PACED_CAMERAS)
        self.graph.setVisible(self.graph.isEnabled())
        self.legend = QLabel()
        self.reset = QPushButton("恢复原节奏")
        if self.graph.isEnabled():
            layout.addWidget(QLabel("速度曲线    ·    上拖加速，下拖减速，相邻两点设为零可停留"))
            layout.addWidget(self.graph)
            buttons = QHBoxLayout()
            buttons.addWidget(self.legend)
            buttons.addStretch()
            buttons.addWidget(self.reset)
            layout.addLayout(buttons)
        else:
            layout.addWidget(QLabel("该专用镜头使用自身的速度曲线。"))
        controls = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        ok = controls.button(QDialogButtonBox.StandardButton.Ok)
        ok.setText("应用")
        controls.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        controls.accepted.connect(self.accept)
        controls.rejected.connect(self.reject)
        layout.addWidget(controls)

        def edit():
            i = self.graph.active
            self.legend.setText(f"时间 {12.5*i:g}%    ·    相对速度 {self.graph.values[i]:.2f}×"
                                if any(self.graph.values) else "至少保留一个非零速度点")
            ok.setEnabled(any(self.graph.values))

        def reset():
            self.graph.values = [1.]*9
            self.graph.update()
            edit()

        def count():
            n = round(camera.fps*self.duration.value())
            self.frames.setText(f"{n} 帧  ·  {camera.fps} fps")

        self.path = path

        def advise():
            self.apply_time.setEnabled(self.path is not None)
            self.style_choice.setEnabled(self.path is not None)
            if self.path is None:
                self.advice.setText("等待镜头路线")
                self.note.setText("路线计算完成后会自动显示建议。请先在素材页构建场景。")
                return
            width, height = size
            recommendation = suggest_duration(self.path, stars, width/height, height, self.style_choice.currentData())
            self.recommended = recommendation.seconds
            low, high = recommendation.comfort
            self.advice.setText(f"建议 {low:g}–{high:g} 秒")
            self.note.setText(f"按已应用的 {camera.duration_sec:g} 秒路线估算，快速段约 "
                              f"{recommendation.fast_step:.1f} 像素/帧。修改曲线后重新打开可更新建议。")

        self.reset.clicked.connect(reset)
        self._advise = advise
        self.duration.valueChanged.connect(count)
        self.style_choice.currentIndexChanged.connect(advise)
        self.apply_time.clicked.connect(lambda: self.duration.setValue(self.recommended))
        self.graph.changed.connect(edit)
        edit()
        count()
        advise()
        theme.dark_title_bar(self)

    @property
    def template_curve(self) -> tuple[float, ...]:
        curve = self.graph.curve
        return curve[::-1] if self._reverse else curve

    @Slot(object)
    def route_ready(self, path):
        self.path = path
        self._advise()
