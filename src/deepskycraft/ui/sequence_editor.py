"""A non-destructive shot list with preview, transitions, and a separate output."""
from dataclasses import replace
from pathlib import Path
from threading import Event
from time import monotonic

from PySide6.QtCore import Qt, QTimer, QSignalBlocker, Slot
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QWidget, QDialog, QHBoxLayout, QVBoxLayout, QLabel, QListWidget, QPushButton, QComboBox,
    QDoubleSpinBox, QFileDialog, QSlider, QProgressBar, QMessageBox,
)

from .. import sequence as seq
from ..hardware import preview_cache_mib
from ..project_io import load_project
from . import theme


def save_sequence(parent, studio):
    default = studio.sequence_path or studio._output_dir / "镜头编排.dscut"
    file, _ = QFileDialog.getSaveFileName(parent, "保存编排", str(default), "编排 (*.dscut)")
    if not file:
        return None
    dest = Path(file).with_suffix(".dscut")
    if dest != Path(file) and dest.exists():
        raise ValueError("同名编排文件已存在，请另选文件名")
    studio.sequence_path = seq.save_cut(dest, studio.sequence_shots)
    studio.saved_sequence = tuple(studio.sequence_shots)
    return studio.sequence_path


def _preview_plan(items, infos, size, fps, budget):
    length = seq.layout(items, infos, fps)[2]/fps
    edge = min(512, max(size))
    target = min(24, fps)
    if any(item.transition in seq.FLOW_TRANSITIONS for item in items[1:]):
        # For motion comparisons prefer an integral playback rate. Reduce
        # only the preview texture size before resorting to frame skipping.
        count = seq.layout(items, infos, target)[2]
        while edge > 320:
            w, h = seq.p._preview_dimensions(*size, edge)
            if count*3*w*h <= budget:
                return (w, h), target, length
            edge = max(320, edge - 16)
    w, h = seq.p._preview_dimensions(*size, edge)
    rate = min(target, budget/(3*w*h*length))
    if rate < 1. or seq.layout(items, infos, rate)[2]*3*w*h > budget*1.02:
        raise ValueError("编排超过预览内存预算，请缩短编排或直接导出")
    return (w, h), rate, length


class SequenceEditor(QDialog):
    def __init__(self, workbench, job_type):
        super().__init__(workbench)
        self.studio = workbench
        self.job_type = job_type
        self.job = None
        self._video_info = {}
        self.frames = []
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.shots = workbench.sequence_shots
        self.setWindowTitle("镜头编排")
        self.setMinimumSize(860, 480)
        self.resize(960, 560)
        root = QVBoxLayout(self)
        self.panel = QWidget()
        root.addWidget(self.panel)
        content = QHBoxLayout(self.panel)
        left, right = QVBoxLayout(), QVBoxLayout()
        content.addLayout(left, 2)
        content.addLayout(right, 3)

        def row(layout, actions):
            line = QHBoxLayout()
            buttons = []
            for name, callback in actions:
                button = QPushButton(name)
                button.clicked.connect(callback)
                line.addWidget(button)
                buttons.append(button)
            layout.addLayout(line)
            return buttons

        _, self.save_button = row(left, [("打开编排", self.open_cut), ("保存编排", self.save)])
        self.entries = QListWidget()
        self.entries.setAccessibleName("镜头顺序")
        self.entries.currentRowChanged.connect(self.selected)
        left.addWidget(self.entries)
        current, _ = row(left, [("加入当前镜头", self.append_current), ("添加工程或 MP4", self.add_files)])
        current.setEnabled(workbench.sample_path is not None)
        self.up, self.down, self.remove = row(left, [
            ("上移", lambda: self.move_shot(-1)), ("下移", lambda: self.move_shot(1)),
            ("移出列表", self.remove_shot)])
        left.addWidget(QLabel("进入选中镜头时的转场"))
        form = QHBoxLayout()
        self.transition = QComboBox()
        self.transition.setToolTip("连续运镜叠化会让相邻的单程模板在交接时保持移动。"
                                   "亮度匹配叠化还会拉近交接速度，并在交接前后逐渐过渡明暗。"
                                   "已导出的视频、自由机位和循环镜头保留原速度。")
        for key, name in seq.TRANSITIONS.items():
            self.transition.addItem(name, key)
        self.seconds = QDoubleSpinBox()
        self.seconds.setRange(.1, 3.)
        self.seconds.setSingleStep(.1)
        self.seconds.setSuffix(" 秒")
        self.transition.currentIndexChanged.connect(self.changed)
        self.seconds.valueChanged.connect(self.changed)
        form.addWidget(self.transition)
        form.addWidget(self.seconds)
        left.addLayout(form)
        self.canvas = QLabel()
        self.canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas.setStyleSheet("background:#08090a; color:#b9bdc4; border-radius:6px;")
        self.canvas.setMinimumSize(420, 238)
        right.addWidget(self.canvas, 1)
        self.seek = QSlider(Qt.Orientation.Horizontal)
        self.seek.sliderPressed.connect(self.pause)
        self.seek.valueChanged.connect(self.display)
        right.addWidget(self.seek)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        right.addWidget(self.summary)
        hint = QLabel("明暗差异大时可选亮度匹配叠化。导出沿用工作台画幅、帧率与编码器，异形画面留边。转场最多占相邻较短镜头的一半。"
                      "仅处理画面，MP4 不保留音频。编排请单独保存。")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        right.addWidget(hint)
        self.play, self.export = row(right, [("预览编排", self.preview), ("导出完整 MP4", self.render)])
        self.export.setObjectName("primary")
        self.progress = QProgressBar()
        self.progress.hide()
        root.addWidget(self.progress)
        self.status = QLabel("关闭此窗口会保留列表。退出工作台前，请保存编排。")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.cancel = QPushButton("取消任务")
        self.cancel.hide()
        self.cancel.clicked.connect(self.stop_job)
        root.addWidget(self.cancel)
        self.refresh(0)
        theme.dark_title_bar(self)

    def pause(self):
        self.timer.stop()
        self.play.setText("继续播放" if self.frames else "预览编排")

    def refresh(self, idx):
        self.frames = []
        self.pause()
        self.save_button.setEnabled(bool(self.shots))
        self._update_title()
        self.canvas.setText("点击预览编排" if self.shots else "加入当前镜头，或添加工程和 MP4")
        self.seek.setRange(0, 0)
        self.seek.setEnabled(False)
        with QSignalBlocker(self.entries):
            self.entries.clear()
            for i, shot in enumerate(self.shots):
                if isinstance(shot.source, Path):
                    label = shot.name
                else:
                    mode = shot.source.camera_config.camera_mode
                    combo = self.studio.camera_mode
                    label = f"{shot.name}  ·  {combo.itemText(combo.findData(mode)) or mode}"
                effect = seq.TRANSITIONS[shot.transition] if i else "片头"
                self.entries.addItem(f"{i+1:02}    {label}     /     {effect}")
            self.entries.setCurrentRow(min(idx, len(self.shots)-1))
        self.selected()
        pending = {shot.source: shot for shot in self.shots
                   if isinstance(shot.source, Path) and shot.source not in self._video_info}
        if pending:
            self.summary.setText("正在读取视频信息…")
            self.play.setEnabled(False)
            self.export.setEnabled(False)

            def probe(progress):
                result = {}
                for path, shot in pending.items():
                    progress(len(result), len(pending), f"正在读取 {path.name}")
                    result[path] = seq.source_info(shot)
                return result

            self._start_job(probe, Event(), self._probed, probing=True)
        else:
            self._layout_info()

    def _update_title(self):
        path = self.studio.sequence_path
        name = path.name if path else "镜头编排"
        dirty = self.shots and tuple(self.shots) != self.studio.saved_sequence
        self.setWindowTitle(name + (" · 未保存" if dirty else ""))

    @Slot(object)
    def _probed(self, result):
        self._job_has_outcome = True
        self._video_info.update(result)
        self._layout_info()
        self.status.setText("视频信息已就绪")

    def _layout_info(self):
        camera = self.studio._camera_config()
        self.fps = camera.fps
        self.size = seq.resolve_output_dimensions(self.studio._input_aspect, camera.aspect_preset,
                                                  camera.output_width)
        try:
            self.infos = [self._video_info[shot.source] if isinstance(shot.source, Path)
                          else seq.source_info(shot) for shot in self.shots]
            for i, info in enumerate(self.infos):
                shot = self.shots[i]
                tip = str(shot.source if isinstance(shot.source, Path) else shot.source.scene_config.sample_path)
                self.entries.item(i).setToolTip(f"{info.frames/info.fps:g} 秒 · {tip}")
            total = seq.layout(self.shots, self.infos, self.fps)[2] if self.shots else 0
            codec = "NVENC" if camera.encoder == "h264_nvenc" else "软件编码"
            self.summary.setText(f"{len(self.shots)} 个镜头  ·  {total/self.fps:.2f} 秒  ·  "
                                 f"{self.size[0]} × {self.size[1]}  ·  {self.fps} fps  ·  {codec}")
        except (OSError, ValueError) as exc:
            total = 0
            self.summary.setText(str(exc))
        self.export.setEnabled(bool(total))
        self.play.setEnabled(bool(total))

    def selected(self):
        i = self.entries.currentRow()
        self.up.setEnabled(i > 0)
        self.down.setEnabled(0 <= i < len(self.shots)-1)
        self.remove.setEnabled(i >= 0)
        self.transition.setEnabled(i > 0)
        self.seconds.setEnabled(i > 0 and self.shots[i].transition != "cut")
        if i >= 0:
            with QSignalBlocker(self.transition), QSignalBlocker(self.seconds):
                self.transition.setCurrentIndex(self.transition.findData(self.shots[i].transition))
                self.seconds.setValue(self.shots[i].seconds)

    def changed(self):
        i = self.entries.currentRow()
        if i > 0:
            self.shots[i] = replace(self.shots[i], transition=self.transition.currentData(),
                                    seconds=self.seconds.value())
            self.refresh(i)

    def move_shot(self, step):
        i = self.entries.currentRow()
        if i >= 0 and 0 <= i+step < len(self.shots):
            self.shots.insert(i+step, self.shots.pop(i))
            self.refresh(i+step)

    def remove_shot(self):
        i = self.entries.currentRow()
        if i >= 0:
            self.shots.pop(i)
            self.refresh(i)

    def append_current(self):
        state = self.studio._project_state()
        if state is None:
            self.status.setText("请先在工作台载入照片")
            return
        self.shots.append(seq.Shot(state))
        self.refresh(len(self.shots)-1)

    def add_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "选择镜头", str(self.studio._output_dir),
                                                "镜头 (*.dscraft *.ds3d.json *.mp4)")
        if files:
            try:
                items = [seq.Shot(Path(f) if f.lower().endswith(".mp4") else load_project(f)) for f in files]
                for item in items:
                    if isinstance(item.source, Path):
                        self._video_info.pop(item.source, None)
                self.shots.extend(items)
                self.refresh(len(self.shots)-1)
            except (OSError, ValueError) as exc:
                self.status.setText(str(exc))

    def open_cut(self):
        file, _ = QFileDialog.getOpenFileName(self, "打开编排", str(self.studio._output_dir), "编排 (*.dscut)")
        if file:
            try:
                loaded = seq.load_cut(file)
                if self.shots and tuple(self.shots) != self.studio.saved_sequence:
                    if QMessageBox.question(self, "打开编排", "当前编排尚未保存。要用打开的列表替换它吗？",
                                            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                            QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                        return
                self.shots[:] = loaded
                self._video_info.clear()
                self.studio.sequence_path = Path(file)
                self.studio.saved_sequence = tuple(loaded)
                self.refresh(0)
                self.status.setText(f"已打开 {file}")
            except (OSError, ValueError) as exc:
                self.status.setText(str(exc))

    def save(self):
        try:
            if dest := save_sequence(self, self.studio):
                self._update_title()
                self.status.setText(f"已保存 {dest}")
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))

    def render(self):
        file, _ = QFileDialog.getSaveFileName(self, "另存完整视频", str(self.studio._output_dir/"组合镜头.mp4"),
                                              "视频 (*.mp4)")
        if file:
            self.start(Path(file))

    def preview(self):
        if not self.frames:
            self.start(None)
        elif self.timer.isActive():
            self.pause()
        else:
            start = self.seek.value() if self.seek.value() < len(self.frames)-1 else 0
            self.start_time = monotonic()-start/self.rate
            self.timer.start(max(1, round(500/self.rate)))
            self.play.setText("暂停")
            self.tick()

    def display(self, i):
        if self.frames:
            frame = self.frames[i]
            h, w = frame.shape[:2]
            image = QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_RGB888)
            size = self.canvas.size()
            pixmap = QPixmap.fromImage(image).scaled(size, Qt.AspectRatioMode.KeepAspectRatio,
                                                       Qt.TransformationMode.SmoothTransformation)
            self.canvas.setPixmap(pixmap)

    def tick(self):
        idx = int((monotonic()-self.start_time)*self.rate)
        self.seek.setValue(min(len(self.frames)-1, idx))
        if idx >= len(self.frames):
            self.pause()
            self.play.setText("重新播放")

    def start(self, target):
        self.pause()
        cancel = Event()
        items = tuple(self.shots)
        infos = tuple(self.infos)
        current = (self.studio._built_cfg, self.studio.scene) if self.studio._scene_ready() else None
        size, fps = self.size, self.fps
        encoder = self.studio.encoder.currentData()
        budget = preview_cache_mib(self.studio._hardware_profile)*1024**2

        def job(progress):
            if target is not None:
                return seq.export_cut(items, target, size, fps, encoder=encoder, progress=progress,
                                      current=current, cancel=cancel)
            (w, h), rate, length = _preview_plan(items, infos, size, fps, budget)
            frames = list(seq.sequence_frames(items, infos, (w,h), rate, preview=True,
                                              progress=progress, cancel=cancel, current=current))
            return frames, len(frames)/length

        self._start_job(job, cancel, self.ready, publishing=target is not None)

    def _start_job(self, job, cancel, receive, *, publishing=False, probing=False):
        self._probing = probing
        self.panel.setEnabled(False)
        self.cancel.show()
        self.progress.show()
        self.progress.setRange(0, 0)
        self.status.setText("正在准备镜头")
        self._job_has_outcome = False
        # Export checks cancellation before publishing, so a returned report is final.
        self.job = self.job_type(job, cancel, finish_cleanup=True,
                                 check_cancel_on_return=not publishing)
        self.job.progress.connect(self.report)
        self.job.error.connect(self.failed)
        self.job.result.connect(receive)
        self.job.finished.connect(self.finished_job)
        self.job.start()

    @Slot(int, int, str)
    def report(self, done, total, title):
        self.status.setText(title)
        self.progress.setRange(0, total)
        self.progress.setValue(done)

    @Slot(str)
    def failed(self, message):
        self._job_has_outcome = True
        if self._probing:
            self.summary.setText("请移出无法读取的素材，或重新添加文件。")
        self.status.setText(message)

    @Slot(object)
    def ready(self, result):
        self._job_has_outcome = True
        if isinstance(result, dict):
            self.status.setText(f"已导出 {result['frames']} 帧 · {result['path']}")
        else:
            self.frames, self.rate = result
            self.seek.setRange(0, len(self.frames)-1)
            self.seek.setEnabled(True)
            self.seek.setValue(0)
            self.display(0)
            self.status.setText(f"预览已就绪 · {self.rate:.1f} 帧/秒")
            self.preview()

    @Slot()
    def finished_job(self):
        if self.job.cancel.is_set() and not self._job_has_outcome:
            self.status.setText("已取消")
            if self._probing:
                self.summary.setText("读取已取消。重新打开编排或修改列表可重试。")
        self.panel.setEnabled(True)
        self.progress.hide()
        self.cancel.hide()
        self.job = None

    def stop_job(self):
        if self.job and not self._job_has_outcome:
            self.job.cancel.set()
            self.status.setText("正在结束当前帧…")

    def reject(self):
        if self.job is not None:
            self.stop_job()
            return
        self.pause()
        super().reject()

    def closeEvent(self, event):
        if self.job is not None:
            self.stop_job()
            event.ignore()
            return
        super().closeEvent(event)
