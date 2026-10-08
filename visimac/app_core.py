import sys
import os
import time
import logging
import multiprocessing
import glob
import cv2
import math
import random
import shutil
import yaml
import re
import ctypes
import threading
import numpy as np
import torch
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QLineEdit, QSpinBox, QDoubleSpinBox,
    QComboBox, QPushButton, QFileDialog, QTextEdit, QTabWidget,
    QGroupBox, QProgressBar, QMessageBox, QGraphicsView, QGraphicsScene,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,
    QFormLayout, QListWidget, QGraphicsItem, QDialog, QDialogButtonBox,
    QGraphicsPolygonItem, QCheckBox, QScrollArea
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QPointF, QRectF
from PyQt6.QtGui import (
    QFont, QImage, QPixmap, QIcon, QPainter, QPolygonF, QPen, QColor, QBrush,
    QShortcut, QKeySequence
)

# Optional Ultralytics import fallback to preserve non-YOLO functions
try:
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False

CLASS_COLORS = ["#00FF00", "#FF0000", "#0000FF", "#FFFF00", "#FF00FF", "#00FFFF", "#FFA500", "#800080", "#FFC0CB", "#008000"]
ANSI_ESCAPE = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])|\x1b\[[0-9;]*[a-zA-Z]|\[\d+m|\[\d+;\d+m|\[0m')

def get_stylesheet(is_dark=True):
    if is_dark:
        bg, panel, inp, tab_inact = "#121214", "#1A1A1E", "#222226", "#18181C"
        txt, txt_mute, border = "#ECECEE", "#8E8E93", "#2D2D32"
        btn, btn_hov, cvs, acc, acc_hov = "#222226", "#2D2D32", "#0A0A0C", "#6366F1", "#4F46E5"
    else:
        bg, panel, inp, tab_inact = "#FAFAFA", "#FFFFFF", "#F1F1F4", "#E5E5EA"
        txt, txt_mute, border = "#1C1C1E", "#6C6C70", "#D1D1D6"
        btn, btn_hov, cvs, acc, acc_hov = "#E5E5EA", "#D1D1D6", "#F2F2F7", "#4F46E5", "#4338CA"

    return f"""
    QMainWindow, QDialog, QMessageBox {{ background-color: {bg}; }}
    QWidget {{ color: {txt}; font-family: 'Segoe UI', Arial, sans-serif; font-size: 12px; }}
    QLabel {{ background: transparent; }}
    QScrollArea {{ background-color: {panel}; border: 1px solid {border}; border-radius: 6px; }}
    QScrollArea > QWidget > QWidget {{ background-color: {panel}; color: {txt}; }}
    QTabWidget::pane {{ border: 1px solid {border}; background-color: {panel}; border-radius: 6px; top: -1px; }}
    QTabBar::tab {{ background-color: {tab_inact}; color: {txt_mute}; padding: 8px 18px; font-weight: bold; border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 2px; border: 1px solid {border}; border-bottom: none; }}
    QTabBar::tab:selected {{ background-color: {panel}; color: {acc}; border-bottom: 3px solid {acc}; }}
    QGroupBox {{ font-weight: bold; border: 1px solid {border}; border-radius: 6px; margin-top: 10px; padding-top: 10px; background-color: {panel}; }}
    QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; padding: 0 6px; color: {txt}; }}
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ border: 1px solid {border}; border-radius: 4px; padding: 5px 8px; background-color: {inp}; color: {txt}; selection-background-color: {acc}; }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border: 1px solid {acc}; background-color: {panel}; }}
    QComboBox QAbstractItemView {{ background-color: {panel}; color: {txt}; selection-background-color: {acc}; border: 1px solid {border}; }}
    QPushButton {{ background-color: {btn}; color: {txt}; font-weight: bold; border-radius: 4px; padding: 6px 12px; border: 1px solid {border}; }}
    QPushButton:hover {{ background-color: {btn_hov}; border-color: {acc}; }}
    QPushButton:disabled {{ background-color: {tab_inact}; color: {txt_mute}; border-color: {border}; }}
    QPushButton#primaryBtn {{ background-color: {acc}; color: #FFFFFF; font-size: 13px; padding: 9px 16px; border: none; }}
    QPushButton#primaryBtn:hover {{ background-color: {acc_hov}; }}
    QPushButton#dangerBtn {{ background-color: #D3112E; color: #FFFFFF; font-size: 12px; border: none; }}
    QPushButton#dangerBtn:hover {{ background-color: #A30D25; }}
    QTextEdit {{ background-color: {cvs}; color: #00FF66; font-family: 'Consolas', monospace; border: 1px solid {border}; border-radius: 6px; padding: 8px; }}
    QProgressBar {{ border: 1px solid {border}; border-radius: 4px; text-align: center; background-color: {inp}; font-weight: bold; color: {txt}; }}
    QProgressBar::chunk {{ background-color: {acc}; border-radius: 3px; }}
    QGraphicsView {{ background-color: {cvs}; border: 1px solid {border}; border-radius: 6px; }}
    QTableWidget, QListWidget {{ border: 1px solid {border}; background-color: {panel}; color: {txt}; border-radius: 4px; gridline-color: {border}; }}
    QHeaderView::section {{ background-color: {inp}; color: {txt}; padding: 4px; border: none; border-right: 1px solid {border}; border-bottom: 1px solid {border}; font-weight: bold; }}
    QTableWidget::item:selected, QListWidget::item:selected {{ background-color: {acc}; color: #FFFFFF; }}
    """

def create_info_label(text, tooltip_text):
    cont = QWidget(); lay = QHBoxLayout(cont); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(4)
    tl = QLabel(text); il = QLabel("ⓘ")
    il.setStyleSheet("color: #6366F1; font-weight: bold; font-size: 11px;")
    il.setToolTip(tooltip_text)
    lay.addWidget(tl); lay.addWidget(il); lay.addStretch(); return cont

class ThemeToggle(QCheckBox):
    def __init__(self, parent=None):
        super().__init__(parent); self.setCursor(Qt.CursorShape.PointingHandCursor); self.setFixedSize(56, 26); self.setToolTip("Toggle Mode")
    def paintEvent(self, event):
        p = QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing); is_dark = self.isChecked()
        p.setPen(Qt.PenStyle.NoPen); p.setBrush(QColor("#222226") if is_dark else QColor("#D1D1D6"))
        p.drawRoundedRect(0, 0, self.width(), self.height(), 13, 13)
        p.setBrush(QColor("#FFFFFF")); p.drawEllipse(self.width() - 22 if is_dark else 4, 3, 20, 20)
        f = p.font(); f.setPointSize(9); p.setFont(f); p.setPen(QColor("#FFD700") if is_dark else QColor("#FFA500"))
        p.drawText(self.rect().adjusted(6, 0, -6, 0), Qt.AlignmentFlag.AlignLeft if is_dark else Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, "🌙" if is_dark else "☀️")

class HelpDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("VisiMac Studio - User Guide")
        self.setMinimumSize(750, 600)
        layout = QVBoxLayout(self)
        
        title = QLabel("VisiMac Studio - User Guide")
        title.setFont(QFont("Segoe UI", 16, QFont.Weight.Bold))
        title.setStyleSheet("color: #6366F1;")
        
        creator = QLabel("Created By: laxminagln")
        creator.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        creator.setStyleSheet("color: #8E8E93;")
        
        layout.addWidget(title)
        layout.addWidget(creator)
        layout.addSpacing(10)
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        
        docs = """
        <b>📌 1. Image Resizer + Compressor</b><br>
        • <b>Width / Height / DPI:</b> Rescale your images perfectly using accurate dimensional metrics.<br>
        • <b>Max File Size Constraint:</b> Automatically compress to hit a target KB size without losing excessive quality.<br>
        • <b>Queue System:</b> Add individual files or entire subfolders recursively for batch processing.<br><br>

        <b>📌 2. Image Splitter</b><br>
        • <b>Grid Layout:</b> Choose how to chop up the image (e.g., 2x2, 1x4).<br>
        • <b>Tile Generation:</b> Divides extremely large, high-resolution images into smaller, manageable tiles for detailed AI training.<br><br>

        <b>📌 3. Synthetic Data Enricher</b><br>
        • <b>Transform Tools:</b> Manually crop, warp (perspective), and rotate images directly from the interactive preview canvas.<br>
        • <b>Augmentation Ranges:</b> Dial in Brightness, Contrast, Rotation, Lighting (Gamma), and Warp variations using Min/Max sliders.<br>
        • <b>Batch Generator:</b> Set 'Variants per Source' to generate multiple augmented duplicates per image automatically.<br><br>

        <b>📌 4. Image Annotator</b><br>
        • <b>Labeling Tools:</b> Draw Polygons, Rectangles, Circles, and Pentagons to annotate specific objects on the frame.<br>
        • <b>AI Auto-Labeling:</b> Load a pre-trained YOLO .pt model and assign a confidence threshold to automatically label frames with a single click.<br>
        • <b>Export & Split:</b> Split the newly annotated dataset into balanced Train/Val/Test directories, auto-generating a valid YOLO <code>data.yaml</code>.<br><br>

        <b>📌 5. YOLO Configuration & AutoML</b><br>
        • <b>Hyperparameters:</b> Tweak learning rates, batch size, optimizer type, and total epochs before starting training.<br>
        • <b>AutoML Search:</b> Run a genetic algorithm sequence to dynamically discover the perfect training configurations for your specific dataset.<br><br>

        <b>📌 6. Training Analytics & Live Logs</b><br>
        • <b>Console Output:</b> Watch the underlying YOLO training stream in real time.<br>
        • <b>Performance Graphs:</b> Review F1, Precision-Recall, and Confusion Matrix plots once training completes to verify model accuracy.<br><br>

        <b>📌 7. Inference & Model Export</b><br>
        • <b>Predictions:</b> Test your newly trained model weights against a folder of unseen images.<br>
        • <b>Export:</b> Convert the .pt model to edge-deployable formats like ONNX, TensorRT, OpenVINO, or CoreML.
        """
        
        doc_label = QLabel(docs)
        doc_label.setWordWrap(True)
        doc_label.setTextFormat(Qt.TextFormat.RichText)
        content_layout.addWidget(doc_label)
        
        scroll.setWidget(content)
        layout.addWidget(scroll)
        
        btn_close = QPushButton("Close Guide")
        btn_close.clicked.connect(self.accept)
        layout.addWidget(btn_close, alignment=Qt.AlignmentFlag.AlignRight)


class StreamToSignal:
    def __init__(self, signal): self.signal = signal
    def write(self, text):
        if text and (c := ANSI_ESCAPE.sub('', text).replace("\r", "")):
            try: self.signal.emit(c)
            except Exception: pass
    def flush(self): pass
    def isatty(self): return True

class QtHandler(logging.Handler):
    def __init__(self, signal): super().__init__(); self.signal = signal
    def emit(self, record): self.signal.emit(self.format(record) + '\n')

class ZoomableView(QGraphicsView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = QGraphicsScene(self); self.setScene(self.scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing); self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag); self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse); self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self._is_panning = False
    def set_interaction_mode(self, mode):
        if mode == "Select/Move": self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag); self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
        else: self.setDragMode(QGraphicsView.DragMode.NoDrag); self.viewport().setCursor(Qt.CursorShape.CrossCursor)
    def set_image(self, pixmap):
        self.scene.clear(); self.pixmap_item = self.scene.addPixmap(pixmap)
        self.setSceneRect(QRectF(pixmap.rect())); self.fitInView(self.pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)
    def wheelEvent(self, event):
        if self.scene.items():
            z = 1.15 if event.angleDelta().y() > 0 else 1/1.15
            self.scale(z, z)
        else: super().wheelEvent(event)
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self._is_panning = True; self._pan_start_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor); event.accept()
        else: super().mousePressEvent(event)
    def mouseMoveEvent(self, event):
        if self._is_panning:
            delta = event.position() - self._pan_start_pos
            self.horizontalScrollBar().setValue(int(self.horizontalScrollBar().value() - delta.x()))
            self.verticalScrollBar().setValue(int(self.verticalScrollBar().value() - delta.y()))
            self._pan_start_pos = event.position(); event.accept()
        else: super().mouseMoveEvent(event)
    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self._is_panning = False; self.setCursor(Qt.CursorShape.ArrowCursor); event.accept()
        else: super().mouseReleaseEvent(event)

class InteractiveCanvas(QGraphicsScene):
    polygon_completed = pyqtSignal(QPolygonF)
    point_clicked = pyqtSignal(QPointF)
    def __init__(self, parent=None):
        super().__init__(parent)
        self.draw_mode = "Select/Move"; self.current_polygon = []; self.drawing = False; self.temp_poly_item = None; self.start_pos = None
    def set_draw_mode(self, mode): self.draw_mode = mode; self.reset_drawing()
    def mousePressEvent(self, event):
        if self.draw_mode in ("Crop", "Warp"):
            if event.button() == Qt.MouseButton.LeftButton: self.point_clicked.emit(event.scenePos()); event.accept()
            return
        if self.draw_mode == "Select/Move": return super().mousePressEvent(event)
        if event.button() == Qt.MouseButton.LeftButton:
            for item in self.items(event.scenePos()):
                if isinstance(item, QGraphicsPolygonItem) and item != self.temp_poly_item: return super().mousePressEvent(event)
            if self.draw_mode == "Polygon": self.drawing = True; self.current_polygon.append(event.scenePos()); self.update_preview()
            else: self.drawing = True; self.start_pos = event.scenePos()
            event.accept()
        elif event.button() == Qt.MouseButton.RightButton and self.drawing and self.draw_mode == "Polygon":
            if len(self.current_polygon) > 2: self.polygon_completed.emit(QPolygonF(self.current_polygon))
            self.reset_drawing(); event.accept()
        else: super().mousePressEvent(event)
    def mouseMoveEvent(self, event):
        if self.draw_mode in ("Crop", "Warp", "Select/Move"): return super().mouseMoveEvent(event)
        if self.drawing and self.draw_mode != "Polygon" and self.start_pos: self.current_polygon = self.calculate_shape(self.start_pos, event.scenePos()); self.update_preview(); event.accept()
        else: super().mouseMoveEvent(event)
    def mouseReleaseEvent(self, event):
        if self.draw_mode in ("Crop", "Warp", "Select/Move"): return super().mouseReleaseEvent(event)
        if event.button() == Qt.MouseButton.LeftButton and self.draw_mode != "Polygon":
            if self.drawing and self.start_pos:
                pts = self.calculate_shape(self.start_pos, event.scenePos())
                if len(pts) > 2: self.polygon_completed.emit(QPolygonF(pts))
                self.reset_drawing(); event.accept()
        else: super().mouseReleaseEvent(event)
    def calculate_shape(self, start, end):
        pts = []
        if self.draw_mode == "Rectangle": pts = [start, QPointF(end.x(), start.y()), end, QPointF(start.x(), end.y())]
        elif self.draw_mode in ("Circle", "Pentagon"):
            rx, ry = end.x() - start.x(), end.y() - start.y()
            if (radius := math.sqrt(rx*rx + ry*ry)) > 1:
                sides = 32 if self.draw_mode == "Circle" else 5
                for i in range(sides): angle = -math.pi/2 + (i*2*math.pi/sides); pts.append(QPointF(start.x() + radius*math.cos(angle), start.y() + radius*math.sin(angle)))
        return pts
    def update_preview(self):
        if self.temp_poly_item: self.removeItem(self.temp_poly_item)
        if self.current_polygon: self.temp_poly_item = QGraphicsPolygonItem(QPolygonF(self.current_polygon)); self.temp_poly_item.setPen(QPen(QColor("#6366F1"), 2, Qt.PenStyle.DashLine)); self.addItem(self.temp_poly_item)
    def reset_drawing(self):
        if self.temp_poly_item: self.removeItem(self.temp_poly_item); self.temp_poly_item = None
        self.current_polygon = []; self.drawing = False; self.start_pos = None

class LabelDialog(QDialog):
    def __init__(self, existing_classes, last_label="", parent=None):
        super().__init__(parent); self.setWindowTitle("Assign Target Class"); self.setFixedSize(300, 120)
        lay = QVBoxLayout(self); lay.addWidget(QLabel("Select existing label or type new:"))
        self.combo = QComboBox(); self.combo.setEditable(True); self.combo.addItems(existing_classes)
        if last_label in existing_classes: self.combo.setCurrentText(last_label)
        lay.addWidget(self.combo)
        btn_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btn_box.accepted.connect(self.accept); btn_box.rejected.connect(self.reject); lay.addWidget(btn_box)
    def get_label(self): return self.combo.currentText().strip()

class SplitConfigDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent); self.setWindowTitle("Dataset Train/Val/Test Splitter"); self.setFixedSize(320, 220)
        lay = QVBoxLayout(self); form = QFormLayout()
        self.ts, self.vs, self.tes = QSpinBox(), QSpinBox(), QSpinBox()
        for b, v in [(self.ts, 70), (self.vs, 20), (self.tes, 10)]: b.setRange(0, 100); b.setValue(v)
        self.fc = QComboBox(); self.fc.addItems(["Detection (Bounding Boxes)", "Segmentation (Polygons)"])
        form.addRow("Train %:", self.ts); form.addRow("Val %:", self.vs); form.addRow("Test %:", self.tes); form.addRow("Format:", self.fc)
        lay.addLayout(form)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.validate); bb.rejected.connect(self.reject); lay.addWidget(bb)
    def validate(self):
        if sum([self.ts.value(), self.vs.value(), self.tes.value()]) != 100: QMessageBox.warning(self, "Invalid", "Must total 100%.")
        else: self.accept()
    def get_ratios(self): return self.ts.value()/100.0, self.vs.value()/100.0, self.tes.value()/100.0
    def get_format(self): return "Detection" if "Detection" in self.fc.currentText() else "Segmentation"

# --- WORKER THREADS ---
class YoloTrainerThread(QThread):
    log_signal, progress_signal, finished_signal, stopped_signal, error_signal = pyqtSignal(str), pyqtSignal(int, str, str), pyqtSignal(object), pyqtSignal(), pyqtSignal(str)
    def __init__(self, params): super().__init__(); self.params = params; self.is_stopped = False
    def stop(self): self.is_stopped = True
    def run(self):
        if not HAS_YOLO: return self.error_signal.emit("Ultralytics library is not installed.")
        o_out, o_err = sys.stdout, sys.stderr; sys.stdout = sys.stderr = StreamToSignal(self.log_signal)
        qt_h = QtHandler(self.log_signal); qt_h.setFormatter(logging.Formatter("%(message)s")); LOGGER.addHandler(qt_h); st = time.time()
        def ote(trainer):
            if self.is_stopped: trainer.stop = True
        def ofe(trainer):
            if self.is_stopped: trainer.stop = True
            e, te = trainer.epoch + 1, trainer.epochs; p = int((e / te) * 100)
            eta = (te - e) * ((time.time() - st) / max(1, e))
            self.progress_signal.emit(p, f"Epoch {e}/{te} ({p}%) | ETA: {time.strftime('%H:%M:%S', time.gmtime(eta))}", "")
        try:
            kw = self.params.copy(); mp = kw.pop('model_path', None); kw['data'] = kw.pop('data_yaml', None)
            model = YOLO(mp); model.add_callback("on_train_batch_end", ote); model.add_callback("on_fit_epoch_end", ofe)
            kw['exist_ok'] = True; kw['verbose'] = True
            res = model.train(**kw)
            if self.is_stopped: return self.stopped_signal.emit()
            sd = str(res.save_dir); self.progress_signal.emit(100, "Evaluating Validation Metrics...", "")
            metrics = YOLO(os.path.join(sd, "weights", "best.pt")).val(data=self.params['data_yaml'], imgsz=self.params['imgsz'], device=self.params['device'])
            self.finished_signal.emit({"metrics": metrics, "save_dir": sd})
        except Exception as e: self.error_signal.emit(str(e))
        finally: LOGGER.removeHandler(qt_h); sys.stdout, sys.stderr = o_out, o_err

class YoloTunerThread(QThread):
    log_signal, finished_signal, error_signal = pyqtSignal(str), pyqtSignal(dict), pyqtSignal(str)
    def __init__(self, params): super().__init__(); self.params = params
    def run(self):
        if not HAS_YOLO: return self.error_signal.emit("Ultralytics library is not installed.")
        o_out, o_err = sys.stdout, sys.stderr; sys.stdout = sys.stderr = StreamToSignal(self.log_signal)
        qt_h = QtHandler(self.log_signal); qt_h.setFormatter(logging.Formatter("%(message)s")); LOGGER.addHandler(qt_h)
        try:
            YOLO(self.params['model_path']).tune(data=self.params['data_yaml'], epochs=min(10, self.params['epochs']), iterations=5, optimizer=self.params.get('optimizer', 'auto'), project=self.params['project'], name=self.params['name'], plots=False, save=False, exist_ok=True)
            files = glob.glob(os.path.join(self.params['project'], '**', 'best_hyperparameters.yaml'), recursive=True)
            if files:
                with open(max(files, key=os.path.getctime), 'r') as f: self.finished_signal.emit(yaml.safe_load(f))
            else: self.error_signal.emit("AutoML tuning failed to generate hyperparameter manifest.")
        except Exception as e: self.error_signal.emit(str(e))
        finally: LOGGER.removeHandler(qt_h); sys.stdout, sys.stderr = o_out, o_err

class ExportThread(QThread):
    finished_signal, error_signal = pyqtSignal(str), pyqtSignal(str)
    def __init__(self, model_path, format_str, export_dir): super().__init__(); self.mp, self.fs, self.ed = model_path, format_str, export_dir
    def run(self):
        if not HAS_YOLO: return self.error_signal.emit("Ultralytics library is not installed.")
        try:
            ep = YOLO(self.mp).export(format=self.fs); os.makedirs(self.ed, exist_ok=True); fd = os.path.join(self.ed, os.path.basename(ep))
            if os.path.abspath(ep) != os.path.abspath(fd):
                if os.path.exists(fd): shutil.rmtree(fd) if os.path.isdir(fd) else os.remove(fd)
                shutil.move(ep, fd)
            self.finished_signal.emit(str(fd))
        except Exception as e: self.error_signal.emit(str(e))

# --- MAIN APPLICATION WORKSTATION ---
class VisiMacStudio(QMainWindow):
    unit_to_inches = {"px": None, "in": 1.0, "cm": 1 / 2.54, "mm": 1 / 25.4, "pt": 1 / 72.0}

    def __init__(self):
        super().__init__()
        self.setWindowTitle("VisiMac Studio - Deep Learning Workstation")
        script_dir = os.path.dirname(os.path.abspath(__file__))
        icon_path = os.path.join(script_dir, "VisiMac-Studio-icon.png")
        self.setWindowIcon(QIcon(icon_path))
        self.resize(1500, 950)
        self.is_dark_mode = True

        # State Variables
        self.image_folder = ""
        self.image_paths = []
        self.current_idx = 0
        self.original_cv_img = None
        self.display_cv_img = None
        self.completed_history = set()

        # Canvas Points for Manual Tools
        self.crop_points = []
        self.warp_points = []

        # YOLO & Class Labeling State
        self.classes = []
        self.annotations = []
        self.last_label = ""
        self.ai_model = None
        self.inf_model = None
        self.inf_image_paths = []
        self.inf_current_idx = 0

        # Resizer Queue
        self.resizer_queue = []
        
        # Dedicated Augmentation State
        self.aug_image_paths = []
        self.aug_history = set()
        
        # Dedicated Augmentation Preview State
        self.aug_original_cv_img = None
        self.aug_display_cv_img = None
        self.aug_crop_points = []
        self.aug_warp_points = []

        self.init_ui()
        self.apply_theme(self.is_dark_mode)
        self.setup_shortcuts()

    def apply_theme(self, is_dark):
        self.is_dark_mode = is_dark
        if QApplication.instance():
            QApplication.instance().setStyleSheet(get_stylesheet(self.is_dark_mode))
        self.update_annotation_colors()

    def setup_shortcuts(self):
        self.shortcut_del = QShortcut(QKeySequence(Qt.Key.Key_Delete), self)
        self.shortcut_del.activated.connect(self.ann_delete_selected)
        self.shortcut_back = QShortcut(QKeySequence(Qt.Key.Key_Backspace), self)
        self.shortcut_back.activated.connect(self.ann_delete_selected)

    def init_ui(self):
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        # Tab Order: Resizer -> Splitter -> Enricher -> Annotator -> Config -> Progress -> Inference
        self.tab_resizer = QWidget()
        self.setup_resizer_tab()
        self.tabs.addTab(self.tab_resizer, "Image Resizer + Compressor")

        self.tab_splitter = QWidget()
        self.setup_splitter_tab()
        self.tabs.addTab(self.tab_splitter, "Image Splitter")

        self.tab_aug = QWidget()
        self.setup_aug_tab()
        self.tabs.addTab(self.tab_aug, "Synthetic Data Enricher")

        self.tab_workspace = QWidget()
        self.setup_workspace_tab()
        self.tabs.addTab(self.tab_workspace, "Image Annotator")

        self.tab_config = QWidget()
        self.setup_config_tab()
        self.tabs.addTab(self.tab_config, "YOLO Configuration && AutoML")

        self.tab_progress = QWidget()
        self.setup_progress_tab()
        self.tabs.addTab(self.tab_progress, "Training Analytics && Live Logs")

        self.tab_inference = QWidget()
        self.setup_inference_tab()
        self.tabs.addTab(self.tab_inference, "Inference && Model Export")

        # Header Corner Items: Info Button + Theme Toggle
        self.theme_toggle = ThemeToggle()
        self.theme_toggle.setChecked(self.is_dark_mode)
        self.theme_toggle.toggled.connect(self.apply_theme)

        btn_info = QPushButton("ℹ")
        btn_info.setFixedSize(28, 28)
        btn_info.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_info.setToolTip("VisiMac Studio - User Guide")
        btn_info.setStyleSheet("QPushButton { font-size: 14px; font-weight: bold; border-radius: 14px; padding: 0px; }")
        btn_info.clicked.connect(lambda: HelpDialog(self).exec())

        corner_widget = QWidget()
        corner_layout = QHBoxLayout(corner_widget)
        corner_layout.setContentsMargins(0, 0, 15, 8) 
        corner_layout.setSpacing(8)
        corner_layout.addWidget(btn_info, alignment=Qt.AlignmentFlag.AlignVCenter)
        corner_layout.addWidget(self.theme_toggle, alignment=Qt.AlignmentFlag.AlignVCenter)
        self.tabs.setCornerWidget(corner_widget, Qt.Corner.TopRightCorner)

    # --- TAB 1: WORKSPACE & ANNOTATOR ---
    def setup_workspace_tab(self):
        layout = QHBoxLayout()

        # Left Column: Navigation & Directory Operations
        left_box = QGroupBox("Directory & Image Queue")
        left_layout = QVBoxLayout()

        self.btn_load_dir = QPushButton("📂 Load Directory")
        self.btn_load_dir.clicked.connect(self.load_directory)
        self.btn_set_output = QPushButton("🎯 Set Output Folder")
        self.btn_set_output.clicked.connect(self.set_output_folder)
        self.lbl_output_folder = QLabel("Output: Not Set")
        self.lbl_output_folder.setStyleSheet("color: #8E8E93;")

        self.list_images = QListWidget()
        self.list_images.currentRowChanged.connect(self.jump_to_image)

        nav_row = QHBoxLayout()
        self.btn_prev_img = QPushButton("◄ Prev")
        self.btn_prev_img.clicked.connect(self.prev_image)
        self.btn_next_img = QPushButton("Next ►")
        self.btn_next_img.clicked.connect(self.next_image)
        nav_row.addWidget(self.btn_prev_img)
        nav_row.addWidget(self.btn_next_img)

        self.lbl_img_status = QLabel("Status: Pending")
        self.lbl_img_status.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.btn_health_check = QPushButton("🩺 Dataset Health Inspector")
        self.btn_health_check.clicked.connect(self.run_health_check)

        self.btn_analytics = QPushButton("📊 Dataset Analytics")
        self.btn_analytics.clicked.connect(self.show_dataset_analytics)

        self.btn_split_export = QPushButton("📤 Export && Split Dataset")
        self.btn_split_export.setObjectName("primaryBtn")
        self.btn_split_export.clicked.connect(self.export_and_split_dataset)

        left_layout.addWidget(self.btn_load_dir)
        left_layout.addWidget(self.btn_set_output)
        left_layout.addWidget(self.lbl_output_folder)
        left_layout.addWidget(QLabel("Queue Files:"))
        left_layout.addWidget(self.list_images)
        left_layout.addLayout(nav_row)
        left_layout.addWidget(self.lbl_img_status)
        left_layout.addSpacing(10)
        left_layout.addWidget(self.btn_health_check)
        left_layout.addWidget(self.btn_analytics)
        left_layout.addWidget(self.btn_split_export)
        left_box.setLayout(left_layout)
        left_box.setFixedWidth(280)

        # Center Column: Interactive Canvas View
        self.canvas = InteractiveCanvas()
        self.canvas.polygon_completed.connect(self.handle_new_poly)
        self.canvas.point_clicked.connect(self.handle_canvas_point)
        self.canvas_view = ZoomableView()
        self.canvas_view.setScene(self.canvas)
        self.canvas.selectionChanged.connect(self.sync_canvas_selection)

        center_widget = QWidget()
        center_layout = QGridLayout(center_widget)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.addWidget(self.canvas_view, 0, 0)

        self.btn_fit_screen = QPushButton("FIT")
        self.btn_fit_screen.setFixedSize(48, 32)
        self.btn_fit_screen.clicked.connect(self.fit_canvas_to_screen)
        center_layout.addWidget(self.btn_fit_screen, 0, 0, alignment=Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)

        # Right Column: Annotation Table & AI Assist
        right_box = QGroupBox("AI Annotation Workstation")
        right_layout = QVBoxLayout()

        # Tools Selector (Removed Crop/Warp)
        tool_row = QHBoxLayout()
        tool_row.addWidget(QLabel("Active Mode:"))
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["Select/Move", "Polygon", "Rectangle", "Circle", "Pentagon"])
        self.combo_mode.currentTextChanged.connect(self.change_active_mode)
        tool_row.addWidget(self.combo_mode, stretch=1)
        right_layout.addLayout(tool_row)

        # AI Assistance Controls
        ai_box = QGroupBox("AI Assist & Auto-Labeling")
        ai_layout = QVBoxLayout()
        btn_copy_prev = QPushButton("📋 Copy Previous Frame Shapes")
        btn_copy_prev.clicked.connect(self.copy_previous_frame_shapes)
        btn_load_ai = QPushButton("🧠 Load AI Model (.pt)")
        btn_load_ai.clicked.connect(self.load_ai_model)

        conf_row = QHBoxLayout()
        conf_row.addWidget(QLabel("AI Conf:"))
        self.spin_ai_conf = QDoubleSpinBox()
        self.spin_ai_conf.setRange(0.01, 1.0)
        self.spin_ai_conf.setSingleStep(0.05)
        self.spin_ai_conf.setValue(0.25)
        conf_row.addWidget(self.spin_ai_conf)

        self.btn_run_ai = QPushButton("🤖 Auto-Label Frame")
        self.btn_run_ai.setEnabled(False)
        self.btn_run_ai.clicked.connect(self.run_ai_autolabel)

        ai_layout.addWidget(btn_copy_prev)
        ai_layout.addWidget(btn_load_ai)
        ai_layout.addLayout(conf_row)
        ai_layout.addWidget(self.btn_run_ai)
        ai_box.setLayout(ai_layout)
        right_layout.addWidget(ai_box)

        # Annotations Table
        right_layout.addWidget(QLabel("Annotated Objects:"))
        self.table_objects = QTableWidget(0, 2)
        self.table_objects.setHorizontalHeaderLabels(["Label", "Shape"])
        self.table_objects.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table_objects.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table_objects.itemSelectionChanged.connect(self.sync_table_selection)
        right_layout.addWidget(self.table_objects)

        btn_delete_obj = QPushButton("🗑️ Delete Selected Shape")
        btn_delete_obj.clicked.connect(self.ann_delete_selected)
        btn_save_ann = QPushButton("💾 Save Annotations && Workspace")
        btn_save_ann.clicked.connect(self.save_current_annotations)

        right_layout.addWidget(btn_delete_obj)
        right_layout.addWidget(btn_save_ann)
        right_box.setLayout(right_layout)
        right_box.setFixedWidth(310)

        layout.addWidget(left_box)
        layout.addWidget(center_widget, stretch=1)
        layout.addWidget(right_box)
        self.tab_workspace.setLayout(layout)

    # --- COLOR/RENDER LOGIC ---
    def update_annotation_colors(self):
        """Applies distinct colors and semi-transparent fills based on Class ID"""
        for ann in self.annotations:
            label = ann['label']
            try:
                idx = self.classes.index(label)
            except ValueError:
                idx = 0
            
            hex_color = CLASS_COLORS[idx % len(CLASS_COLORS)]
            color = QColor(hex_color)
            
            pen = QPen(color, 2)
            brush_color = QColor(color)
            brush_color.setAlpha(60)
            brush = QBrush(brush_color)
            
            if ann['item'].isSelected():
                pen.setWidth(4)
                brush_color.setAlpha(120)
                brush.setColor(brush_color)
                ann['item'].setZValue(1.0)
            else:
                ann['item'].setZValue(0.0)
                
            ann['item'].setPen(pen)
            ann['item'].setBrush(brush)

    # --- TAB 2: BATCH RESIZER & COMPRESSION ENGINE (KILOSCALE) ---
    def setup_resizer_tab(self):
        main_layout = QHBoxLayout()

        # Left Settings Column
        left_panel = QGroupBox("Scaling & Quality Parameters")
        left_layout = QVBoxLayout()

        # Dimensions Group
        dim_group = QGroupBox("Dimension Controls")
        dim_layout = QGridLayout()

        self.chk_enable_dim = QCheckBox("Enable Resizing")
        self.chk_enable_dim.setChecked(True)
        self.chk_aspect_ratio = QCheckBox("Lock Aspect Ratio")
        self.chk_aspect_ratio.setChecked(True)

        self.entry_resize_w = QLineEdit()
        self.entry_resize_w.setPlaceholderText("Width")
        self.entry_resize_h = QLineEdit()
        self.entry_resize_h.setPlaceholderText("Height")

        self.combo_unit = QComboBox()
        self.combo_unit.addItems(["px", "cm", "mm", "in", "pt"])

        self.entry_dpi = QLineEdit("300")

        dim_layout.addWidget(self.chk_enable_dim, 0, 0, 1, 2)
        dim_layout.addWidget(create_info_label("Width:", "Target export width"), 1, 0)
        dim_layout.addWidget(self.entry_resize_w, 1, 1)
        dim_layout.addWidget(create_info_label("Height:", "Target export height"), 2, 0)
        dim_layout.addWidget(self.entry_resize_h, 2, 1)
        dim_layout.addWidget(create_info_label("Unit:", "Measurement unit"), 3, 0)
        dim_layout.addWidget(self.combo_unit, 3, 1)
        dim_layout.addWidget(create_info_label("Target DPI:", "Resolution target DPI"), 4, 0)
        dim_layout.addWidget(self.entry_dpi, 4, 1)
        dim_layout.addWidget(self.chk_aspect_ratio, 5, 0, 1, 2)
        dim_group.setLayout(dim_layout)
        left_layout.addWidget(dim_group)

        # File Size Compression Group
        comp_group = QGroupBox("Quality & Compression Engine")
        comp_layout = QFormLayout()

        self.chk_enable_comp = QCheckBox("Enable Target Size Constraint")
        self.entry_target_kb = QLineEdit("500")

        comp_layout.addRow(self.chk_enable_comp)
        comp_layout.addRow("Max File Size (KB):", self.entry_target_kb)
        comp_group.setLayout(comp_layout)
        left_layout.addWidget(comp_group)

        # Export Format Group
        fmt_group = QGroupBox("Format & Rotation")
        fmt_layout = QFormLayout()

        self.combo_resizer_format = QComboBox()
        self.combo_resizer_format.addItems(["Match Original", "JPEG", "PNG", "WEBP"])
        self.combo_resizer_rotate = QComboBox()
        self.combo_resizer_rotate.addItems(["0°", "90°", "180°", "270°"])

        fmt_layout.addRow("Export Format:", self.combo_resizer_format)
        fmt_layout.addRow("Rotation:", self.combo_resizer_rotate)
        fmt_group.setLayout(fmt_layout)
        left_layout.addWidget(fmt_group)

        left_layout.addStretch()
        left_panel.setLayout(left_layout)
        left_panel.setFixedWidth(350)

        # Right Panel: Queue & Preview Engine
        right_panel = QGroupBox("Processing Queue & Live Analytics")
        right_layout = QVBoxLayout()

        queue_btn_row = QHBoxLayout()
        btn_add_files = QPushButton("+ Add Files")
        btn_add_files.clicked.connect(self.resizer_add_files)
        btn_add_folder = QPushButton("+ Add Folder")
        btn_add_folder.clicked.connect(self.resizer_add_folder)
        btn_clear_queue = QPushButton("Clear Queue")
        btn_clear_queue.clicked.connect(self.resizer_clear_queue)

        queue_btn_row.addWidget(btn_add_files)
        queue_btn_row.addWidget(btn_add_folder)
        queue_btn_row.addWidget(btn_clear_queue)
        right_layout.addLayout(queue_btn_row)

        self.chk_recursive = QCheckBox("Include Subfolders recursively")
        right_layout.addWidget(self.chk_recursive)

        self.list_resizer_queue = QListWidget()
        self.list_resizer_queue.itemSelectionChanged.connect(self.resizer_update_preview)
        right_layout.addWidget(self.list_resizer_queue)

        self.lbl_queue_count = QLabel("0 files in queue")
        right_layout.addWidget(self.lbl_queue_count)

        # Preview Details
        self.preview_resizer_view = ZoomableView()
        self.preview_resizer_view.setFixedHeight(220)
        right_layout.addWidget(self.preview_resizer_view)

        self.lbl_resizer_details = QLabel("Select an image from queue to preview expected output.")
        self.lbl_resizer_details.setAlignment(Qt.AlignmentFlag.AlignCenter)
        right_layout.addWidget(self.lbl_resizer_details)

        self.progress_resizer = QProgressBar()
        right_layout.addWidget(self.progress_resizer)

        self.btn_run_resizer = QPushButton("⚡ RUN BATCH EXPORT")
        self.btn_run_resizer.setObjectName("primaryBtn")
        self.btn_run_resizer.clicked.connect(self.resizer_process_batch)
        right_layout.addWidget(self.btn_run_resizer)

        right_panel.setLayout(right_layout)

        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel, stretch=1)
        self.tab_resizer.setLayout(main_layout)

    # --- TAB 3: TILE SPLITTER ENGINE ---
    def setup_splitter_tab(self):
        container = QWidget()
        layout = QVBoxLayout(container)

        card_dir = QGroupBox("Directory Configuration")
        grid_dir = QGridLayout()

        self.entry_split_in = QLineEdit()
        self.entry_split_in.setPlaceholderText("Select source directory containing images...")
        btn_browse_split_in = QPushButton("Browse...")
        btn_browse_split_in.clicked.connect(lambda: self.entry_split_in.setText(QFileDialog.getExistingDirectory(self, "Select Input Directory") or self.entry_split_in.text()))

        self.entry_split_out = QLineEdit()
        self.entry_split_out.setPlaceholderText("Select destination directory for tiles...")
        btn_browse_split_out = QPushButton("Browse...")
        btn_browse_split_out.clicked.connect(lambda: self.entry_split_out.setText(QFileDialog.getExistingDirectory(self, "Select Output Directory") or self.entry_split_out.text()))

        grid_dir.addWidget(create_info_label("Input Folder:", "Source directory"), 0, 0)
        grid_dir.addWidget(self.entry_split_in, 0, 1)
        grid_dir.addWidget(btn_browse_split_in, 0, 2)

        grid_dir.addWidget(create_info_label("Output Folder:", "Destination directory"), 1, 0)
        grid_dir.addWidget(self.entry_split_out, 1, 1)
        grid_dir.addWidget(btn_browse_split_out, 1, 2)
        card_dir.setLayout(grid_dir)
        layout.addWidget(card_dir)

        card_params = QGroupBox("Splitting Grid Parameters & Folder Structure")
        form_params = QFormLayout()

        self.spin_split_parts = QSpinBox()
        self.spin_split_parts.setRange(1, 100)
        self.spin_split_parts.setValue(4)
        self.spin_split_parts.valueChanged.connect(self.update_splitter_grid_modes)

        self.combo_grid_mode = QComboBox()

        self.chk_subfolders = QCheckBox("Save each tile part index in a separate subfolder (e.g. part_1/, part_2/)")
        self.chk_subfolders.setChecked(True)

        form_params.addRow("Number of Tile Parts:", self.spin_split_parts)
        form_params.addRow("Grid Layout Mode:", self.combo_grid_mode)
        form_params.addRow(self.chk_subfolders)

        btn_run_split = QPushButton("✂ SPLIT IMAGES")
        btn_run_split.setObjectName("primaryBtn")
        btn_run_split.clicked.connect(self.process_image_splitting)
        form_params.addRow(btn_run_split)

        card_params.setLayout(form_params)
        layout.addWidget(card_params)
        layout.addStretch()

        self.tab_splitter.setLayout(layout)
        self.update_splitter_grid_modes()

    def update_splitter_grid_modes(self):
        n = self.spin_split_parts.value()
        options = []
        for r in range(1, n + 1):
            if n % r == 0:
                c = n // r
                options.append(f"{r} Rows x {c} Cols")
        self.combo_grid_mode.clear()
        self.combo_grid_mode.addItems(options)

    def process_image_splitting(self):
        in_path = self.entry_split_in.text().strip()
        out_path = self.entry_split_out.text().strip()

        if not in_path or not os.path.exists(in_path) or not out_path:
            QMessageBox.warning(self, "Error", "Specify valid Input and Output directories.")
            return

        n_parts = self.spin_split_parts.value()
        mode_str = self.combo_grid_mode.currentText()
        rows = int(mode_str.split(" Rows")[0])
        cols = int(mode_str.split("x ")[1].split(" Cols")[0])

        exts = ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp')
        files = []
        for ext in exts:
            files.extend(glob.glob(os.path.join(in_path, ext)))

        if not files:
            QMessageBox.warning(self, "No Images", "No images found in input folder.")
            return

        use_subfolders = self.chk_subfolders.isChecked()
        pad_len = len(str(n_parts))
        created_count = 0

        for img_path in files:
            img = cv2.imread(img_path)
            if img is None: continue
            h, w = img.shape[:2]
            tile_h, tile_w = h // rows, w // cols
            base_name, ext = os.path.splitext(os.path.basename(img_path))

            part_idx = 1
            for r in range(rows):
                for c in range(cols):
                    y1, y2 = r * tile_h, (r + 1) * tile_h if r < rows - 1 else h
                    x1, x2 = c * tile_w, (c + 1) * tile_w if c < cols - 1 else w
                    tile = img[y1:y2, x1:x2]

                    str_idx = str(part_idx).zfill(pad_len)
                    if use_subfolders:
                        sub = os.path.join(out_path, f"part_{str_idx}")
                        os.makedirs(sub, exist_ok=True)
                        save_p = os.path.join(sub, f"{base_name}_part_{str_idx}{ext}")
                    else:
                        save_p = os.path.join(out_path, f"{base_name}_part_{str_idx}{ext}")

                    cv2.imwrite(save_p, tile)
                    part_idx += 1
                    created_count += 1

        QMessageBox.information(self, "Splitting Success", f"Split {len(files)} images into {created_count} tile parts.")

    # --- TAB 4: SYNTHETIC DATA ENRICHER (DEDICATED) ---
    def setup_aug_tab(self):
        main_layout = QHBoxLayout()

        # Left Panel: Ranges & Sliders
        left_panel = QGroupBox("Configuration & Parameters")
        left_layout = QVBoxLayout(left_panel)

        dir_layout = QGridLayout()
        self.aug_entry_in = QLineEdit()
        self.aug_entry_in.setPlaceholderText("Select input directory...")
        btn_aug_in = QPushButton("Browse...")
        btn_aug_in.clicked.connect(self.aug_load_input)
        
        self.aug_entry_out = QLineEdit()
        self.aug_entry_out.setPlaceholderText("Select output directory...")
        btn_aug_out = QPushButton("Browse...")
        btn_aug_out.clicked.connect(self.aug_load_output)

        dir_layout.addWidget(QLabel("Input:"), 0, 0)
        dir_layout.addWidget(self.aug_entry_in, 0, 1)
        dir_layout.addWidget(btn_aug_in, 0, 2)
        dir_layout.addWidget(QLabel("Output:"), 1, 0)
        dir_layout.addWidget(self.aug_entry_out, 1, 1)
        dir_layout.addWidget(btn_aug_out, 1, 2)
        left_layout.addLayout(dir_layout)

        # Status
        self.aug_lbl_status = QLabel("Total Images: 0 | Enriched: 0")
        self.aug_lbl_status.setStyleSheet("font-weight: bold; margin-top: 5px; margin-bottom: 5px;")
        left_layout.addWidget(self.aug_lbl_status)

        ranges_group = QGroupBox("Augmentation Ranges (Min - Max)")
        group_layout = QVBoxLayout(ranges_group)
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        
        scroll_widget = QWidget()
        ranges_layout = QGridLayout(scroll_widget)

        def make_spin(val, min_v, max_v, step, dec=0):
            sb = QDoubleSpinBox()
            sb.setRange(min_v, max_v)
            sb.setSingleStep(step)
            sb.setDecimals(dec)
            sb.setValue(val)
            return sb

        self.aug_b_min = make_spin(-30, -100, 100, 1, 0)
        self.aug_b_max = make_spin(30, -100, 100, 1, 0)
        self.aug_c_min = make_spin(0.8, 0.1, 3.0, 0.1, 2)
        self.aug_c_max = make_spin(1.2, 0.1, 3.0, 0.1, 2)
        self.aug_r_min = make_spin(-15, -180, 180, 1, 0)
        self.aug_r_max = make_spin(15, -180, 180, 1, 0)
        self.aug_l_min = make_spin(0.8, 0.1, 3.0, 0.1, 2)
        self.aug_l_max = make_spin(1.2, 0.1, 3.0, 0.1, 2)
        self.aug_w_min = make_spin(0, 0, 50, 1, 1)
        self.aug_w_max = make_spin(5, 0, 50, 1, 1)

        fields = [
            ("Brightness Add:", self.aug_b_min, self.aug_b_max, "Intensity offset (-100 to +100)"),
            ("Contrast Scale:", self.aug_c_min, self.aug_c_max, "Multiplier (0.1 to 3.0)"),
            ("Rotation (°):", self.aug_r_min, self.aug_r_max, "Random slight rotations"),
            ("Lighting (Gamma):", self.aug_l_min, self.aug_l_max, "Gamma curve adjustment"),
            ("Warp Var. (%):", self.aug_w_min, self.aug_w_max, "Random perspective skew %")
        ]

        ranges_layout.addWidget(QLabel("Min"), 0, 1, alignment=Qt.AlignmentFlag.AlignCenter)
        ranges_layout.addWidget(QLabel("Max"), 0, 2, alignment=Qt.AlignmentFlag.AlignCenter)

        for row, (label_txt, w_min, w_max, tip) in enumerate(fields, start=1):
            ranges_layout.addWidget(create_info_label(label_txt, tip), row, 0)
            ranges_layout.addWidget(w_min, row, 1)
            ranges_layout.addWidget(w_max, row, 2)

        ranges_layout.setRowStretch(len(fields) + 1, 1)
        scroll.setWidget(scroll_widget)
        group_layout.addWidget(scroll)
        
        left_layout.addWidget(ranges_group, stretch=1)

        # Batch Generation Setup
        gen_box = QGroupBox("Batch Generator Options")
        gen_layout = QFormLayout()
        self.spin_aug_gen_count = QSpinBox()
        self.spin_aug_gen_count.setRange(1, 1000)
        self.spin_aug_gen_count.setValue(10)

        btn_run_gen = QPushButton("⚡ ENRICH DATASET")
        btn_run_gen.setObjectName("primaryBtn")
        btn_run_gen.clicked.connect(self.enrich_current_image)

        gen_layout.addRow("Variants per Source:", self.spin_aug_gen_count)
        gen_layout.addRow(btn_run_gen)
        gen_box.setLayout(gen_layout)
        left_layout.addWidget(gen_box)

        left_panel.setFixedWidth(380)

        # Right Panel: Interactive Visual Simulation & Manual Tools
        right_panel = QGroupBox("Augmentation Live Simulation Engine")
        right_layout = QVBoxLayout()

        self.aug_canvas = InteractiveCanvas()
        self.aug_canvas.point_clicked.connect(self.handle_aug_canvas_point)

        self.aug_preview_view = ZoomableView()
        self.aug_preview_view.setScene(self.aug_canvas)
        right_layout.addWidget(self.aug_preview_view, stretch=1)

        aug_tool_row = QHBoxLayout()
        aug_tool_row.addWidget(QLabel("Interactive Canvas Mode:"))
        self.aug_combo_mode = QComboBox()
        self.aug_combo_mode.addItems(["Select/Move", "Crop", "Warp"])
        self.aug_combo_mode.currentTextChanged.connect(self.change_aug_active_mode)
        aug_tool_row.addWidget(self.aug_combo_mode, stretch=1)
        right_layout.addLayout(aug_tool_row)

        aug_trans_layout = QHBoxLayout()
        btn_aug_rot90_cw = QPushButton("90° CW")
        btn_aug_rot90_cw.clicked.connect(lambda: self.aug_rotate_fixed(-90))
        btn_aug_rot90_ccw = QPushButton("90° CCW")
        btn_aug_rot90_ccw.clicked.connect(lambda: self.aug_rotate_fixed(90))

        self.aug_entry_angle = QLineEdit()
        self.aug_entry_angle.setPlaceholderText("Angle (°)")
        self.aug_entry_angle.setFixedWidth(70)
        btn_aug_rot_custom = QPushButton("Rotate")
        btn_aug_rot_custom.clicked.connect(self.aug_rotate_custom)

        btn_aug_reset_img = QPushButton("🔄 Reset Source Image")
        btn_aug_reset_img.clicked.connect(self.aug_reset_image)
        
        aug_trans_layout.addWidget(btn_aug_rot90_cw)
        aug_trans_layout.addWidget(btn_aug_rot90_ccw)
        aug_trans_layout.addWidget(self.aug_entry_angle)
        aug_trans_layout.addWidget(btn_aug_rot_custom)
        aug_trans_layout.addWidget(btn_aug_reset_img)
        right_layout.addLayout(aug_trans_layout)

        btn_aug_preview = QPushButton("🎨 Simulate Augmentation Frame")
        btn_aug_preview.setObjectName("primaryBtn")
        btn_aug_preview.clicked.connect(self.run_aug_preview)
        right_layout.addWidget(btn_aug_preview)

        right_panel.setLayout(right_layout)

        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel, stretch=1)
        self.tab_aug.setLayout(main_layout)

    def change_aug_active_mode(self, mode):
        self.aug_canvas.set_draw_mode(mode)
        self.aug_preview_view.set_interaction_mode(mode)
        self.aug_crop_points, self.aug_warp_points = [], []

    def handle_aug_canvas_point(self, pt):
        mode = self.aug_combo_mode.currentText()
        if mode == "Crop":
            self.aug_crop_points.append(pt)
            if len(self.aug_crop_points) == 2:
                p1, p2 = self.aug_crop_points
                x1, x2 = int(min(p1.x(), p2.x())), int(max(p1.x(), p2.x()))
                y1, y2 = int(min(p1.y(), p2.y())), int(max(p1.y(), p2.y()))
                if x2 > x1 and y2 > y1:
                    self.aug_display_cv_img = self.aug_display_cv_img[y1:y2, x1:x2]
                    self.aug_active_base_img = self.aug_display_cv_img.copy() # Store cropped base
                    self.aug_crop_points = []
                    self.aug_combo_mode.setCurrentText("Select/Move")
                    self.render_aug_canvas()
        elif mode == "Warp":
            self.aug_warp_points.append(pt)
            if len(self.aug_warp_points) == 4:
                pts1 = np.float32([[p.x(), p.y()] for p in self.aug_warp_points])
                w_A = np.linalg.norm(pts1[2] - pts1[3])
                w_B = np.linalg.norm(pts1[1] - pts1[0])
                h_A = np.linalg.norm(pts1[1] - pts1[2])
                h_B = np.linalg.norm(pts1[0] - pts1[3])
                mW, mH = max(int(w_A), int(w_B)), max(int(h_A), int(h_B))
                pts2 = np.float32([[0, 0], [mW - 1, 0], [mW - 1, mH - 1], [0, mH - 1]])
                M = cv2.getPerspectiveTransform(pts1, pts2)
                self.aug_display_cv_img = cv2.warpPerspective(self.aug_display_cv_img, M, (mW, mH))
                self.aug_active_base_img = self.aug_display_cv_img.copy() # Store warped base
                self.aug_warp_points = []
                self.aug_combo_mode.setCurrentText("Select/Move")
                self.render_aug_canvas()

    def aug_rotate_fixed(self, angle):
        if not hasattr(self, 'aug_display_cv_img') or self.aug_display_cv_img is None: return
        h, w = self.aug_display_cv_img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        cos, sin = np.abs(M[0, 0]), np.abs(M[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        M[0, 2] += (new_w / 2) - center[0]
        M[1, 2] += (new_h / 2) - center[1]
        self.aug_display_cv_img = cv2.warpAffine(self.aug_display_cv_img, M, (new_w, new_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        self.aug_active_base_img = self.aug_display_cv_img.copy() # Store rotated base
        self.render_aug_canvas()

    def aug_rotate_custom(self):
        try:
            angle = float(self.aug_entry_angle.text())
            self.aug_rotate_fixed(angle)
        except ValueError:
            QMessageBox.critical(self, "Error", "Enter a valid numeric angle.")

    def aug_reset_image(self):
        if hasattr(self, 'aug_original_cv_img') and self.aug_original_cv_img is not None:
            self.aug_display_cv_img = self.aug_original_cv_img.copy()
            self.aug_active_base_img = self.aug_original_cv_img.copy() # Reset active base
            self.aug_crop_points, self.aug_warp_points = [], []
            self.render_aug_canvas()

    def render_aug_canvas(self):
        if not hasattr(self, 'aug_display_cv_img') or self.aug_display_cv_img is None: return
        self.aug_canvas.blockSignals(True)
        self.aug_canvas.clear()

        rgb = np.ascontiguousarray(cv2.cvtColor(self.aug_display_cv_img, cv2.COLOR_BGR2RGB))
        h, w, ch = rgb.shape
        pix = QPixmap.fromImage(QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888))
        
        self.aug_canvas.addPixmap(pix)
        self.aug_canvas.setSceneRect(QRectF(0, 0, w, h))
        self.aug_canvas.blockSignals(False)

        self.aug_preview_view.fitInView(self.aug_canvas.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def aug_load_input(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Input Directory")
        if folder:
            self.aug_entry_in.setText(folder)
            valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
            paths = set()
            for f in os.listdir(folder):
                if os.path.splitext(f)[1].lower() in valid_exts:
                    paths.add(os.path.normpath(os.path.join(folder, f)))
            self.aug_image_paths = sorted(list(paths))
            self.aug_update_status()

    def aug_load_output(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if folder:
            self.aug_entry_out.setText(folder)

    def aug_update_status(self):
        tot = len(self.aug_image_paths)
        comp = len(self.aug_history)
        self.aug_lbl_status.setText(f"Total Images: {tot} | Enriched: {comp}")

    def get_aug_image(self, img=None):
        # Use transformed active canvas state if no image is passed
        if img is None:
            if hasattr(self, 'aug_display_cv_img') and self.aug_display_cv_img is not None:
                img = self.aug_display_cv_img.copy()
            else:
                return None
        else:
            img = img.copy()

        b_min, b_max = self.aug_b_min.value(), self.aug_b_max.value()
        c_min, c_max = self.aug_c_min.value(), self.aug_c_max.value()
        r_min, r_max = self.aug_r_min.value(), self.aug_r_max.value()
        l_min, l_max = self.aug_l_min.value(), self.aug_l_max.value()
        w_min, w_max = self.aug_w_min.value(), self.aug_w_max.value()

        h, w = img.shape[:2]

        alpha = random.uniform(c_min, c_max)
        beta = random.uniform(b_min, b_max)
        img_aug = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

        inv_gamma = 1.0 / random.uniform(l_min, l_max)
        table = np.array([((val / 255.0) ** inv_gamma) * 255 for val in np.arange(0, 256)]).astype("uint8")
        img_aug = cv2.LUT(img_aug, table)

        if w_max > 0:
            wp = random.uniform(w_min, w_max) / 100.0
            dx, dy = w * wp, h * wp
            pts1 = np.float32([[0,0], [w,0], [w,h], [0,h]])
            pts2 = np.float32([
                [random.uniform(-dx, dx), random.uniform(-dy, dy)],
                [w + random.uniform(-dx, dx), random.uniform(-dy, dy)],
                [w + random.uniform(-dx, dx), h + random.uniform(-dy, dy)],
                [random.uniform(-dx, dx), h + random.uniform(-dy, dy)]
            ])
            img_aug = cv2.warpPerspective(img_aug, cv2.getPerspectiveTransform(pts1, pts2), (w, h), borderMode=cv2.BORDER_REPLICATE)

        M = cv2.getRotationMatrix2D((w//2, h//2), random.uniform(r_min, r_max), 1.0)
        img_aug = cv2.warpAffine(img_aug, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        return img_aug

    def run_aug_preview(self):
        # Fallback if no image loaded yet
        if not hasattr(self, 'aug_active_base_img') or self.aug_active_base_img is None:
            if not self.aug_image_paths:
                QMessageBox.information(self, "Preview", "Load an input dataset folder first.")
                return
            img = cv2.imread(self.aug_image_paths[0])
            if img is None: return
            self.aug_original_cv_img = img.copy()
            self.aug_active_base_img = img.copy()

        # Apply synthetic parameters on top of the warped/cropped active base
        img_aug = self.get_aug_image(self.aug_active_base_img)
        if img_aug is not None:
            self.aug_display_cv_img = img_aug
            self.render_aug_canvas()

    def enrich_current_image(self):
        out_dir = self.aug_entry_out.text().strip()
        if not hasattr(self, 'aug_active_base_img') or self.aug_active_base_img is None:
            QMessageBox.warning(self, "Error", "No image is currently loaded on the canvas.")
            return

        if not out_dir:
            QMessageBox.warning(self, "Error", "Select a valid output directory first.")
            return

        os.makedirs(out_dir, exist_ok=True)
        count = self.spin_aug_gen_count.value()

        # Use the warped/cropped base image
        base_img = self.aug_active_base_img.copy()

        created = 0
        timestamp = int(time.time())
        for i in range(count):
            img_aug = self.get_aug_image(base_img)
            if img_aug is not None:
                cv2.imwrite(os.path.join(out_dir, f"warped_enriched_{timestamp}_var_{i+1}.jpg"), img_aug)
                created += 1

        QMessageBox.information(self, "Success", f"Enrichment complete! Saved {created} variant(s) of the warped image.")

    def generate_synthetic_dataset(self):
        out_dir = self.aug_entry_out.text().strip()
        if not hasattr(self, 'aug_display_cv_img') or self.aug_display_cv_img is None:
            QMessageBox.warning(self, "Error", "No image currently loaded on the canvas to enrich.")
            return

        if not out_dir:
            QMessageBox.warning(self, "Error", "Ensure output directory is set.")
            return

        os.makedirs(out_dir, exist_ok=True)
        count = self.spin_aug_gen_count.value()

        # Capture the active image with its applied crop/warp/rotation state
        base_img = self.aug_display_cv_img.copy()

        # Use current timestamp/index identifier for output files
        timestamp = int(time.time())
        created = 0

        for i in range(count):
            img_aug = self.get_aug_image(base_img)
            if img_aug is not None:
                cv2.imwrite(os.path.join(out_dir, f"enriched_{timestamp}_variant_{i+1}.jpg"), img_aug)
                created += 1

        QMessageBox.information(self, "Success", f"Single image enrichment completed! Saved {created} variant(s) to output directory.")

    # --- TAB 5: YOLO CONFIGURATION & AUTOML ---
    def setup_config_tab(self):
        main_layout = QVBoxLayout()

        paths_group = QGroupBox("Model Backbone & Dataset Mapping")
        paths_layout = QGridLayout()

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.addItems([
            "yolov8s.pt", "yolov8n.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt",
            "yolov8s-seg.pt", "yolov8n-seg.pt", "yolov8m-seg.pt", "yolov8l-seg.pt", "yolov8x-seg.pt"
        ])

        self.data_yaml_input = QLineEdit("data.yaml")
        btn_browse_yaml = QPushButton("Browse...")
        btn_browse_yaml.clicked.connect(lambda: self.data_yaml_input.setText(QFileDialog.getOpenFileName(self, "Select Data YAML", "", "YAML (*.yaml *.yml)")[0] or self.data_yaml_input.text()))

        self.project_dir_input = QLineEdit("runs/detect")
        self.run_name_input = QLineEdit("datavision_yolo_run")

        paths_layout.addWidget(create_info_label("YOLO Model Architecture:", "Pretrained weights file"), 0, 0)
        paths_layout.addWidget(self.model_combo, 0, 1, 1, 2)

        paths_layout.addWidget(create_info_label("Data Manifest (.yaml):", "Dataset configuration path"), 1, 0)
        paths_layout.addWidget(self.data_yaml_input, 1, 1)
        paths_layout.addWidget(btn_browse_yaml, 1, 2)

        paths_layout.addWidget(create_info_label("Save Project Directory:", "Output folder"), 2, 0)
        paths_layout.addWidget(self.project_dir_input, 2, 1, 1, 2)

        paths_layout.addWidget(create_info_label("Run Identification Name:", "Experiment folder name"), 3, 0)
        paths_layout.addWidget(self.run_name_input, 3, 1, 1, 2)

        paths_group.setLayout(paths_layout)
        main_layout.addWidget(paths_group)

        # Hyperparameters
        hyper_group = QGroupBox("Training Hyperparameters")
        hyper_layout = QGridLayout()

        self.epochs_input = QSpinBox(); self.epochs_input.setRange(1, 2000); self.epochs_input.setValue(100)
        self.imgsz_input = QSpinBox(); self.imgsz_input.setRange(32, 4096); self.imgsz_input.setSingleStep(32); self.imgsz_input.setValue(640)
        self.batch_input = QSpinBox(); self.batch_input.setRange(-1, 256); self.batch_input.setValue(16)
        self.workers_input = QSpinBox(); self.workers_input.setRange(0, 32); self.workers_input.setValue(4)
        self.optimizer_combo = QComboBox(); self.optimizer_combo.addItems(["auto", "AdamW", "SGD", "Adam"])
        self.lr0_input = QDoubleSpinBox(); self.lr0_input.setDecimals(5); self.lr0_input.setSingleStep(0.0001); self.lr0_input.setValue(0.01)
        self.lrf_input = QDoubleSpinBox(); self.lrf_input.setDecimals(5); self.lrf_input.setValue(0.01)
        self.close_mosaic_input = QSpinBox(); self.close_mosaic_input.setRange(0, 100); self.close_mosaic_input.setValue(10)

        hyper_layout.addWidget(create_info_label("Epochs:", "Passes"), 0, 0); hyper_layout.addWidget(self.epochs_input, 0, 1)
        hyper_layout.addWidget(create_info_label("Image Size:", "Pixel size"), 0, 2); hyper_layout.addWidget(self.imgsz_input, 0, 3)
        hyper_layout.addWidget(create_info_label("Batch Size:", "Batch size (-1 for auto)"), 1, 0); hyper_layout.addWidget(self.batch_input, 1, 1)
        hyper_layout.addWidget(create_info_label("DataLoader Workers:", "Worker threads"), 1, 2); hyper_layout.addWidget(self.workers_input, 1, 3)
        hyper_layout.addWidget(create_info_label("Optimizer:", "Optimization strategy"), 2, 0); hyper_layout.addWidget(self.optimizer_combo, 2, 1)
        hyper_layout.addWidget(create_info_label("Initial LR:", "Starting learning rate"), 2, 2); hyper_layout.addWidget(self.lr0_input, 2, 3)
        hyper_layout.addWidget(create_info_label("Final LR Ratio:", "Final learning rate factor"), 3, 0); hyper_layout.addWidget(self.lrf_input, 3, 1)
        hyper_layout.addWidget(create_info_label("Close Mosaic Epochs:", "Disable mosaic at end"), 3, 2); hyper_layout.addWidget(self.close_mosaic_input, 3, 3)

        hyper_group.setLayout(hyper_layout)
        main_layout.addWidget(hyper_group)
        main_layout.addStretch()

        action_row = QHBoxLayout()
        btn_automl = QPushButton("🧬 AutoML Hyperparameter Genetic Search")
        btn_automl.clicked.connect(self.start_automl_tuning)

        btn_start_train = QPushButton("🚀 START MODEL TRAINING")
        btn_start_train.setObjectName("primaryBtn")
        btn_start_train.clicked.connect(self.start_training)

        action_row.addWidget(btn_automl)
        action_row.addWidget(btn_start_train)
        main_layout.addLayout(action_row)

        self.tab_config.setLayout(main_layout)

    # --- TAB 6: TRAINING PROGRESS & METRICS ---
    def setup_progress_tab(self):
        main_layout = QHBoxLayout()

        # Console Stream
        left_layout = QVBoxLayout()
        status_row = QHBoxLayout()
        self.lbl_train_status = QLabel("Status: Idle Workstation")
        self.lbl_train_status.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))

        self.btn_stop_train = QPushButton("⏹️ STOP TRAINING")
        self.btn_stop_train.setObjectName("dangerBtn")
        self.btn_stop_train.setEnabled(False)
        self.btn_stop_train.clicked.connect(self.stop_training)

        status_row.addWidget(self.lbl_train_status)
        status_row.addStretch()
        status_row.addWidget(self.btn_stop_train)

        left_layout.addLayout(status_row)

        self.bar_train_progress = QProgressBar()
        left_layout.addWidget(self.bar_train_progress)

        left_layout.addWidget(QLabel("Real-Time Execution Logs:"))
        self.console_log = QTextEdit()
        self.console_log.setReadOnly(True)
        left_layout.addWidget(self.console_log)

        # Analytics Tabs
        analytics_group = QGroupBox("Performance Metrics & Diagnostics")
        analytics_layout = QVBoxLayout(analytics_group)

        self.tabs_analytics = QTabWidget()
        self.view_loss_plot = ZoomableView()
        self.view_f1_plot = ZoomableView()
        self.view_pr_plot = ZoomableView()
        self.view_confusion_plot = ZoomableView()
        self.view_val_batch = ZoomableView()

        self.tabs_analytics.addTab(self.view_loss_plot, "Live Loss Curves")
        self.tabs_analytics.addTab(self.view_f1_plot, "F1-Score")
        self.tabs_analytics.addTab(self.view_pr_plot, "Precision-Recall")
        self.tabs_analytics.addTab(self.view_confusion_plot, "Confusion Matrix")
        self.tabs_analytics.addTab(self.view_val_batch, "Validation Batch Predictions")

        analytics_layout.addWidget(self.tabs_analytics)

        main_layout.addLayout(left_layout, stretch=4)
        main_layout.addWidget(analytics_group, stretch=5)
        self.tab_progress.setLayout(main_layout)

    # --- TAB 7: INFERENCE & MODEL EXPORT ---
    def setup_inference_tab(self):
        main_layout = QVBoxLayout()

        top_row = QHBoxLayout()

        # Inference Setup
        inf_group = QGroupBox("Inference Engine Parameters")
        inf_grid = QGridLayout()

        self.entry_inf_weights = QLineEdit("runs/detect/datavision_yolo_run/weights/best.pt")
        btn_browse_weights = QPushButton("Browse...")
        btn_browse_weights.clicked.connect(lambda: self.entry_inf_weights.setText(QFileDialog.getOpenFileName(self, "Select Weights", "", "PyTorch Weights (*.pt)")[0] or self.entry_inf_weights.text()))

        self.entry_inf_folder = QLineEdit()
        self.entry_inf_folder.setPlaceholderText("Select directory containing images to predict...")
        btn_browse_inf_dir = QPushButton("Browse...")
        btn_browse_inf_dir.clicked.connect(lambda: self.entry_inf_folder.setText(QFileDialog.getExistingDirectory(self, "Select Test Folder") or self.entry_inf_folder.text()))

        self.spin_inf_conf = QDoubleSpinBox()
        self.spin_inf_conf.setRange(0.01, 1.0)
        self.spin_inf_conf.setSingleStep(0.05)
        self.spin_inf_conf.setValue(0.25)
        self.spin_inf_conf.valueChanged.connect(self.update_inference_display)

        self.spin_inf_imgsz = QSpinBox()
        self.spin_inf_imgsz.setRange(32, 4096)
        self.spin_inf_imgsz.setSingleStep(32)
        self.spin_inf_imgsz.setValue(640)
        self.spin_inf_imgsz.valueChanged.connect(self.update_inference_display)

        btn_run_inf = QPushButton("⚡ LOAD MODEL && INFER QUEUE")
        btn_run_inf.setObjectName("primaryBtn")
        btn_run_inf.clicked.connect(self.init_inference)

        inf_grid.addWidget(create_info_label("Model Weights (.pt):", "Path to best.pt"), 0, 0)
        inf_grid.addWidget(self.entry_inf_weights, 0, 1)
        inf_grid.addWidget(btn_browse_weights, 0, 2)

        inf_grid.addWidget(create_info_label("Inference Directory:", "Test image directory"), 1, 0)
        inf_grid.addWidget(self.entry_inf_folder, 1, 1)
        inf_grid.addWidget(btn_browse_inf_dir, 1, 2)

        inf_grid.addWidget(create_info_label("Conf Threshold:", "Minimum prediction score"), 2, 0)
        inf_grid.addWidget(self.spin_inf_conf, 2, 1)

        inf_grid.addWidget(create_info_label("Inference Res:", "Image resolution"), 3, 0)
        inf_grid.addWidget(self.spin_inf_imgsz, 3, 1)

        inf_grid.addWidget(btn_run_inf, 4, 0, 1, 3)
        inf_group.setLayout(inf_grid)

        # Export Setup
        export_group = QGroupBox("One-Click Production Export")
        export_layout = QFormLayout()

        self.entry_export_dir = QLineEdit("exports")
        self.combo_export_format = QComboBox()
        self.combo_export_format.addItems(["onnx", "engine", "openvino", "torchscript", "coreml"])

        btn_run_export = QPushButton("🚀 EXPORT MODEL BACKBONE")
        btn_run_export.setObjectName("primaryBtn")
        btn_run_export.clicked.connect(self.run_model_export)

        export_layout.addRow("Export Target Dir:", self.entry_export_dir)
        export_layout.addRow("Format Engine:", self.combo_export_format)
        export_layout.addRow(btn_run_export)
        export_group.setLayout(export_layout)

        top_row.addWidget(inf_group, stretch=2)
        top_row.addWidget(export_group, stretch=1)
        main_layout.addLayout(top_row)

        # Visual Display
        self.inf_view = ZoomableView()
        main_layout.addWidget(self.inf_view, stretch=1)

        nav_row = QHBoxLayout()
        self.btn_inf_prev = QPushButton("◄ Previous Image")
        self.btn_inf_prev.clicked.connect(self.inf_prev_image)
        self.lbl_inf_counter = QLabel("0 / 0")
        self.lbl_inf_counter.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.btn_inf_next = QPushButton("Next Image ►")
        self.btn_inf_next.clicked.connect(self.inf_next_image)

        nav_row.addWidget(self.btn_inf_prev)
        nav_row.addWidget(self.lbl_inf_counter, stretch=1)
        nav_row.addWidget(self.btn_inf_next)
        main_layout.addLayout(nav_row)

        self.tab_inference.setLayout(main_layout)

    # --- LOGIC & CONTROLLERS ---

    def load_directory(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Image Directory")
        if folder:
            self.image_folder = folder
            valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
            
            self.image_paths = []
            for f in os.listdir(folder):
                if os.path.splitext(f)[1].lower() in valid_exts:
                    self.image_paths.append(os.path.join(folder, f))
            self.image_paths.sort()

            classes_file = os.path.join(folder, "classes.txt")
            if os.path.exists(classes_file):
                try:
                    with open(classes_file, 'r') as f:
                        self.classes = [line.strip() for line in f.readlines() if line.strip()]
                except Exception:
                    self.classes = []

            self.populate_image_list()
            if self.image_paths:
                self.current_idx = 0
                self.load_current_image()

    def set_output_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if folder:
            self.output_folder = folder
            self.lbl_output_folder.setText(f"Output: {os.path.basename(folder)}")

    def populate_image_list(self):
        self.list_images.blockSignals(True)
        self.list_images.clear()
        for img_path in self.image_paths:
            base = os.path.basename(img_path)
            txt_path = os.path.splitext(img_path)[0] + ".txt"
            prefix = "[✓] " if os.path.exists(txt_path) else "[  ] "
            self.list_images.addItem(prefix + base)
        self.list_images.blockSignals(False)

    def load_current_image(self):
        if not self.image_paths or self.current_idx >= len(self.image_paths): return
        path = self.image_paths[self.current_idx]
        img = cv2.imread(path)
        if img is None: return
        self.original_cv_img = img.copy()
        self.display_cv_img = img.copy()

        self.list_images.blockSignals(True)
        self.list_images.setCurrentRow(self.current_idx)
        self.list_images.blockSignals(False)

        txt_exists = os.path.exists(os.path.splitext(path)[0] + ".txt")
        self.lbl_img_status.setText("STATUS: ANNOTATED" if txt_exists else "STATUS: PENDING")
        self.lbl_img_status.setStyleSheet("color: #10B981;" if txt_exists else "color: #D3112E;")

        self.crop_points, self.warp_points = [], []
        self.annotations = []
        self.render_canvas_image()
        self.load_existing_annotations(path)

    def render_canvas_image(self):
        if self.display_cv_img is None: return
        
        self.canvas.blockSignals(True)
        self.table_objects.blockSignals(True)
        self.canvas.clear()

        rgb = np.ascontiguousarray(cv2.cvtColor(self.display_cv_img, cv2.COLOR_BGR2RGB))
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(qimg)

        self.canvas.addPixmap(pix)
        self.canvas.setSceneRect(QRectF(0, 0, w, h))

        for ann in self.annotations:
            self.canvas.addItem(ann['item'])

        self.canvas.blockSignals(False)
        self.table_objects.blockSignals(False)

        self.fit_canvas_to_screen()

    def fit_canvas_to_screen(self):
        if self.canvas.sceneRect().width() > 0:
            self.canvas_view.fitInView(self.canvas.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def jump_to_image(self, row):
        if 0 <= row < len(self.image_paths) and row != self.current_idx:
            self.save_current_annotations()
            self.current_idx = row
            self.load_current_image()

    def prev_image(self):
        if self.current_idx > 0:
            self.save_current_annotations()
            self.current_idx -= 1
            self.load_current_image()

    def next_image(self):
        if self.current_idx < len(self.image_paths) - 1:
            self.save_current_annotations()
            self.current_idx += 1
            self.load_current_image()

    def change_active_mode(self, mode):
        self.canvas.set_draw_mode(mode)
        self.canvas_view.set_interaction_mode(mode)
        self.crop_points, self.warp_points = [], []

    def handle_canvas_point(self, pt):
        pass # Only relevant in Augmentor tab now

    def rotate_fixed(self, angle):
        if self.display_cv_img is None: return
        h, w = self.display_cv_img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        cos, sin = np.abs(M[0, 0]), np.abs(M[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        M[0, 2] += (new_w / 2) - center[0]
        M[1, 2] += (new_h / 2) - center[1]
        self.display_cv_img = cv2.warpAffine(self.display_cv_img, M, (new_w, new_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        self.render_canvas_image()

    def rotate_custom(self):
        try:
            angle = float(self.entry_angle.text())
            self.rotate_fixed(angle)
        except ValueError:
            QMessageBox.critical(self, "Error", "Enter a valid numeric angle.")

    def reset_image(self):
        if self.original_cv_img is not None:
            self.display_cv_img = self.original_cv_img.copy()
            self.crop_points, self.warp_points = [], []
            self.render_canvas_image()

    def handle_new_poly(self, polygon):
        dialog = LabelDialog(self.classes, self.last_label, self)
        if dialog.exec():
            label = dialog.get_label()
            if not label: return
            self.last_label = label
            if label not in self.classes:
                self.classes.append(label)
                self.save_classes_file()

            poly_item = QGraphicsPolygonItem(polygon)
            poly_item.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsMovable | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
            self.canvas.addItem(poly_item)

            shape_type = self.combo_mode.currentText()
            self.annotations.append({'item': poly_item, 'label': label, 'type': shape_type})

            self.table_objects.blockSignals(True)
            row = self.table_objects.rowCount()
            self.table_objects.insertRow(row)
            self.table_objects.setItem(row, 0, QTableWidgetItem(label))
            self.table_objects.setItem(row, 1, QTableWidgetItem(shape_type))
            self.table_objects.blockSignals(False)
            
            self.update_annotation_colors()
            self.save_current_annotations()

    def load_existing_annotations(self, img_path):
        self.annotations = []
        self.table_objects.blockSignals(True)
        self.canvas.blockSignals(True)
        self.table_objects.setRowCount(0)
        
        txt_path = os.path.splitext(img_path)[0] + ".txt"
        if os.path.exists(txt_path) and self.classes and self.display_cv_img is not None:
            h, w = self.display_cv_img.shape[:2]
            try:
                with open(txt_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) < 3: continue
                        cls_id = int(parts[0])
                        if cls_id >= len(self.classes): continue
                        label = self.classes[cls_id]
                        pts = [QPointF(float(parts[i]) * w, float(parts[i+1]) * h) for i in range(1, len(parts), 2)]
                        poly_item = QGraphicsPolygonItem(QPolygonF(pts))
                        poly_item.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsMovable | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
                        self.canvas.addItem(poly_item)
                        shape_type = "Rectangle" if len(pts) == 4 else "Polygon"
                        self.annotations.append({'item': poly_item, 'label': label, 'type': shape_type})

                        row = self.table_objects.rowCount()
                        self.table_objects.insertRow(row)
                        self.table_objects.setItem(row, 0, QTableWidgetItem(label))
                        self.table_objects.setItem(row, 1, QTableWidgetItem(shape_type))
            except Exception as e:
                print(f"Error loading annotations: {e}")

        self.update_annotation_colors()
        self.table_objects.blockSignals(False)
        self.canvas.blockSignals(False)

    def save_current_annotations(self):
        if not self.image_paths or self.display_cv_img is None or self.current_idx >= len(self.image_paths): return
        img_path = self.image_paths[self.current_idx]
        txt_path = os.path.splitext(img_path)[0] + ".txt"

        if not self.annotations:
            if os.path.exists(txt_path): os.remove(txt_path)
            self.update_single_list_status()
            return

        h, w = self.display_cv_img.shape[:2]
        with open(txt_path, 'w') as f:
            for ann in self.annotations:
                cls_id = self.classes.index(ann['label']) if ann['label'] in self.classes else 0
                poly = ann['item'].mapToScene(ann['item'].polygon())
                coords = [f"{max(0.0, min(1.0, poly.at(i).x() / w)):.6f} {max(0.0, min(1.0, poly.at(i).y() / h)):.6f}" for i in range(poly.count())]
                f.write(f"{cls_id} " + " ".join(coords) + "\n")

        self.update_single_list_status()

    def update_single_list_status(self):
        if not self.image_paths or self.current_idx >= len(self.image_paths): return
        img_path = self.image_paths[self.current_idx]
        base = os.path.basename(img_path)
        txt_path = os.path.splitext(img_path)[0] + ".txt"
        prefix = "[✓] " if os.path.exists(txt_path) else "[  ] "
        item = self.list_images.item(self.current_idx)
        if item:
            item.setText(prefix + base)

    def save_classes_file(self):
        if self.image_folder:
            with open(os.path.join(self.image_folder, "classes.txt"), 'w') as f:
                for c in self.classes: f.write(f"{c}\n")

    def copy_previous_frame_shapes(self):
        if self.current_idx > 0 and self.image_paths:
            prev_path = self.image_paths[self.current_idx - 1]
            self.load_existing_annotations(prev_path)
            self.save_current_annotations()
        else:
            QMessageBox.warning(self, "Unavailable", "No previous image available to copy annotations from.")

    def load_ai_model(self):
        if not HAS_YOLO:
            QMessageBox.critical(self, "Error", "Ultralytics is not installed.")
            return
        path, _ = QFileDialog.getOpenFileName(self, "Load YOLO AI Model", "", "PyTorch Weights (*.pt)")
        if path:
            self.ai_model = YOLO(path)
            self.btn_run_ai.setEnabled(True)
            QMessageBox.information(self, "AI Model Loaded", f"Loaded model: {os.path.basename(path)}")

    def run_ai_autolabel(self):
        if not self.ai_model or not self.image_paths: return
        img_path = self.image_paths[self.current_idx]
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            results = self.ai_model.predict(img_path, conf=self.spin_ai_conf.value(), verbose=False)
            if not results or len(results[0].boxes) == 0:
                QApplication.restoreOverrideCursor()
                QMessageBox.information(self, "AI Assist", "No objects detected at current confidence threshold.")
                return

            if results[0].masks is not None:
                for mask, box in zip(results[0].masks.xy, results[0].boxes):
                    cls_id = int(box.cls[0])
                    label = self.ai_model.names[cls_id]
                    if label not in self.classes:
                        self.classes.append(label)
                        self.save_classes_file()
                    pts = [QPointF(pt[0], pt[1]) for pt in mask]
                    poly_item = QGraphicsPolygonItem(QPolygonF(pts))
                    poly_item.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsMovable | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
                    self.canvas.addItem(poly_item)
                    self.annotations.append({'item': poly_item, 'label': label, 'type': "AI Polygon"})
                    row = self.table_objects.rowCount()
                    self.table_objects.insertRow(row)
                    self.table_objects.setItem(row, 0, QTableWidgetItem(label))
                    self.table_objects.setItem(row, 1, QTableWidgetItem("AI Polygon"))
            else:
                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    label = self.ai_model.names[cls_id]
                    if label not in self.classes:
                        self.classes.append(label)
                        self.save_classes_file()

                    x1, y1, x2, y2 = map(float, box.xyxy[0])
                    pts = [QPointF(x1, y1), QPointF(x2, y1), QPointF(x2, y2), QPointF(x1, y2)]
                    poly_item = QGraphicsPolygonItem(QPolygonF(pts))
                    poly_item.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsMovable | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
                    self.canvas.addItem(poly_item)

                    self.annotations.append({'item': poly_item, 'label': label, 'type': "AI Rectangle"})
                    row = self.table_objects.rowCount()
                    self.table_objects.insertRow(row)
                    self.table_objects.setItem(row, 0, QTableWidgetItem(label))
                    self.table_objects.setItem(row, 1, QTableWidgetItem("AI Rectangle"))

            self.update_annotation_colors()
            self.save_current_annotations()
            QApplication.restoreOverrideCursor()
            QMessageBox.information(self, "AI Success", f"Successfully auto-labeled {len(results[0].boxes)} object(s).")
        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "AI Error", f"An error occurred during auto-labeling:\n{str(e)}")

    def sync_table_selection(self):
        self.canvas.blockSignals(True)
        self.canvas.clearSelection()
        row = self.table_objects.currentRow()
        if 0 <= row < len(self.annotations):
            self.annotations[row]['item'].setSelected(True)
        
        self.update_annotation_colors()
        self.canvas.blockSignals(False)

    def sync_canvas_selection(self):
        self.table_objects.blockSignals(True)
        self.table_objects.clearSelection()
        selected = self.canvas.selectedItems()
        if selected:
            target = selected[0]
            for idx, ann in enumerate(self.annotations):
                if ann['item'] == target:
                    self.table_objects.selectRow(idx)
                    break
        
        self.update_annotation_colors()
        self.table_objects.blockSignals(False)

    def ann_delete_selected(self):
        row = self.table_objects.currentRow()
        if 0 <= row < len(self.annotations):
            item = self.annotations.pop(row)['item']
            self.canvas.removeItem(item)
            self.table_objects.removeRow(row)
            self.update_annotation_colors()
            self.save_current_annotations()

    def run_health_check(self):
        if not self.image_folder:
            QMessageBox.information(self, "Health Check", "Please load a dataset folder first.")
            return

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        unannotated, orphaned, overlap_issues = [], [], []
        images = [f for f in os.listdir(self.image_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
        txts = [f for f in os.listdir(self.image_folder) if f.lower().endswith('.txt') and f != "classes.txt"]

        for img in images:
            if os.path.splitext(img)[0] + ".txt" not in txts: unannotated.append(img)
        for txt in txts:
            if not any(img.startswith(os.path.splitext(txt)[0]) for img in images): orphaned.append(txt)
            else:
                try:
                    with open(os.path.join(self.image_folder, txt), 'r') as f:
                        lines = [line.strip().split() for line in f.readlines() if line.strip()]
                    boxes = []
                    for pts in lines:
                        if len(pts) > 4:
                            xs, ys = [float(x) for x in pts[1::2]], [float(y) for y in pts[2::2]]
                            boxes.append([min(xs), min(ys), max(xs), max(ys)])
                    for i in range(len(boxes)):
                        for j in range(i+1, len(boxes)):
                            b1, b2 = boxes[i], boxes[j]
                            x_left, y_top, x_right, y_bottom = max(b1[0], b2[0]), max(b1[1], b2[1]), min(b1[2], b2[2]), min(b1[3], b2[3])
                            if x_right < x_left or y_bottom < y_top: continue
                            inter_area = (x_right - x_left) * (y_bottom - y_top)
                            iou = inter_area / float(((b1[2]-b1[0])*(b1[3]-b1[1])) + ((b2[2]-b2[0])*(b2[3]-b2[1])) - inter_area)
                            if iou > 0.90: overlap_issues.append(f"{txt} (IoU > 90%)")
                except Exception: pass

        QApplication.restoreOverrideCursor()
        msg = f"🩺 Dataset QA Health Report:\n\nUnannotated Images: {len(unannotated)}\nOrphaned Label Files: {len(orphaned)}\nOverlapping Polygons/Boxes (Duplicates): {len(overlap_issues)}\n"
        if unannotated: msg += f"\nMissing Annotations (Sample):\n{unannotated[:3]}\n"
        if overlap_issues: msg += f"\nHigh IoU Overlaps:\n{list(set(overlap_issues))[:3]}"
        QMessageBox.information(self, "Health Check", msg)

    def show_dataset_analytics(self):
        if not self.image_paths:
            return QMessageBox.information(self, "Analytics", "Load a dataset first.")
        counts = {}
        for img in self.image_paths:
            txt_path = os.path.splitext(img)[0] + ".txt"
            if os.path.exists(txt_path):
                with open(txt_path, 'r') as f:
                    for line in f:
                        if parts := line.strip().split():
                            cls_id = int(parts[0])
                            if cls_id < len(self.classes):
                                label = self.classes[cls_id]
                                counts[label] = counts.get(label, 0) + 1
        if not counts:
            return QMessageBox.information(self, "Analytics", "No objects annotated yet.")

        dialog = QDialog(self)
        dialog.setWindowTitle("Dataset Class Distribution")
        dialog.setMinimumSize(450, 300)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("Current Annotation Totals:"))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner_widget = QWidget()
        inner_layout = QVBoxLayout(inner_widget)
        max_count = max(counts.values())
        for label, count in sorted(counts.items(), key=lambda x: x[1], reverse=True):
            row = QHBoxLayout()
            lbl = QLabel(f"{label} ({count})")
            lbl.setFixedWidth(120)
            bar = QProgressBar()
            bar.setRange(0, max_count)
            bar.setValue(count)
            bar.setTextVisible(False)
            bar.setFixedHeight(15)
            row.addWidget(lbl)
            row.addWidget(bar)
            inner_layout.addLayout(row)
        inner_layout.addStretch()
        scroll.setWidget(inner_widget)
        layout.addWidget(scroll)
        dialog.exec()

    def export_and_split_dataset(self):
        if not self.image_paths: return
        dialog = SplitConfigDialog(self)
        if not dialog.exec(): return
        train_r, val_r, test_r = dialog.get_ratios()
        export_fmt = dialog.get_format()

        out_dir = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if not out_dir: return

        data = [(img, os.path.splitext(img)[0] + ".txt") for img in self.image_paths if os.path.exists(os.path.splitext(img)[0] + ".txt")]
        if not data:
            return QMessageBox.warning(self, "No Annotations", "No annotated files found to split.")

        random.shuffle(data)

        t_idx = int(len(data) * train_r)
        v_idx = t_idx + int(len(data) * val_r)
        splits = {'train': data[:t_idx], 'val': data[t_idx:v_idx], 'test': data[v_idx:]}

        for split_name, files in splits.items():
            img_dir = os.path.join(out_dir, split_name, 'images')
            lbl_dir = os.path.join(out_dir, split_name, 'labels')
            os.makedirs(img_dir, exist_ok=True); os.makedirs(lbl_dir, exist_ok=True)

            for img_path, txt_path in files:
                shutil.copy2(img_path, os.path.join(img_dir, os.path.basename(img_path)))
                dst_txt = os.path.join(lbl_dir, os.path.basename(txt_path))
                if export_fmt == "Segmentation":
                    if os.path.exists(txt_path):
                        shutil.copy2(txt_path, dst_txt)
                else:
                    if os.path.exists(txt_path):
                        with open(txt_path, 'r') as f_in, open(dst_txt, 'w') as f_out:
                            for line in f_in:
                                parts = line.strip().split()
                                if len(parts) < 3: continue
                                class_id, coords = parts[0], [float(x) for x in parts[1:]]
                                xs, ys = coords[0::2], coords[1::2]
                                min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
                                f_out.write(f"{class_id} {(min_x + max_x) / 2.0:.6f} {(min_y + max_y) / 2.0:.6f} {max_x - min_x:.6f} {max_y - min_y:.6f}\n")

        with open(os.path.join(out_dir, "data.yaml"), 'w') as f:
            f.write(f"path: {os.path.abspath(out_dir).replace(chr(92), '/')}\n")
            f.write("train: train/images\nval: val/images\ntest: test/images\n\nnames:\n")
            for idx, c in enumerate(self.classes):
                f.write(f"  {idx}: {c}\n")

        QMessageBox.information(self, "Export Complete", f"Exported dataset successfully to:\n{out_dir}")

# --- BATCH RESIZER LOGIC (KILOSCALE) ---
    def resizer_add_files(self, *args):
        files, _ = QFileDialog.getOpenFileNames(self, "Select Images", "", "Images (*.jpg *.jpeg *.png *.webp *.bmp)")
        for f in files:
            if f not in self.resizer_queue: self.resizer_queue.append(f)
        self.resizer_update_queue_ui()

    def resizer_add_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Folder")
        if not folder: return
        exts = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')
        if self.chk_recursive.isChecked():
            for r, _, fs in os.walk(folder):
                for f in fs:
                    if f.lower().endswith(exts):
                        p = os.path.join(r, f)
                        if p not in self.resizer_queue: self.resizer_queue.append(p)
        else:
            for f in os.listdir(folder):
                p = os.path.join(folder, f)
                if os.path.isfile(p) and f.lower().endswith(exts):
                    if p not in self.resizer_queue: self.resizer_queue.append(p)
        self.resizer_update_queue_ui()

    def resizer_clear_queue(self):
        self.resizer_queue.clear()
        self.resizer_update_queue_ui()

    def resizer_update_queue_ui(self):
        self.list_resizer_queue.clear()
        for f in self.resizer_queue:
            self.list_resizer_queue.addItem(os.path.basename(f))
        self.lbl_queue_count.setText(f"{len(self.resizer_queue)} files in queue")

    def resizer_update_preview(self):
        row = self.list_resizer_queue.currentRow()
        if row < 0 or row >= len(self.resizer_queue): return
        path = self.resizer_queue[row]

        try:
            with Image.open(path) as img:
                orig_w, orig_h = img.size
                orig_kb = round(os.path.getsize(path) / 1024, 1)

                dpi = float(self.entry_dpi.text()) if self.entry_dpi.text() else 300.0
                target_w, target_h = orig_w, orig_h

                if self.chk_enable_dim.isChecked():
                    unit = self.combo_unit.currentText()
                    raw_w, raw_h = self.entry_resize_w.text().strip(), self.entry_resize_h.text().strip()

                    def to_px(val_str):
                        if not val_str: return None
                        v = float(val_str)
                        return int(round(v if unit == "px" else (v * self.unit_to_inches[unit]) * dpi))

                    calc_w, calc_h = to_px(raw_w), to_px(raw_h)
                    if self.chk_aspect_ratio.isChecked():
                        aspect = orig_w / orig_h
                        if calc_w and not calc_h: calc_h = int(round(calc_w / aspect))
                        elif calc_h and not calc_w: calc_w = int(round(calc_h * aspect))
                    target_w = calc_w or orig_w
                    target_h = calc_h or orig_h

                rot = int(self.combo_resizer_rotate.currentText().replace("°", ""))
                if rot in (90, 270): target_w, target_h = target_h, target_w

                pix = QPixmap(path).scaled(240, 140, Qt.AspectRatioMode.KeepAspectRatio)
                self.preview_resizer_view.set_image(pix)

                self.lbl_resizer_details.setText(f"Predicted Output: {target_w}x{target_h} px | {dpi:.0f} DPI | Orig: {orig_kb} KB")
        except Exception as e:
            self.lbl_resizer_details.setText(f"Preview Error: {str(e)}")

    def resizer_process_batch(self):
        if not self.resizer_queue: return
        out_dir = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if not out_dir: return

        total = len(self.resizer_queue)
        self.progress_resizer.setRange(0, total)
        dpi = float(self.entry_dpi.text()) if self.entry_dpi.text() else 300.0

        for idx, file_path in enumerate(self.resizer_queue):
            try:
                with Image.open(file_path) as img:
                    orig_w, orig_h = img.size
                    if self.chk_enable_dim.isChecked():
                        unit = self.combo_unit.currentText()
                        raw_w, raw_h = self.entry_resize_w.text().strip(), self.entry_resize_h.text().strip()

                        def to_px(val_str):
                            if not val_str: return None
                            v = float(val_str)
                            return int(round(v if unit == "px" else (v * self.unit_to_inches[unit]) * dpi))

                        target_w, target_h = to_px(raw_w), to_px(raw_h)
                        if self.chk_aspect_ratio.isChecked():
                            aspect = orig_w / orig_h
                            if target_w and not target_h: target_h = int(round(target_w / aspect))
                            elif target_h and not target_w: target_w = int(round(target_h * aspect))

                        target_w = target_w or orig_w
                        target_h = target_h or orig_h
                        img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)

                    rot = int(self.combo_resizer_rotate.currentText().replace("°", ""))
                    if rot > 0: img = img.rotate(-rot, expand=True)

                    fmt_choice = self.combo_resizer_format.currentText()
                    base_name, orig_ext = os.path.splitext(os.path.basename(file_path))
                    ext = orig_ext if fmt_choice == "Match Original" else f".{fmt_choice.lower()}"
                    save_fmt = img.format or "JPEG" if fmt_choice == "Match Original" else fmt_choice

                    out_path = os.path.join(out_dir, f"{base_name}_scaled{ext}")

                    if save_fmt.upper() in ["JPEG", "JPG"] and img.mode in ("RGBA", "P"):
                        img = img.convert("RGB")

                    if self.chk_enable_comp.isChecked():
                        target_bytes = float(self.entry_target_kb.text()) * 1024
                        low, high, best_q = 5, 95, 5
                        while low <= high:
                            mid = (low + high) // 2
                            img.save(out_path, format=save_fmt, quality=mid, dpi=(dpi, dpi))
                            if os.path.getsize(out_path) <= target_bytes:
                                best_q = mid
                                low = mid + 1
                            else: high = mid - 1
                        img.save(out_path, format=save_fmt, quality=best_q, dpi=(dpi, dpi))
                    else:
                        img.save(out_path, format=save_fmt, dpi=(dpi, dpi))

            except Exception as e:
                print(f"Resizer Error: {e}")
            self.progress_resizer.setValue(idx + 1)

        QMessageBox.information(self, "Export Complete", f"Batch process finished. Exported {total} images.")

    # --- TILE SPLITTER LOGIC ---
    def update_splitter_grid_modes(self):
        n = self.spin_split_parts.value()
        options = []
        for r in range(1, n + 1):
            if n % r == 0:
                c = n // r
                options.append(f"{r} Rows x {c} Cols")
        self.combo_grid_mode.clear()
        self.combo_grid_mode.addItems(options)

    def process_image_splitting(self):
        in_path = self.entry_split_in.text().strip()
        out_path = self.entry_split_out.text().strip()

        if not in_path or not os.path.exists(in_path) or not out_path:
            QMessageBox.warning(self, "Error", "Specify valid Input and Output directories.")
            return

        n_parts = self.spin_split_parts.value()
        mode_str = self.combo_grid_mode.currentText()
        rows = int(mode_str.split(" Rows")[0])
        cols = int(mode_str.split("x ")[1].split(" Cols")[0])

        exts = ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp')
        files = []
        for ext in exts:
            files.extend(glob.glob(os.path.join(in_path, ext)))

        if not files:
            QMessageBox.warning(self, "No Images", "No images found in input folder.")
            return

        use_subfolders = self.chk_subfolders.isChecked()
        pad_len = len(str(n_parts))
        created_count = 0

        for img_path in files:
            img = cv2.imread(img_path)
            if img is None: continue
            h, w = img.shape[:2]
            tile_h, tile_w = h // rows, w // cols
            base_name, ext = os.path.splitext(os.path.basename(img_path))

            part_idx = 1
            for r in range(rows):
                for c in range(cols):
                    y1, y2 = r * tile_h, (r + 1) * tile_h if r < rows - 1 else h
                    x1, x2 = c * tile_w, (c + 1) * tile_w if c < cols - 1 else w
                    tile = img[y1:y2, x1:x2]

                    str_idx = str(part_idx).zfill(pad_len)
                    if use_subfolders:
                        sub = os.path.join(out_path, f"part_{str_idx}")
                        os.makedirs(sub, exist_ok=True)
                        save_p = os.path.join(sub, f"{base_name}_part_{str_idx}{ext}")
                    else:
                        save_p = os.path.join(out_path, f"{base_name}_part_{str_idx}{ext}")

                    cv2.imwrite(save_p, tile)
                    part_idx += 1
                    created_count += 1

        QMessageBox.information(self, "Splitting Success", f"Split {len(files)} images into {created_count} tile parts.")

    # --- SYNTHETIC AUGMENTATION SIMULATION & GENERATION ---
    def aug_load_input(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Input Directory")
        if folder:
            self.aug_entry_in.setText(folder)
            valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
            paths = set()
            for f in os.listdir(folder):
                if os.path.splitext(f)[1].lower() in valid_exts:
                    paths.add(os.path.normpath(os.path.join(folder, f)))
            self.aug_image_paths = sorted(list(paths))
            self.aug_update_status()

    def aug_load_output(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if folder:
            self.aug_entry_out.setText(folder)

    def aug_update_status(self):
        tot = len(self.aug_image_paths)
        comp = len(self.aug_history)
        self.aug_lbl_status.setText(f"Total Images: {tot} | Enriched: {comp}")

    def get_aug_image(self, img):
        b_min, b_max = self.aug_b_min.value(), self.aug_b_max.value()
        c_min, c_max = self.aug_c_min.value(), self.aug_c_max.value()
        r_min, r_max = self.aug_r_min.value(), self.aug_r_max.value()
        l_min, l_max = self.aug_l_min.value(), self.aug_l_max.value()
        w_min, w_max = self.aug_w_min.value(), self.aug_w_max.value()

        h, w = img.shape[:2]

        alpha = random.uniform(c_min, c_max)
        beta = random.uniform(b_min, b_max)
        img_aug = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

        inv_gamma = 1.0 / random.uniform(l_min, l_max)
        table = np.array([((val / 255.0) ** inv_gamma) * 255 for val in np.arange(0, 256)]).astype("uint8")
        img_aug = cv2.LUT(img_aug, table)

        if w_max > 0:
            wp = random.uniform(w_min, w_max) / 100.0
            dx, dy = w * wp, h * wp
            pts1 = np.float32([[0,0], [w,0], [w,h], [0,h]])
            pts2 = np.float32([
                [random.uniform(-dx, dx), random.uniform(-dy, dy)],
                [w + random.uniform(-dx, dx), random.uniform(-dy, dy)],
                [w + random.uniform(-dx, dx), h + random.uniform(-dy, dy)],
                [random.uniform(-dx, dx), h + random.uniform(-dy, dy)]
            ])
            img_aug = cv2.warpPerspective(img_aug, cv2.getPerspectiveTransform(pts1, pts2), (w, h), borderMode=cv2.BORDER_REPLICATE)

        M = cv2.getRotationMatrix2D((w//2, h//2), random.uniform(r_min, r_max), 1.0)
        img_aug = cv2.warpAffine(img_aug, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        return img_aug

    def run_aug_preview(self):
        if not self.aug_image_paths:
            QMessageBox.information(self, "Preview", "Load an input dataset folder first.")
            return

        img = cv2.imread(random.choice(self.aug_image_paths))
        if img is None: return
        
        self.aug_original_cv_img = img.copy()
        img_aug = self.get_aug_image(img)
        self.aug_display_cv_img = img_aug
        
        self.render_aug_canvas()

    def generate_synthetic_dataset(self):
        out_dir = self.aug_entry_out.text().strip()
        if not self.aug_image_paths or not out_dir:
            QMessageBox.warning(self, "Error", "Ensure input and output directories are set.")
            return
            
        os.makedirs(out_dir, exist_ok=True)
        count = self.spin_aug_gen_count.value()

        for path in self.aug_image_paths:
            img = cv2.imread(path)
            if img is None: continue
            
            base_name = os.path.splitext(os.path.basename(path))[0]
            for i in range(count):
                img_aug = self.get_aug_image(img)
                cv2.imwrite(os.path.join(out_dir, f"{base_name}_aug_{i+1}.jpg"), img_aug)
            
            self.aug_history.add(path)
            
        self.aug_update_status()
        QMessageBox.information(self, "Success", f"Batch enrichment completed for {len(self.aug_image_paths)} images.")

    def start_automl_tuning(self):
        data_yaml = self.data_yaml_input.text().strip()
        if not os.path.exists(data_yaml):
            QMessageBox.critical(self, "Error", "Data YAML file path does not exist.")
            return
        params = {
            "model_path": self.model_combo.currentText().strip(),
            "data_yaml": data_yaml,
            "project": self.project_dir_input.text().strip(),
            "name": self.run_name_input.text().strip() + "_tune",
            "epochs": self.epochs_input.value(),
            "optimizer": self.optimizer_combo.currentText()
        }
        self.console_log.clear()
        self.tabs.setCurrentIndex(5)
        self.tuner_thread = YoloTunerThread(params)
        self.tuner_thread.log_signal.connect(self.append_log)
        self.tuner_thread.finished_signal.connect(self.apply_automl_results)
        self.tuner_thread.error_signal.connect(lambda err: QMessageBox.critical(self, "AutoML Error", str(err)))
        self.tuner_thread.start()

    def apply_automl_results(self, best_params):
        if 'lr0' in best_params: self.lr0_input.setValue(float(best_params['lr0']))
        if 'lrf' in best_params: self.lrf_input.setValue(float(best_params['lrf']))
        QMessageBox.information(self, "AutoML Complete", "Optimal hyperparameters applied to controls.")
        self.tabs.setCurrentIndex(4)

    def start_training(self):
        data_yaml = self.data_yaml_input.text().strip()
        if not os.path.exists(data_yaml):
            QMessageBox.critical(self, "Error", f"YAML file path does not exist:\n{data_yaml}")
            return

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        params = {
            "model_path": self.model_combo.currentText().strip(),
            "data_yaml": data_yaml,
            "project": self.project_dir_input.text().strip(),
            "name": self.run_name_input.text().strip(),
            "epochs": self.epochs_input.value(),
            "imgsz": self.imgsz_input.value(),
            "batch": self.batch_input.value(),
            "workers": self.workers_input.value(),
            "optimizer": self.optimizer_combo.currentText(),
            "lr0": self.lr0_input.value(),
            "lrf": self.lrf_input.value(),
            "close_mosaic": self.close_mosaic_input.value(),
            "device": device
        }

        self.console_log.clear()
        self.lbl_train_status.setText("Status: Initializing YOLO Session...")
        self.bar_train_progress.setValue(0)
        self.btn_stop_train.setEnabled(True)
        self.tabs.setCurrentIndex(5)

        self.trainer_thread = YoloTrainerThread(params)
        self.trainer_thread.log_signal.connect(self.append_log)
        self.trainer_thread.progress_signal.connect(self.update_train_progress)
        self.trainer_thread.finished_signal.connect(self.training_finished)
        self.trainer_thread.stopped_signal.connect(self.training_stopped)
        self.trainer_thread.error_signal.connect(lambda err: QMessageBox.critical(self, "Training Error", err))
        self.trainer_thread.start()

    def stop_training(self):
        if hasattr(self, 'trainer_thread') and self.trainer_thread.isRunning():
            self.lbl_train_status.setText("Status: Halting Training...")
            self.btn_stop_train.setEnabled(False)
            self.trainer_thread.stop()

    def update_train_progress(self, percent, status_txt, plot_path):
        self.bar_train_progress.setValue(percent)
        self.lbl_train_status.setText(f"Status: {status_txt}")
        if plot_path and os.path.exists(plot_path):
            self.view_loss_plot.set_image(QPixmap(plot_path))

    def append_log(self, text):
        cursor = self.console_log.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(text)
        self.console_log.setTextCursor(cursor)

    def training_stopped(self):
        self.lbl_train_status.setText("Status: Training Stopped")
        self.btn_stop_train.setEnabled(False)

    def training_finished(self, data):
        self.lbl_train_status.setText("Status: Training Complete")
        self.bar_train_progress.setValue(100)
        self.btn_stop_train.setEnabled(False)
        save_dir = data["save_dir"]

        def load_metric(view, patterns):
            if isinstance(patterns, str): patterns = [patterns]
            for pat in patterns:
                matches = glob.glob(os.path.join(save_dir, pat))
                if matches and os.path.exists(matches[0]):
                    view.set_image(QPixmap(matches[0]))
                    break

        load_metric(self.view_loss_plot, ["results.png", "live_loss_plot.png"])
        load_metric(self.view_confusion_plot, ["confusion_matrix.png", "*confusion_matrix*.png"])
        load_metric(self.view_f1_plot, ["F1_curve.png", "*F1_curve.png", "BoxF1_curve.png"])
        load_metric(self.view_pr_plot, ["PR_curve.png", "*PR_curve.png", "BoxPR_curve.png"])
        load_metric(self.view_val_batch, ["val_batch0_pred.jpg", "val_batch0_labels.jpg"])

    def init_inference(self):
        if not HAS_YOLO: return QMessageBox.critical(self, "Error", "Ultralytics is not installed.")
        weights, folder = self.entry_inf_weights.text().strip(), self.entry_inf_folder.text().strip()
        if not os.path.exists(weights) or not os.path.exists(folder): return QMessageBox.critical(self, "Error", "Ensure weights and inference folder paths are valid.")
        self.inf_model = YOLO(weights); exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
        self.inf_image_paths = sorted([os.path.normpath(os.path.join(folder, f)) for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in exts])
        if self.inf_image_paths: self.inf_current_idx = 0; self.update_inference_display()

    def update_inference_display(self):
        if not self.inf_model or not self.inf_image_paths: return
        path = self.inf_image_paths[self.inf_current_idx]
        self.lbl_inf_counter.setText(f"{self.inf_current_idx + 1} / {len(self.inf_image_paths)} - {os.path.basename(path)}")
        results = self.inf_model.predict(path, imgsz=self.spin_inf_imgsz.value(), conf=self.spin_inf_conf.value(), verbose=False)
        frame = results[0].plot()
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)); h, w, ch = rgb.shape
        self.inf_view.set_image(QPixmap.fromImage(QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)))

    def inf_next_image(self):
        if self.inf_image_paths: self.inf_current_idx = (self.inf_current_idx + 1) % len(self.inf_image_paths); self.update_inference_display()

    def inf_prev_image(self):
        if self.inf_image_paths: self.inf_current_idx = (self.inf_current_idx - 1 + len(self.inf_image_paths)) % len(self.inf_image_paths); self.update_inference_display()

    def run_model_export(self):
        weights, out_dir, fmt = self.entry_inf_weights.text().strip(), self.entry_export_dir.text().strip(), self.combo_export_format.currentText()
        if not os.path.exists(weights): return QMessageBox.critical(self, "Error", "Select a valid weights file first.")
        self.export_thread = ExportThread(weights, fmt, out_dir); self.export_thread.finished_signal.connect(lambda p: QMessageBox.information(self, "Export Success", f"Model exported to:\n{p}")); self.export_thread.error_signal.connect(lambda e: QMessageBox.critical(self, "Export Error", e)); self.export_thread.start()

def main():
    app = QApplication(sys.argv)
    try: ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('visimac.studio.engine.1.0')
    except Exception: pass
    
    # Absolute path fix for global application/taskbar icon
    script_dir = os.path.dirname(os.path.abspath(__file__))
    icon_path = os.path.join(script_dir, "VisiMac-Studio-icon.png")
    app.setWindowIcon(QIcon(icon_path))
    
    window = VisiMacStudio()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
