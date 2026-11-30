"""
ui.py
=====
PyQt6 + PyQtGraph användargränssnitt för realtidslyssning på passiva delningsfilter.
Stöder både gemensam global impedans och individuell impedans per väg.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QDragEnterEvent, QDropEvent
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from audio_engine import SAMPLE_RATE, AudioEngine, AudioLoadError
from filter_core import (
    MAX_COMPONENTS_PER_WAY,
    MAX_IMPEDANCE_OHM,
    MIN_IMPEDANCE_OHM,
    WAYS,
    Crossover,
    lpad_resistors,
    parse_decimal,
    snap_to_e12,
)

WAY_TITLES = {"bas": "Bas", "mellan": "Mellanregister", "diskant": "Diskant"}
WAY_COLORS = {
    "bas": "#4EA8DE",
    "mellan": "#52B788",
    "diskant": "#F4A261",
    "summa": "#FFFFFF",
}

COMPONENT_ADD_OPTIONS = [
    ("Serie L (Lågpass)", "serie_L"),
    ("Parallell C (Lågpass)", "parallell_C"),
    ("Serie C (Högpass)", "serie_C"),
    ("Parallell L (Högpass)", "parallell_L"),
    ("Serie R (Dämpning)", "serie_R"),
    ("L-pad (Dämpning dB)", "l_pad"),
    ("Notch RLC parallell", "notch_rlc"),
]


class ClickableValueLabel(QLabel):
    double_clicked = pyqtSignal()

    def mouseDoubleClickEvent(self, event) -> None:
        self.double_clicked.emit()
        super().mouseDoubleClickEvent(event)


class LogSliderControl(QWidget):
    value_changed = pyqtSignal(float)

    def __init__(
        self,
        label_prefix: str,
        unit: str,
        min_val: float,
        max_val: float,
        initial: float,
        allow_e12: bool = True,
        linear: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.label_prefix = label_prefix
        self.unit = unit
        self.min_val = min_val
        self.max_val = max_val
        self.linear = linear
        self._value = max(min_val, min(max_val, float(initial)))
        self._block = False

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 1, 0, 1)
        lay.setSpacing(6)

        if label_prefix:
            lbl_name = QLabel(label_prefix)
            lbl_name.setMinimumWidth(26)
            lay.addWidget(lbl_name)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.valueChanged.connect(self._on_slider)
        lay.addWidget(self.slider, stretch=1)

        self.val_label = ClickableValueLabel()
        self.val_label.setMinimumWidth(78)
        self.val_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.val_label.setToolTip("Dubbelklicka för att skriva in ett exakt värde")
        self.val_label.setStyleSheet("color: #E2E8F0; font-weight: bold;")
        self.val_label.double_clicked.connect(self._on_double_click)
        lay.addWidget(self.val_label)

        self.snap_chk: QCheckBox | None = None
        if allow_e12:
            self.snap_chk = QCheckBox("E12")
            self.snap_chk.setChecked(True)
            self.snap_chk.setToolTip("Snäpp till E12-serien")
            self.snap_chk.toggled.connect(self._on_snap_toggled)
            lay.addWidget(self.snap_chk)

        self._sync_ui_from_value()

    def value(self) -> float:
        return self._value

    def set_value(self, val: float) -> None:
        self._value = max(self.min_val, min(self.max_val, float(val)))
        self._sync_ui_from_value()

    def _pos_to_val(self, pos: int) -> float:
        t = pos / 1000.0
        if self.linear:
            return self.min_val + t * (self.max_val - self.min_val)
        return self.min_val * ((self.max_val / self.min_val) ** t)

    def _val_to_pos(self, val: float) -> int:
        v = max(self.min_val, min(self.max_val, val))
        if self.linear:
            t = (v - self.min_val) / max(1e-9, (self.max_val - self.min_val))
        else:
            t = math.log(v / self.min_val) / math.log(self.max_val / self.min_val)
        return int(round(max(0.0, min(1.0, t)) * 1000.0))

    def _sync_ui_from_value(self) -> None:
        self._block = True
        self.slider.setValue(self._val_to_pos(self._value))
        self.val_label.setText(f"{self._value:.3g} {self.unit}")
        self._block = False

    def _on_slider(self, pos: int) -> None:
        if self._block:
            return
        v = self._pos_to_val(pos)
        if self.snap_chk is not None and self.snap_chk.isChecked():
            v = snap_to_e12(v, min_val=self.min_val, max_val=self.max_val)
        self._value = max(self.min_val, min(self.max_val, v))
        self.val_label.setText(f"{self._value:.3g} {self.unit}")
        self.value_changed.emit(self._value)

    def _on_snap_toggled(self, checked: bool) -> None:
        if checked:
            v = snap_to_e12(self._value, min_val=self.min_val, max_val=self.max_val)
            if abs(v - self._value) > 1e-6:
                self._value = v
                self._sync_ui_from_value()
                self.value_changed.emit(self._value)

    def _on_double_click(self) -> None:
        txt, ok = QInputDialog.getText(
            self,
            "Exakt komponentvärde",
            f"Ange värde ({self.min_val:g} – {self.max_val:g} {self.unit}):",
            text=f"{self._value:g}",
        )
        if not ok:
            return
        parsed = parse_decimal(txt, default=self._value)
        clamped = max(self.min_val, min(self.max_val, parsed))
        if self.snap_chk is not None:
            self.snap_chk.blockSignals(True)
            self.snap_chk.setChecked(False)
            self.snap_chk.blockSignals(False)
        self._value = clamped
        self._sync_ui_from_value()
        self.value_changed.emit(self._value)


class ComponentRowWidget(QFrame):
    changed = pyqtSignal()
    remove_requested = pyqtSignal(object)

    def __init__(
        self,
        comp: dict[str, Any],
        get_impedance: Callable[[], float],
        show_parasites: bool,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.comp = dict(comp)
        self.get_impedance = get_impedance
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet(
            "ComponentRowWidget { background-color: #1E2530; border: 1px solid #334155; border-radius: 5px; }"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 5, 6, 5)
        root.setSpacing(4)

        top = QHBoxLayout()
        title_map = {
            "serie_L": "Serie L (Spole)",
            "parallell_L": "Parallell L (Spole)",
            "serie_C": "Serie C (Kondensator)",
            "parallell_C": "Parallell C (Kondensator)",
            "serie_R": "Serie R (Motstånd)",
            "l_pad": "L-pad (Dämpning)",
            "notch_rlc": "Notch RLC (Parallell i serie)",
        }
        lbl_title = QLabel(title_map.get(self.comp["typ"], self.comp["typ"]))
        lbl_title.setStyleSheet("font-weight: bold; color: #93C5FD;")
        top.addWidget(lbl_title)
        top.addStretch()

        btn_del = QPushButton("✕")
        btn_del.setFixedSize(22, 22)
        btn_del.setStyleSheet("padding: 0px; font-weight: bold; color: #F87171;")
        btn_del.setToolTip("Ta bort komponent")
        btn_del.clicked.connect(lambda: self.remove_requested.emit(self))
        top.addWidget(btn_del)
        root.addLayout(top)

        self._dcr_edit: QLineEdit | None = None
        self._esr_edit: QLineEdit | None = None
        self._parasite_row = QWidget()
        p_lay = QHBoxLayout(self._parasite_row)
        p_lay.setContentsMargins(0, 0, 0, 0)
        p_lay.setSpacing(6)

        typ = self.comp["typ"]

        if typ in ("serie_L", "parallell_L"):
            s = LogSliderControl("L", "mH", 0.05, 22.0, self.comp.get("varde_mH", 1.0), allow_e12=True)
            s.value_changed.connect(lambda v: self._set_key("varde_mH", v))
            root.addWidget(s)
            self._dcr_edit = self._add_parasite_field(
                p_lay, "DCR (Ω):", self.comp.get("dcr_ohm", 0.0), 0.0, 5.0, "dcr_ohm"
            )

        elif typ in ("serie_C", "parallell_C"):
            s = LogSliderControl("C", "µF", 0.22, 220.0, self.comp.get("varde_uF", 10.0), allow_e12=True)
            s.value_changed.connect(lambda v: self._set_key("varde_uF", v))
            root.addWidget(s)
            self._esr_edit = self._add_parasite_field(
                p_lay, "ESR (Ω):", self.comp.get("esr_ohm", 0.0), 0.0, 2.0, "esr_ohm"
            )

        elif typ == "serie_R":
            s = LogSliderControl("R", "Ω", 0.1, 47.0, self.comp.get("varde_ohm", 2.2), allow_e12=True)
            s.value_changed.connect(lambda v: self._set_key("varde_ohm", v))
            root.addWidget(s)

        elif typ == "l_pad":
            init_db = self.comp.get("dampning_db", 3.0)
            s = LogSliderControl("Dämp", "dB", 0.0, 18.0, init_db, allow_e12=False, linear=True)
            self._lpad_info = QLabel()
            self._lpad_info.setStyleSheet("color: #94A3B8; font-size: 11px;")
            s.value_changed.connect(self._on_lpad_changed)
            root.addWidget(s)
            root.addWidget(self._lpad_info)
            self._update_lpad_label(init_db)

        elif typ == "notch_rlc":
            s_l = LogSliderControl("L", "mH", 0.05, 10.0, self.comp.get("varde_mH", 0.33), allow_e12=True)
            s_c = LogSliderControl("C", "µF", 0.22, 100.0, self.comp.get("varde_uF", 6.8), allow_e12=True)
            s_r = LogSliderControl("R", "Ω", 1.0, 47.0, self.comp.get("varde_ohm", 10.0), allow_e12=True)
            self._notch_info = QLabel()
            self._notch_info.setStyleSheet("color: #94A3B8; font-size: 11px;")

            s_l.value_changed.connect(lambda v: (self._set_key("varde_mH", v), self._update_notch_label()))
            s_c.value_changed.connect(lambda v: (self._set_key("varde_uF", v), self._update_notch_label()))
            s_r.value_changed.connect(lambda v: (self._set_key("varde_ohm", v), self._update_notch_label()))
            root.addWidget(s_l)
            root.addWidget(s_c)
            root.addWidget(s_r)
            root.addWidget(self._notch_info)
            self._update_notch_label()

            self._dcr_edit = self._add_parasite_field(
                p_lay, "DCR:", self.comp.get("dcr_ohm", 0.0), 0.0, 5.0, "dcr_ohm"
            )
            self._esr_edit = self._add_parasite_field(
                p_lay, "ESR:", self.comp.get("esr_ohm", 0.0), 0.0, 2.0, "esr_ohm"
            )

        if p_lay.count() > 0:
            root.addWidget(self._parasite_row)
            self._parasite_row.setVisible(show_parasites)
        else:
            self._parasite_row.setVisible(False)

    def _add_parasite_field(
        self, layout: QHBoxLayout, title: str, initial: float, min_v: float, max_v: float, key: str
    ) -> QLineEdit:
        layout.addWidget(QLabel(title))
        edit = QLineEdit(f"{initial:g}")
        edit.setMaximumWidth(65)
        edit.setToolTip(f"{min_v} till {max_v} ohm (punkt eller komma)")
        edit.editingFinished.connect(lambda: self._on_parasite_edited(edit, min_v, max_v, key))
        layout.addWidget(edit)
        return edit

    def _on_parasite_edited(self, edit: QLineEdit, min_v: float, max_v: float, key: str) -> None:
        val = parse_decimal(edit.text(), default=self.comp.get(key, 0.0))
        val = max(min_v, min(max_v, val))
        edit.setText(f"{val:g}")
        self.comp[key] = val
        self.changed.emit()

    def _set_key(self, key: str, value: float) -> None:
        self.comp[key] = float(value)
        self.changed.emit()

    def _on_lpad_changed(self, db: float) -> None:
        self.comp["dampning_db"] = float(db)
        self._update_lpad_label(db)
        self.changed.emit()

    def _update_lpad_label(self, db: float) -> None:
        r1, r2 = lpad_resistors(db, self.get_impedance())
        r2_str = "∞" if not math.isfinite(r2) else f"{r2:.2f} Ω"
        self._lpad_info.setText(f"R1 serie: {r1:.2f} Ω  |  R2 parallell: {r2_str}")

    def _update_notch_label(self) -> None:
        l_h = self.comp.get("varde_mH", 0.33) * 1e-3
        c_f = self.comp.get("varde_uF", 6.8) * 1e-6
        f0 = 1.0 / (2.0 * math.pi * math.sqrt(l_h * c_f))
        self._notch_info.setText(f"Notch centrumfrekvens f0: {f0:.0f} Hz")

    def refresh_for_impedance(self) -> None:
        if self.comp["typ"] == "l_pad":
            self._update_lpad_label(self.comp.get("dampning_db", 3.0))

    def set_parasites_visible(self, visible: bool) -> None:
        if self._dcr_edit is not None or self._esr_edit is not None:
            self._parasite_row.setVisible(visible)


class WayPanel(QGroupBox):
    way_changed = pyqtSignal(str)
    gain_changed = pyqtSignal(str, float)
    mute_changed = pyqtSignal(str, bool)
    solo_changed = pyqtSignal(str, bool)
    polarity_changed = pyqtSignal(str, int)
    impedance_changed = pyqtSignal(str, float)

    def __init__(
        self,
        way: str,
        get_impedance: Callable[[], float],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(WAY_TITLES[way], parent)
        self.way = way
        self.get_impedance = get_impedance
        self._show_parasites = False
        self._rows: list[ComponentRowWidget] = []

        color = WAY_COLORS[way]
        self.setStyleSheet(
            f"QGroupBox {{ font-weight: bold; border: 1px solid {color}; border-radius: 6px; margin-top: 8px; padding-top: 10px; }}"
            f"QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {color}; }}"
        )

        outer = QVBoxLayout(self)
        outer.setSpacing(5)

        # Rad 1: Mute, Solo, Polaritet + individuell impedans för denna väg
        ctrl = QHBoxLayout()
        ctrl.setSpacing(4)
        self.btn_mute = QPushButton("Mute")
        self.btn_mute.setCheckable(True)
        self.btn_mute.setFixedWidth(46)
        self.btn_mute.toggled.connect(lambda m: self.mute_changed.emit(self.way, m))
        ctrl.addWidget(self.btn_mute)

        self.btn_solo = QPushButton("Solo")
        self.btn_solo.setCheckable(True)
        self.btn_solo.setFixedWidth(46)
        self.btn_solo.toggled.connect(lambda s: self.solo_changed.emit(self.way, s))
        ctrl.addWidget(self.btn_solo)

        self.btn_pol = QPushButton("Pol: +")
        self.btn_pol.setCheckable(True)
        self.btn_pol.setFixedWidth(68)
        self.btn_pol.setToolTip("Invertera polaritet (+/-) 180°")
        self.btn_pol.toggled.connect(self._on_pol_toggled)
        ctrl.addWidget(self.btn_pol)

        ctrl.addStretch()

        ctrl.addWidget(QLabel("Z:"))
        for qohm in (4, 6, 8):
            qb = QPushButton(f"{qohm}")
            qb.setFixedSize(24, 24)
            qb.setStyleSheet("padding: 0px;")
            qb.setToolTip(f"Sätt {WAY_TITLES[way]} till {qohm} Ω")
            qb.clicked.connect(lambda _, v=qohm: self._on_imp_quick(float(v)))
            ctrl.addWidget(qb)

        self.edit_way_imp = QLineEdit("8.0")
        self.edit_way_imp.setFixedWidth(46)
        self.edit_way_imp.setToolTip(f"Impedans för {WAY_TITLES[way]} (2.0 – 32.0 Ω, punkt eller komma)")
        self.edit_way_imp.editingFinished.connect(self._on_imp_edited)
        ctrl.addWidget(self.edit_way_imp)
        ctrl.addWidget(QLabel("Ω"))
        outer.addLayout(ctrl)

        # Vägens nivåreglage
        g_row = QHBoxLayout()
        g_row.addWidget(QLabel("Nivå:"))
        self.gain_slider = QSlider(Qt.Orientation.Horizontal)
        self.gain_slider.setRange(-240, 120)
        self.gain_slider.setValue(0)
        self.gain_slider.valueChanged.connect(self._on_gain_slider)
        g_row.addWidget(self.gain_slider, stretch=1)
        self.lbl_gain = QLabel("0.0 dB")
        self.lbl_gain.setMinimumWidth(52)
        g_row.addWidget(self.lbl_gain)
        outer.addLayout(g_row)

        self.lbl_fc = QLabel("fc: -")
        self.lbl_fc.setStyleSheet("color: #FDE047; font-size: 12px;")
        outer.addWidget(self.lbl_fc)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._comp_container = QWidget()
        self._comp_layout = QVBoxLayout(self._comp_container)
        self._comp_layout.setContentsMargins(0, 0, 4, 0)
        self._comp_layout.setSpacing(5)
        self._comp_layout.addStretch()
        scroll.setWidget(self._comp_container)
        outer.addWidget(scroll, stretch=1)

        add_row = QHBoxLayout()
        self.cmb_add = QComboBox()
        for label, typ in COMPONENT_ADD_OPTIONS:
            self.cmb_add.addItem(label, typ)
        add_row.addWidget(self.cmb_add, stretch=1)

        self.btn_add = QPushButton("+ Lägg till")
        self.btn_add.clicked.connect(self._on_add_clicked)
        add_row.addWidget(self.btn_add)
        outer.addLayout(add_row)

    def _on_imp_quick(self, ohm: float) -> None:
        self.edit_way_imp.setText(f"{ohm:g}")
        self.impedance_changed.emit(self.way, ohm)

    def _on_imp_edited(self) -> None:
        val = parse_decimal(self.edit_way_imp.text(), default=self.get_impedance())
        self.impedance_changed.emit(self.way, val)

    def set_impedance_ui(self, ohm: float) -> None:
        self.edit_way_imp.setText(f"{ohm:g}")

    def _on_pol_toggled(self, inv: bool) -> None:
        self.btn_pol.setText("Pol: INV -" if inv else "Pol: +")
        self.btn_pol.setStyleSheet("background-color: #7C2D12; color: white;" if inv else "")
        self.polarity_changed.emit(self.way, -1 if inv else 1)

    def _on_gain_slider(self, val: int) -> None:
        db = val / 10.0
        self.lbl_gain.setText(f"{db:+.1f} dB")
        self.gain_changed.emit(self.way, db)

    def set_polarity_ui(self, pol: int) -> None:
        self.btn_pol.blockSignals(True)
        inv = pol < 0
        self.btn_pol.setChecked(inv)
        self.btn_pol.setText("Pol: INV -" if inv else "Pol: +")
        self.btn_pol.setStyleSheet("background-color: #7C2D12; color: white;" if inv else "")
        self.btn_pol.blockSignals(False)

    def load_components(self, comps: list[dict[str, Any]]) -> None:
        for r in self._rows:
            r.setParent(None)
            r.deleteLater()
        self._rows.clear()

        for c in comps[:MAX_COMPONENTS_PER_WAY]:
            self._insert_row(c)
        self._update_add_button()

    def _insert_row(self, comp: dict[str, Any]) -> None:
        row = ComponentRowWidget(comp, self.get_impedance, self._show_parasites)
        row.changed.connect(lambda: self.way_changed.emit(self.way))
        row.remove_requested.connect(self._remove_row)
        self._rows.append(row)
        self._comp_layout.insertWidget(self._comp_layout.count() - 1, row)

    def _remove_row(self, row: ComponentRowWidget) -> None:
        if row in self._rows:
            self._rows.remove(row)
            row.setParent(None)
            row.deleteLater()
            self._update_add_button()
            self.way_changed.emit(self.way)

    def _on_add_clicked(self) -> None:
        if len(self._rows) >= MAX_COMPONENTS_PER_WAY:
            return
        typ = self.cmb_add.currentData()
        defaults: dict[str, dict[str, Any]] = {
            "serie_L": {"typ": "serie_L", "varde_mH": 1.0, "dcr_ohm": 0.0},
            "parallell_L": {"typ": "parallell_L", "varde_mH": 1.0, "dcr_ohm": 0.0},
            "serie_C": {"typ": "serie_C", "varde_uF": 10.0, "esr_ohm": 0.0},
            "parallell_C": {"typ": "parallell_C", "varde_uF": 10.0, "esr_ohm": 0.0},
            "serie_R": {"typ": "serie_R", "varde_ohm": 2.2},
            "l_pad": {"typ": "l_pad", "dampning_db": 3.0},
            "notch_rlc": {"typ": "notch_rlc", "varde_mH": 0.33, "varde_uF": 6.8, "varde_ohm": 10.0, "dcr_ohm": 0.0, "esr_ohm": 0.0},
        }
        self._insert_row(defaults[typ])
        self._update_add_button()
        self.way_changed.emit(self.way)

    def _update_add_button(self) -> None:
        full = len(self._rows) >= MAX_COMPONENTS_PER_WAY
        self.btn_add.setEnabled(not full)
        self.btn_add.setText(f"Max {MAX_COMPONENTS_PER_WAY}" if full else "+ Lägg till")

    def get_components(self) -> list[dict[str, Any]]:
        return [dict(r.comp) for r in self._rows]

    def set_parasites_visible(self, visible: bool) -> None:
        self._show_parasites = visible
        for r in self._rows:
            r.set_parasites_visible(visible)

    def refresh_for_impedance(self) -> None:
        for r in self._rows:
            r.refresh_for_impedance()


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Passivt Delningsfilter - Realtidssimulator")
        self.resize(1380, 890)
        self.setAcceptDrops(True)

        self.crossover = Crossover(impedance_ohm=8.0, use_parasites=False)
        self.preset_a = self.crossover.to_dict(include_zero_parasites=True)
        self.preset_b = copy.deepcopy(self.preset_a)
        self.active_slot = "A"

        self.audio = AudioEngine(initial_sos=self.crossover.get_sos(sample_rate=SAMPLE_RATE))
        self.plot_freqs = np.geomspace(20.0, 20000.0, 420)

        self._build_ui()
        self._load_crossover_into_ui()
        self._refresh_filter_and_plot(push_audio=False)

        self._meter_timer = QTimer(self)
        self._meter_timer.timeout.connect(self._update_status_ui)
        self._meter_timer.start(50)

    def _build_ui(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background-color: #0F172A; color: #F1F5F9; font-size: 12px; }
            QPushButton { background-color: #1E293B; border: 1px solid #475569; padding: 5px 10px; border-radius: 4px; }
            QPushButton:hover { background-color: #334155; }
            QPushButton:checked { background-color: #2563EB; border-color: #60A5FA; font-weight: bold; }
            QLineEdit, QComboBox { background-color: #1E293B; border: 1px solid #475569; padding: 4px; border-radius: 4px; }
            """
        )

        central = QWidget()
        self.setCentralWidget(central)
        main_lay = QVBoxLayout(central)
        main_lay.setSpacing(8)

        # RAD 1: GLOBAL IMPEDANS (sätter alla) + PARASITER + A/B + PRESET
        top_bar = QHBoxLayout()

        imp_box = QGroupBox("Global Impedans (sätter alla vägar)")
        imp_lay = QHBoxLayout(imp_box)
        for ohm in (4, 6, 8, 15):
            btn = QPushButton(f"{ohm} Ω")
            btn.setFixedWidth(44)
            btn.clicked.connect(lambda _, v=ohm: self._set_global_impedance_from_button(float(v)))
            imp_lay.addWidget(btn)

        imp_lay.addWidget(QLabel("Alla:"))
        self.edit_impedance = QLineEdit("8.0")
        self.edit_impedance.setFixedWidth(58)
        self.edit_impedance.setToolTip("Sätt samma impedans (2.0 – 32.0 Ω) på alla tre vägarna samtidigt")
        self.edit_impedance.editingFinished.connect(self._on_global_impedance_edited)
        imp_lay.addWidget(self.edit_impedance)
        imp_lay.addWidget(QLabel("Ω"))
        top_bar.addWidget(imp_box)

        par_box = QGroupBox("Tillägg")
        par_lay = QHBoxLayout(par_box)
        self.chk_parasites = QCheckBox("Visa DCR / ESR")
        self.chk_parasites.setChecked(False)
        self.chk_parasites.toggled.connect(self._on_parasites_toggled)
        par_lay.addWidget(self.chk_parasites)
        top_bar.addWidget(par_box)

        ab_box = QGroupBox("A/B & Preset")
        ab_lay = QHBoxLayout(ab_box)
        self.btn_a = QPushButton("A")
        self.btn_a.setCheckable(True)
        self.btn_a.setChecked(True)
        self.btn_b = QPushButton("B")
        self.btn_b.setCheckable(True)
        grp_ab = QButtonGroup(self)
        grp_ab.addButton(self.btn_a)
        grp_ab.addButton(self.btn_b)
        self.btn_a.clicked.connect(lambda: self._switch_ab("A"))
        self.btn_b.clicked.connect(lambda: self._switch_ab("B"))
        ab_lay.addWidget(self.btn_a)
        ab_lay.addWidget(self.btn_b)

        btn_copy_ab = QPushButton("Kopiera till annan")
        btn_copy_ab.clicked.connect(self._copy_ab)
        ab_lay.addWidget(btn_copy_ab)

        btn_save = QPushButton("Spara JSON")
        btn_save.clicked.connect(self._save_json)
        btn_load = QPushButton("Ladda JSON")
        btn_load.clicked.connect(self._load_json)
        btn_reset = QPushButton("Återställ")
        btn_reset.clicked.connect(self._reset_default)
        ab_lay.addWidget(btn_save)
        ab_lay.addWidget(btn_load)
        ab_lay.addWidget(btn_reset)
        top_bar.addWidget(ab_box, stretch=1)

        main_lay.addLayout(top_bar)

        self.lbl_warning = QLabel("")
        self.lbl_warning.setStyleSheet("color: #FCA5A5; font-weight: bold;")
        self.lbl_warning.setVisible(False)
        main_lay.addWidget(self.lbl_warning)

        # RAD 2: LJUDKÄLLA & MIXER
        audio_box = QGroupBox("Ljudkälla & Lyssning (48 kHz Stereo)")
        audio_lay = QVBoxLayout(audio_box)

        row_src = QHBoxLayout()
        btn_open = QPushButton("📂 Ladda ljudfil (WAV/FLAC/MP3)")
        btn_open.clicked.connect(self._open_file_dialog)
        row_src.addWidget(btn_open)

        self.cmb_source = QComboBox()
        self.cmb_source.addItem("Ljudfil", "file")
        self.cmb_source.addItem("Sinus (20–20k Hz)", "sine")
        self.cmb_source.addItem("Svep (20–20k Hz)", "sweep")
        self.cmb_source.addItem("Rosa brus", "pink")
        self.cmb_source.addItem("Vitt brus", "white")
        self.cmb_source.currentIndexChanged.connect(self._on_source_changed)
        row_src.addWidget(self.cmb_source)

        self.sine_widget = QWidget()
        sw_lay = QHBoxLayout(self.sine_widget)
        sw_lay.setContentsMargins(0, 0, 0, 0)
        self.sine_slider = LogSliderControl("Sinus", "Hz", 20.0, 20000.0, 1000.0, allow_e12=False)
        self.sine_slider.value_changed.connect(self.audio.set_sine_freq)
        sw_lay.addWidget(self.sine_slider)
        self.sine_widget.setVisible(False)
        row_src.addWidget(self.sine_widget, stretch=1)

        self.sweep_widget = QWidget()
        swp_lay = QHBoxLayout(self.sweep_widget)
        swp_lay.setContentsMargins(0, 0, 0, 0)
        swp_lay.addWidget(QLabel("Sveptid:"))
        self.cmb_sweep_dur = QComboBox()
        for sec in (2, 5, 10):
            self.cmb_sweep_dur.addItem(f"{sec} sek", float(sec))
        self.cmb_sweep_dur.setCurrentIndex(1)
        self.cmb_sweep_dur.currentIndexChanged.connect(
            lambda: self.audio.set_sweep_duration(self.cmb_sweep_dur.currentData())
        )
        swp_lay.addWidget(self.cmb_sweep_dur)
        self.sweep_widget.setVisible(False)
        row_src.addWidget(self.sweep_widget)

        self.lbl_file = QLabel("Ingen fil laddad (dra & släpp fil här eller välj tongenerator)")
        self.lbl_file.setStyleSheet("color: #94A3B8;")
        row_src.addWidget(self.lbl_file, stretch=1)

        btn_play = QPushButton("▶ Play")
        btn_play.clicked.connect(self._on_play)
        btn_pause = QPushButton("⏸ Paus")
        btn_pause.clicked.connect(self.audio.pause)
        btn_stop = QPushButton("⏹ Stop")
        btn_stop.clicked.connect(self.audio.stop)
        self.chk_loop = QCheckBox("Loop")
        self.chk_loop.setChecked(True)
        self.chk_loop.toggled.connect(self.audio.set_loop)

        row_src.addWidget(btn_play)
        row_src.addWidget(btn_pause)
        row_src.addWidget(btn_stop)
        row_src.addWidget(self.chk_loop)
        audio_lay.addLayout(row_src)

        row_mix = QHBoxLayout()
        row_mix.addWidget(QLabel("Lyssning:"))
        self.listen_group = QButtonGroup(self)
        for mode, lbl in [("summa", "Summa"), ("bas", "Bas solo"), ("mellan", "Mellan solo"), ("diskant", "Diskant solo")]:
            rb = QRadioButton(lbl)
            if mode == "summa":
                rb.setChecked(True)
            rb.toggled.connect(lambda chk, m=mode: chk and self.audio.set_listen_mode(m))
            self.listen_group.addButton(rb)
            row_mix.addWidget(rb)

        self.btn_bypass = QPushButton("⚡ TRUE BYPASS (Utan filter)")
        self.btn_bypass.setCheckable(True)
        self.btn_bypass.toggled.connect(self._on_bypass_toggled)
        row_mix.addWidget(self.btn_bypass)

        row_mix.addWidget(QLabel("In:"))
        self.in_slider = QSlider(Qt.Orientation.Horizontal)
        self.in_slider.setRange(-240, 120)
        self.in_slider.setValue(0)
        self.in_slider.setFixedWidth(85)
        self.in_slider.valueChanged.connect(self._on_in_gain)
        self.lbl_in_gain = QLabel("0.0 dB")
        self.lbl_in_gain.setFixedWidth(48)
        row_mix.addWidget(self.in_slider)
        row_mix.addWidget(self.lbl_in_gain)

        row_mix.addWidget(QLabel("Master:"))
        self.master_slider = QSlider(Qt.Orientation.Horizontal)
        self.master_slider.setRange(-300, 0)
        self.master_slider.setValue(-120)
        self.master_slider.setFixedWidth(110)
        self.master_slider.valueChanged.connect(self._on_master_gain)
        self.lbl_master_gain = QLabel("-12.0 dB")
        self.lbl_master_gain.setFixedWidth(56)
        self.lbl_master_gain.setStyleSheet("font-weight: bold; color: #38BDF8;")
        row_mix.addWidget(self.master_slider)
        row_mix.addWidget(self.lbl_master_gain)

        self.meter_bar = QProgressBar()
        self.meter_bar.setRange(-60, 0)
        self.meter_bar.setValue(-60)
        self.meter_bar.setTextVisible(True)
        self.meter_bar.setFormat("%v dBFS")
        self.meter_bar.setFixedWidth(130)
        row_mix.addWidget(self.meter_bar)

        self.lbl_limiter = QLabel("LIM")
        self.lbl_limiter.setFixedWidth(30)
        self.lbl_limiter.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_limiter.setStyleSheet("color: #475569; font-weight: bold;")
        row_mix.addWidget(self.lbl_limiter)

        audio_lay.addLayout(row_mix)
        main_lay.addWidget(audio_box)

        # RAD 3: PYQTGRAPH
        pg.setConfigOptions(antialias=True)
        self.plot = pg.PlotWidget()
        self.plot.setBackground("#0B1120")
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setLogMode(x=True, y=False)
        self.plot.setXRange(math.log10(20.0), math.log10(20000.0), padding=0.0)
        self.plot.setYRange(-35.0, 12.0, padding=0.0)
        self.plot.setLabel("bottom", "Frekvens (Hz)")
        self.plot.setLabel("left", "Nivå (dB)")
        self.plot.setMinimumHeight(245)

        ticks = [
            (math.log10(f), lbl)
            for f, lbl in [
                (20, "20"), (50, "50"), (100, "100"), (200, "200"), (500, "500"),
                (1000, "1k"), (2000, "2k"), (5000, "5k"), (10000, "10k"), (20000, "20k"),
            ]
        ]
        self.plot.getAxis("bottom").setTicks([ticks])
        self.plot.addLegend(offset=(10, 10))

        self.curves = {
            "bas": self.plot.plot(pen=pg.mkPen(WAY_COLORS["bas"], width=2), name="Bas"),
            "mellan": self.plot.plot(pen=pg.mkPen(WAY_COLORS["mellan"], width=2), name="Mellan"),
            "diskant": self.plot.plot(pen=pg.mkPen(WAY_COLORS["diskant"], width=2), name="Diskant"),
            "summa": self.plot.plot(pen=pg.mkPen(WAY_COLORS["summa"], width=3.2), name="Summa"),
        }
        main_lay.addWidget(self.plot, stretch=2)

        # RAD 4: BAS, MELLANREGISTER, DISKANT
        ways_row = QHBoxLayout()
        self.way_panels: dict[str, WayPanel] = {}
        for way in WAYS:
            panel = WayPanel(way, get_impedance=lambda w=way: self.crossover.get_way_impedance(w))
            panel.way_changed.connect(self._on_way_components_changed)
            panel.gain_changed.connect(self.audio.set_way_gain)
            panel.mute_changed.connect(self.audio.set_way_mute)
            panel.solo_changed.connect(self.audio.set_way_solo)
            panel.polarity_changed.connect(self._on_polarity_changed)
            panel.impedance_changed.connect(self._on_way_impedance_changed)
            self.way_panels[way] = panel
            ways_row.addWidget(panel, stretch=1)

        main_lay.addLayout(ways_row, stretch=3)

    # ------------------------------------------------------------------
    # Drag & drop
    # ------------------------------------------------------------------

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if not urls:
            return
        path = urls[0].toLocalFile()
        ext = Path(path).suffix.lower()
        if ext == ".json":
            self._load_json_from_path(path)
        elif ext in (".wav", ".flac", ".mp3"):
            self._load_audio_from_path(path)
        else:
            QMessageBox.warning(self, "Filformat", f"Filtypen '{ext}' stöds inte. Använd WAV, FLAC, MP3 eller JSON.")

    # ------------------------------------------------------------------
    # Synkning
    # ------------------------------------------------------------------

    def _load_crossover_into_ui(self) -> None:
        self.edit_impedance.setText(f"{self.crossover.impedance_ohm:g}")
        self.chk_parasites.blockSignals(True)
        self.chk_parasites.setChecked(self.crossover.use_parasites)
        self.chk_parasites.blockSignals(False)

        for way in WAYS:
            panel = self.way_panels[way]
            panel.set_impedance_ui(self.crossover.get_way_impedance(way))
            panel.set_parasites_visible(self.crossover.use_parasites)
            panel.set_polarity_ui(self.crossover.get_polarity(way))
            panel.load_components(self.crossover.get_way(way))

    def _refresh_filter_and_plot(self, push_audio: bool = True) -> None:
        self.crossover.clear_warnings()
        resp = self.crossover.frequency_response(self.plot_freqs, sample_rate=SAMPLE_RATE, db=True)
        assert isinstance(resp, dict)

        for key, curve in self.curves.items():
            curve.setData(self.plot_freqs, resp[key])

        for way in WAYS:
            info = self.crossover.analyze_way(way, sample_rate=SAMPLE_RATE)
            z_way = self.crossover.get_way_impedance(way)
            if info.filter_type == "Bandpass" and info.fc_low_hz and info.fc_high_hz:
                fc_str = f"Bandpass ({z_way:g} Ω): {info.fc_low_hz:.0f} – {info.fc_high_hz:.0f} Hz"
            elif info.fc_hz is not None:
                fc_str = f"{info.filter_type} ({z_way:g} Ω): fc = {info.fc_hz:.0f} Hz"
            else:
                fc_str = f"{info.filter_type} ({z_way:g} Ω): {info.passband_gain_db:+.1f} dB"
            if info.notch_f0_hz is not None:
                fc_str += f"  |  Notch: {info.notch_f0_hz:.0f} Hz"
            self.way_panels[way].lbl_fc.setText(fc_str)

        if push_audio:
            sos_dict = self.crossover.get_sos(sample_rate=SAMPLE_RATE)
            assert isinstance(sos_dict, dict)
            self.audio.update_filter_sos(sos_dict)

        warnings = self.crossover.get_warnings()
        if warnings:
            self.lbl_warning.setText("⚠ " + " | ".join(dict.fromkeys(warnings)))
            self.lbl_warning.setVisible(True)
        else:
            self.lbl_warning.setVisible(False)

    def _on_way_components_changed(self, way: str) -> None:
        self.crossover.set_way(way, self.way_panels[way].get_components())
        self._refresh_filter_and_plot(push_audio=True)

    def _on_polarity_changed(self, way: str, pol: int) -> None:
        self.crossover.set_polarity(way, pol)
        self._refresh_filter_and_plot(push_audio=True)

    def _on_way_impedance_changed(self, way: str, ohm: float) -> None:
        clamped = self.crossover.set_way_impedance(way, ohm)
        self.way_panels[way].set_impedance_ui(clamped)
        if ohm < MIN_IMPEDANCE_OHM or ohm > MAX_IMPEDANCE_OHM:
            QMessageBox.warning(
                self,
                "Impedans utanför intervall",
                f"Impedansen för {WAY_TITLES[way]} måste ligga mellan {MIN_IMPEDANCE_OHM} och {MAX_IMPEDANCE_OHM} Ω.\n"
                f"Värdet klampades till {clamped:g} Ω.",
            )
        self.way_panels[way].refresh_for_impedance()
        self._refresh_filter_and_plot(push_audio=True)

    def _set_global_impedance_from_button(self, ohm: float) -> None:
        self.edit_impedance.setText(f"{ohm:g}")
        self._apply_global_impedance(ohm)

    def _on_global_impedance_edited(self) -> None:
        raw = self.edit_impedance.text()
        parsed = parse_decimal(raw, default=self.crossover.impedance_ohm)
        clamped = self.crossover.set_impedance(parsed)
        self.edit_impedance.setText(f"{clamped:g}")
        if parsed < MIN_IMPEDANCE_OHM or parsed > MAX_IMPEDANCE_OHM:
            QMessageBox.warning(
                self,
                "Impedans utanför intervall",
                f"Impedansen måste ligga mellan {MIN_IMPEDANCE_OHM} och {MAX_IMPEDANCE_OHM} Ω.\n"
                f"Värdet klampades till {clamped:g} Ω.",
            )
        for way, p in self.way_panels.items():
            p.set_impedance_ui(clamped)
            p.refresh_for_impedance()
        self._refresh_filter_and_plot(push_audio=True)

    def _apply_global_impedance(self, ohm: float) -> None:
        clamped = self.crossover.set_impedance(ohm)
        for p in self.way_panels.values():
            p.set_impedance_ui(clamped)
            p.refresh_for_impedance()
        self._refresh_filter_and_plot(push_audio=True)

    def _on_parasites_toggled(self, checked: bool) -> None:
        self.crossover.set_use_parasites(checked)
        for p in self.way_panels.values():
            p.set_parasites_visible(checked)
        self._refresh_filter_and_plot(push_audio=True)

    # ------------------------------------------------------------------
    # A/B & JSON
    # ------------------------------------------------------------------

    def _switch_ab(self, slot: str) -> None:
        if slot == self.active_slot:
            return
        current_dict = self.crossover.to_dict(include_zero_parasites=True)
        if self.active_slot == "A":
            self.preset_a = current_dict
            target = self.preset_b
        else:
            self.preset_b = current_dict
            target = self.preset_a

        self.active_slot = slot
        self.crossover = Crossover.from_dict(target)
        self._load_crossover_into_ui()
        self._refresh_filter_and_plot(push_audio=True)

    def _copy_ab(self) -> None:
        current_dict = self.crossover.to_dict(include_zero_parasites=True)
        if self.active_slot == "A":
            self.preset_b = copy.deepcopy(current_dict)
            QMessageBox.information(self, "A/B", "Filter A kopierades till B.")
        else:
            self.preset_a = copy.deepcopy(current_dict)
            QMessageBox.information(self, "A/B", "Filter B kopierades till A.")

    def _save_json(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Spara filterpreset", "filter_preset.json", "JSON (*.json)")
        if not path:
            return
        Path(path).write_text(self.crossover.to_json(indent=2), encoding="utf-8")

    def _load_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Ladda filterpreset", "", "JSON (*.json)")
        if path:
            self._load_json_from_path(path)

    def _load_json_from_path(self, path: str) -> None:
        try:
            text = Path(path).read_text(encoding="utf-8")
            self.crossover = Crossover.from_json(text)
            self._load_crossover_into_ui()
            self._refresh_filter_and_plot(push_audio=True)
        except Exception as exc:
            QMessageBox.critical(self, "Fel vid JSON-inläsning", str(exc))

    def _reset_default(self) -> None:
        self.crossover = Crossover(impedance_ohm=8.0, use_parasites=self.chk_parasites.isChecked())
        self._load_crossover_into_ui()
        self._refresh_filter_and_plot(push_audio=True)

    # ------------------------------------------------------------------
    # Ljudkontroller & status
    # ------------------------------------------------------------------

    def _open_file_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Välj ljudfil", "", "Ljudfiler (*.wav *.flac *.mp3);;Alla filer (*)"
        )
        if path:
            self._load_audio_from_path(path)

    def _load_audio_from_path(self, path: str) -> None:
        try:
            info = self.audio.load_file(path)
            self.cmb_source.setCurrentIndex(0)
            self.lbl_file.setText(f"{info.name} ({info.duration_s:.1f} s, {info.original_sample_rate} Hz)")
            self.lbl_file.setStyleSheet("color: #86EFAC;")
        except AudioLoadError as exc:
            QMessageBox.critical(self, "Kunde inte ladda ljudfil", str(exc))

    def _on_source_changed(self) -> None:
        mode = self.cmb_source.currentData()
        self.audio.set_source_mode(mode)
        self.sine_widget.setVisible(mode == "sine")
        self.sweep_widget.setVisible(mode == "sweep")

    def _on_play(self) -> None:
        self.audio.play()
        st = self.audio.get_status()
        if st.last_error:
            QMessageBox.warning(self, "Uppspelningsfel", st.last_error)

    def _on_bypass_toggled(self, checked: bool) -> None:
        self.audio.set_bypass(checked)
        self.btn_bypass.setStyleSheet(
            "background-color: #B45309; color: white; font-weight: bold;" if checked else ""
        )

    def _on_in_gain(self, val: int) -> None:
        db = val / 10.0
        self.lbl_in_gain.setText(f"{db:+.1f} dB")
        self.audio.set_input_gain(db)

    def _on_master_gain(self, val: int) -> None:
        db = val / 10.0
        self.lbl_master_gain.setText(f"{db:.1f} dB")
        self.audio.set_master_gain(db)

    def _update_status_ui(self) -> None:
        st = self.audio.get_status()
        peak = int(max(-60, min(0, round(st.peak_db))))
        self.meter_bar.setValue(peak)
        if st.limiter_active:
            self.lbl_limiter.setStyleSheet("background-color: #DC2626; color: white; font-weight: bold; border-radius: 3px;")
        else:
            self.lbl_limiter.setStyleSheet("color: #475569; font-weight: bold;")

    def closeEvent(self, event) -> None:
        self._meter_timer.stop()
        self.audio.close()
        super().closeEvent(event)
