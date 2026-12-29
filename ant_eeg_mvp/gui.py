"""Minimal ANT EE-511 GUI for impedance check, live EEG view, and raw recording."""

from __future__ import annotations

from collections import deque
from datetime import datetime
from pathlib import Path
import sys
from typing import Deque, List, Optional, Tuple

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtGui, QtWidgets

from .ant_device import ANTDevice, DEFAULT_EE511_SAMPLING_RATES
from .filters import filter_for_display
from .writer import RecordingBuffer


class MainWindow(QtWidgets.QMainWindow):
    """Minimal GUI for EE-511 data acquisition."""

    def __init__(self, default_board: str = "ant", channel_names: Optional[List[str]] = None) -> None:
        super().__init__()
        self.setWindowTitle("ANT EE-511 Minimal EEG Recorder")
        self.resize(1200, 760)

        self.device: Optional[ANTDevice] = None
        self.recording: Optional[RecordingBuffer] = None
        self.recording_active = False
        self.custom_channel_names = list(channel_names) if channel_names else None
        self.last_recording_elapsed_seconds = 0.0
        self.last_impedance_snapshot: Optional[dict] = None

        self.eeg_buffer: Deque[np.ndarray] = deque()
        self.timestamp_buffer: Deque[np.ndarray] = deque()
        self.buffer_sample_count = 0
        self.total_eeg_samples_read = 0
        self.latest_chunk_shape: Optional[Tuple[int, int]] = None

        self.poll_timer = QtCore.QTimer(self)
        self.poll_timer.setInterval(100)
        self.poll_timer.timeout.connect(self._poll_device)

        self._build_ui(default_board)
        self._update_state()

    def _build_ui(self, default_board: str) -> None:
        central = QtWidgets.QWidget()
        root = QtWidgets.QVBoxLayout(central)
        self.setCentralWidget(central)

        controls = QtWidgets.QGridLayout()
        root.addLayout(controls)

        self.board_combo = QtWidgets.QComboBox()
        self.board_combo.addItem("ANT Neuro EE-511", "ant")
        index = self.board_combo.findData(default_board)
        if index >= 0:
            self.board_combo.setCurrentIndex(index)

        self.fs_combo = QtWidgets.QComboBox()
        for rate in DEFAULT_EE511_SAMPLING_RATES:
            self.fs_combo.addItem(str(rate), rate)
        self.fs_combo.setCurrentText("2048")

        self.serial_edit = QtWidgets.QLineEdit()
        self.serial_edit.setPlaceholderText("Optional serial number")

        self.connect_btn = QtWidgets.QPushButton("Connect")
        self.connect_btn.clicked.connect(self._connect)
        self.disconnect_btn = QtWidgets.QPushButton("Disconnect")
        self.disconnect_btn.clicked.connect(self._disconnect)

        self.impedance_btn = QtWidgets.QPushButton("Start impedance check")
        self.impedance_btn.clicked.connect(self._start_impedance)
        self.eeg_btn = QtWidgets.QPushButton("Start live EEG")
        self.eeg_btn.clicked.connect(self._start_eeg)

        self.record_btn = QtWidgets.QPushButton("Start recording")
        self.record_btn.clicked.connect(self._start_recording)
        self.stop_record_btn = QtWidgets.QPushButton("Stop && save")
        self.stop_record_btn.clicked.connect(self._stop_recording)

        self.output_dir_edit = QtWidgets.QLineEdit(str(Path.cwd() / "recordings"))
        self.output_browse_btn = QtWidgets.QPushButton("Browse")
        self.output_browse_btn.clicked.connect(self._choose_output_dir)

        self.recording_timer_label = QtWidgets.QLabel("Recording time: 00:00:00.0")
        timer_font = QtGui.QFont()
        timer_font.setPointSize(14)
        timer_font.setBold(True)
        self.recording_timer_label.setFont(timer_font)
        self.recording_timer_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.recording_timer_label.setStyleSheet(
            "QLabel { background: #f1f1f1; border: 1px solid #cccccc; "
            "border-radius: 4px; padding: 6px; color: #333333; }"
        )

        self.marker_btn = QtWidgets.QPushButton("Mark")
        self.marker_btn.setToolTip(
            "Add a minimal manual marker at the current sample-based recording time. "
            "The raw EEG matrix is not modified. Keyboard shortcut: M."
        )
        self.marker_btn.clicked.connect(self._add_manual_marker)
        marker_shortcut = QtGui.QShortcut(QtGui.QKeySequence("M"), self)
        marker_shortcut.activated.connect(self._add_manual_marker)

        controls.addWidget(QtWidgets.QLabel("Board"), 0, 0)
        controls.addWidget(self.board_combo, 0, 1)
        controls.addWidget(QtWidgets.QLabel("Sampling rate"), 0, 2)
        controls.addWidget(self.fs_combo, 0, 3)
        controls.addWidget(QtWidgets.QLabel("Serial"), 0, 4)
        controls.addWidget(self.serial_edit, 0, 5)
        controls.addWidget(self.connect_btn, 0, 6)
        controls.addWidget(self.disconnect_btn, 0, 7)

        controls.addWidget(self.impedance_btn, 1, 0, 1, 2)
        controls.addWidget(self.eeg_btn, 1, 2, 1, 2)
        controls.addWidget(self.record_btn, 1, 4)
        controls.addWidget(self.stop_record_btn, 1, 5)
        controls.addWidget(QtWidgets.QLabel("Output"), 1, 6)
        controls.addWidget(self.output_dir_edit, 1, 7)
        controls.addWidget(self.output_browse_btn, 1, 8)
        controls.addWidget(self.recording_timer_label, 2, 0, 1, 9)
        controls.addWidget(QtWidgets.QLabel("Manual marker"), 3, 0)
        controls.addWidget(self.marker_btn, 3, 1, 1, 2)

        filter_box = QtWidgets.QGroupBox("Display filter only — raw EEG is saved before filtering")
        filter_layout = QtWidgets.QGridLayout(filter_box)
        root.addWidget(filter_box)

        self.filter_enabled = QtWidgets.QCheckBox("Enable display filter")
        self.filter_enabled.setChecked(True)
        self.bandpass_enabled = QtWidgets.QCheckBox("Enable bandpass")
        self.bandpass_enabled.setChecked(False)
        self.low_cut = QtWidgets.QDoubleSpinBox()
        self.low_cut.setRange(0.1, 100.0)
        self.low_cut.setValue(0.3)
        self.low_cut.setSuffix(" Hz")
        self.high_cut = QtWidgets.QDoubleSpinBox()
        self.high_cut.setRange(1.0, 500.0)
        self.high_cut.setValue(40.0)
        self.high_cut.setSuffix(" Hz")
        self.notch_combo = QtWidgets.QComboBox()
        self.notch_combo.addItems(["50", "60", "none"])
        self.window_seconds = QtWidgets.QDoubleSpinBox()
        self.window_seconds.setRange(1.0, 30.0)
        self.window_seconds.setValue(8.0)
        self.window_seconds.setSuffix(" s")
        self.n_display_channels = QtWidgets.QSpinBox()
        self.n_display_channels.setRange(1, 24)
        self.n_display_channels.setValue(8)
        self.display_mode = QtWidgets.QComboBox()
        self.display_mode.addItems([
            "Auto-normalized",
            "Absolute scale",
        ])
        self.display_mode.setToolTip(
            "Auto-normalized: each channel is centred and scaled independently for viewing. "
            "Absolute scale: uses the Display scale and Y spacing settings."
        )

        self.plot_motion = QtWidgets.QComboBox()
        self.plot_motion.addItems([
            "Sweep line",
            "Scrolling window",
        ])
        self.plot_motion.setToolTip(
            "Sweep line keeps the time axis fixed and moves a vertical cursor from left to right. "
            "New samples are written at the cursor, similar to common EEG review/oscilloscope displays. "
            "Scrolling window keeps the newest sample at the right edge and shifts older samples left."
        )

        self.display_scale = QtWidgets.QDoubleSpinBox()
        self.display_scale.setDecimals(6)
        self.display_scale.setRange(0.000001, 1_000_000_000.0)
        self.display_scale.setValue(1000000.0)
        self.display_scale.setToolTip(
            "Display-only multiplier applied in Absolute scale mode after optional filtering/detrending. "
            "Raw saved data are not scaled. 1,000,000 converts volts to microvolts."
        )
        self.y_spacing = QtWidgets.QDoubleSpinBox()
        self.y_spacing.setDecimals(3)
        self.y_spacing.setRange(0.001, 1_000_000.0)
        self.y_spacing.setValue(100.0)
        self.y_spacing.setSuffix(" display µV")
        self.impedance_threshold = QtWidgets.QDoubleSpinBox()
        self.impedance_threshold.setRange(1.0, 1000.0)
        self.impedance_threshold.setValue(50.0)
        self.impedance_threshold.setSuffix(" kΩ")

        filter_layout.addWidget(self.filter_enabled, 0, 0)
        filter_layout.addWidget(self.bandpass_enabled, 0, 1)
        filter_layout.addWidget(QtWidgets.QLabel("Bandpass low"), 0, 2)
        filter_layout.addWidget(self.low_cut, 0, 3)
        filter_layout.addWidget(QtWidgets.QLabel("Bandpass high"), 0, 4)
        filter_layout.addWidget(self.high_cut, 0, 5)
        filter_layout.addWidget(QtWidgets.QLabel("Notch"), 0, 6)
        filter_layout.addWidget(self.notch_combo, 0, 7)
        filter_layout.addWidget(QtWidgets.QLabel("Window"), 1, 1)
        filter_layout.addWidget(self.window_seconds, 1, 2)
        filter_layout.addWidget(QtWidgets.QLabel("Display channels"), 1, 3)
        filter_layout.addWidget(self.n_display_channels, 1, 4)
        filter_layout.addWidget(QtWidgets.QLabel("Display mode"), 1, 5)
        filter_layout.addWidget(self.display_mode, 1, 6)
        filter_layout.addWidget(QtWidgets.QLabel("Plot motion"), 1, 7)
        filter_layout.addWidget(self.plot_motion, 1, 8)
        filter_layout.addWidget(QtWidgets.QLabel("Display scale"), 2, 1)
        filter_layout.addWidget(self.display_scale, 2, 2)
        filter_layout.addWidget(QtWidgets.QLabel("Y spacing"), 2, 3)
        filter_layout.addWidget(self.y_spacing, 2, 4)
        filter_layout.addWidget(QtWidgets.QLabel("Impedance OK"), 2, 5)
        filter_layout.addWidget(self.impedance_threshold, 2, 6)

        self.tabs = QtWidgets.QTabWidget()
        root.addWidget(self.tabs, stretch=1)

        impedance_tab = QtWidgets.QWidget()
        imp_layout = QtWidgets.QVBoxLayout(impedance_tab)
        self.impedance_table = QtWidgets.QTableWidget(0, 3)
        self.impedance_table.setHorizontalHeaderLabels(["Channel", "Impedance", "Status"])
        self.impedance_table.horizontalHeader().setStretchLastSection(True)
        self.impedance_table.verticalHeader().setVisible(False)
        imp_layout.addWidget(self.impedance_table)
        self.tabs.addTab(impedance_tab, "Impedance")

        markers_tab = QtWidgets.QWidget()
        markers_layout = QtWidgets.QVBoxLayout(markers_tab)
        self.marker_table = QtWidgets.QTableWidget(0, 3)
        self.marker_table.setHorizontalHeaderLabels(["#", "Time", "Sample"])
        self.marker_table.horizontalHeader().setStretchLastSection(True)
        self.marker_table.verticalHeader().setVisible(False)
        markers_layout.addWidget(self.marker_table)
        self.tabs.addTab(markers_tab, "Markers")

        eeg_tab = QtWidgets.QWidget()
        eeg_layout = QtWidgets.QVBoxLayout(eeg_tab)
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground("w")
        self.plot_widget.showGrid(x=True, y=True, alpha=0.25)
        self.plot_widget.setLabel("bottom", "Time", units="s")
        self.plot_widget.setLabel("left", "Stacked EEG", units="µV offset")
        self.sweep_cursor_line = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen(width=2))
        self.sweep_cursor_line.setVisible(False)
        self.plot_widget.addItem(self.sweep_cursor_line)
        eeg_layout.addWidget(self.plot_widget)
        self.tabs.addTab(eeg_tab, "Live EEG")
        self.curves = []

        self.status = QtWidgets.QLabel("Not connected")
        root.addWidget(self.status)

    def _connect(self) -> None:
        try:
            board_kind = self.board_combo.currentData()
            sampling_rate = int(self.fs_combo.currentData())
            self.device = ANTDevice(
                board_kind=board_kind,
                sampling_rate=sampling_rate,
                serial_number=self.serial_edit.text(),
                channel_names=self.custom_channel_names,
            )
            self.device.connect()
            self.status.setText(
                f"Connected: {board_kind}, fs={self.device.sampling_rate} Hz, "
                f"EEG channels={len(self.device.channel_names)}"
            )
        except Exception as exc:
            self.device = None
            self._show_error("Connection failed", str(exc))
        finally:
            self._update_state()

    def _disconnect(self) -> None:
        if self.recording_active:
            self._show_error("Recording is active", "Stop and save the recording before disconnecting.")
            return
        self.poll_timer.stop()
        if self.device is not None:
            self.device.disconnect()
        self.device = None
        self._clear_buffers()
        self.status.setText("Disconnected")
        self._update_state()

    def _start_impedance(self) -> None:
        if self.device is None:
            return
        try:
            self.poll_timer.stop()
            self.device.start_impedance_stream()
            self.tabs.setCurrentIndex(0)
            self.status.setText("Impedance mode running")
            self.poll_timer.start()
        except Exception as exc:
            self._show_error("Could not start impedance mode", str(exc))
        finally:
            self._update_state()

    def _start_eeg(self) -> None:
        if self.device is None:
            return
        try:
            self.poll_timer.stop()
            self.device.start_eeg_stream()
            self._clear_buffers()
            self.tabs.setCurrentIndex(2)
            self.status.setText("Live EEG running")
            self.poll_timer.start()
        except Exception as exc:
            self._show_error("Could not start EEG mode", str(exc))
        finally:
            self._update_state()

    def _start_recording(self) -> None:
        if self.device is None:
            return
        try:
            if self.device.mode != "eeg":
                self._start_eeg()
            self.recording = RecordingBuffer(
                sampling_rate=self.device.sampling_rate,
                channel_names=self.device.channel_names,
                output_dir=Path(self.output_dir_edit.text()).expanduser(),
                display_filter_settings=self._display_filter_settings(),
                impedance_snapshot=self.last_impedance_snapshot,
            )
            self.recording.start()
            self.marker_table.setRowCount(0)
            self.recording_active = True
            self.last_recording_elapsed_seconds = 0.0
            self.recording_timer_label.setStyleSheet(
                "QLabel { background: #ffe6e6; border: 1px solid #dd7777; "
                "border-radius: 4px; padding: 6px; color: #8a0000; }"
            )
            self._update_recording_timer()
            self.status.setText("Recording raw EEG")
        except Exception as exc:
            self.recording = None
            self.recording_active = False
            self._show_error("Could not start recording", str(exc))
        finally:
            self._update_state()

    def _stop_recording(self) -> None:
        if not self.recording_active or self.recording is None:
            return
        try:
            npz_path, json_path, markers_path = self.recording.save()
            self.status.setText(
                f"Saved: {npz_path.name}, {json_path.name}, and {markers_path.name}"
            )
            QtWidgets.QMessageBox.information(
                self,
                "Recording saved",
                f"Saved raw EEG:\n{npz_path}\n\nSaved metadata:\n{json_path}\n\n"
                f"Saved manual markers:\n{markers_path}",
            )
        except Exception as exc:
            self._show_error("Could not save recording", str(exc))
        finally:
            self._update_recording_timer()
            self.recording_active = False
            self.recording = None
            self.recording_timer_label.setStyleSheet(
                "QLabel { background: #f1f1f1; border: 1px solid #cccccc; "
                "border-radius: 4px; padding: 6px; color: #333333; }"
            )
            self._update_state()

    def _add_manual_marker(self) -> None:
        """Add a manual marker at the current recording sample index."""
        if not self.recording_active or self.recording is None:
            self.status.setText("Manual marker ignored: recording is not active")
            return
        try:
            marker = self.recording.add_marker()
            self._append_marker_row(marker)
            self.status.setText(
                f"Added marker #{marker.marker_index} at "
                f"{self._format_elapsed(marker.time_seconds)} "
                f"(sample {marker.sample_index})"
            )
        except Exception as exc:
            self._show_error("Could not add marker", str(exc))

    def _append_marker_row(self, marker) -> None:
        """Append one marker to the visible marker table."""
        row = self.marker_table.rowCount()
        self.marker_table.insertRow(row)
        values = [
            str(marker.marker_index),
            self._format_elapsed(marker.time_seconds),
            str(marker.sample_index),
        ]
        for col, value in enumerate(values):
            item = QtWidgets.QTableWidgetItem(value)
            item.setFlags(item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            self.marker_table.setItem(row, col, item)
        self.marker_table.resizeColumnsToContents()

    def _poll_device(self) -> None:
        if self.device is None or not self.device.streaming:
            return
        try:
            if self.device.mode == "impedance":
                impedances = self.device.read_impedances()
                if impedances:
                    self._update_impedance_table(impedances)
            elif self.device.mode == "eeg":
                chunk = self.device.read_eeg_chunk()
                if chunk is None:
                    return
                self._append_live_buffer(chunk.eeg, chunk.timestamps)
                self.latest_chunk_shape = chunk.eeg.shape
                self.total_eeg_samples_read += int(chunk.eeg.shape[0])
                if self.recording_active and self.recording is not None:
                    self.recording.append(chunk.eeg, chunk.timestamps)
                    self._update_recording_timer()
                self._update_eeg_plot()
        except Exception as exc:
            self.poll_timer.stop()
            self._show_error("Acquisition error", str(exc))
            self._update_state()

    def _update_impedance_table(self, impedances: dict) -> None:
        """Update the impedance table and retain the latest snapshot for metadata."""
        threshold = self.impedance_threshold.value()
        self.impedance_table.setRowCount(len(impedances))
        snapshot_channels = []

        for row, (name, value_ohm) in enumerate(impedances.items()):
            value_ohm = float(value_ohm)
            value_kohm = value_ohm / 1000.0
            ok = value_kohm <= threshold
            status = "OK" if ok else "High"
            snapshot_channels.append(
                {
                    "channel": name,
                    "impedance_ohm": value_ohm,
                    "impedance_kohm": value_kohm,
                    "status": status,
                }
            )

            items = [
                QtWidgets.QTableWidgetItem(name),
                QtWidgets.QTableWidgetItem(f"{value_kohm:.2f} kΩ"),
                QtWidgets.QTableWidgetItem(status),
            ]
            for item in items:
                item.setFlags(item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
                item.setBackground(QtGui.QColor("#d9f2d9" if ok else "#ffd9d9"))
            for col, item in enumerate(items):
                self.impedance_table.setItem(row, col, item)

        self.last_impedance_snapshot = {
            "captured_at_local": datetime.now().astimezone().isoformat(),
            "threshold_kohm": threshold,
            "channels": snapshot_channels,
        }
        self.impedance_table.resizeColumnsToContents()

    def _append_live_buffer(self, eeg: np.ndarray, timestamps: np.ndarray) -> None:
        self.eeg_buffer.append(eeg)
        self.timestamp_buffer.append(timestamps)
        self.buffer_sample_count += eeg.shape[0]

        max_samples = int(self.window_seconds.value() * self.device.sampling_rate) if self.device else 0
        while self.buffer_sample_count > max_samples and self.eeg_buffer:
            removed = self.eeg_buffer.popleft()
            self.timestamp_buffer.popleft()
            self.buffer_sample_count -= removed.shape[0]

    def _current_live_buffer(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if not self.eeg_buffer or not self.timestamp_buffer:
            return None
        eeg = np.vstack(list(self.eeg_buffer))
        timestamps = np.concatenate(list(self.timestamp_buffer))
        return eeg, timestamps

    def _update_eeg_plot(self) -> None:
        if self.device is None:
            return
        current = self._current_live_buffer()
        if current is None:
            return
        eeg, timestamps = current
        n_channels = min(self.n_display_channels.value(), eeg.shape[1])
        plot_eeg = eeg[:, :n_channels]

        if self.filter_enabled.isChecked():
            plot_eeg = filter_for_display(
                plot_eeg,
                sampling_rate=self.device.sampling_rate,
                bandpass_low_hz=self.low_cut.value() if self.bandpass_enabled.isChecked() else None,
                bandpass_high_hz=self.high_cut.value() if self.bandpass_enabled.isChecked() else None,
                notch=self.notch_combo.currentText(),
            )
        else:
            plot_eeg = plot_eeg - np.nanmean(plot_eeg, axis=0, keepdims=True)

        # Use a sample-count based time axis for live display. The original
        # BrainFlow timestamps are saved with the raw data.
        n_samples = plot_eeg.shape[0]
        time_axis = (np.arange(n_samples, dtype=np.float64) - (n_samples - 1)) / float(
            self.device.sampling_rate
        )
        raw_robust_ptp = float(
            np.nanmedian(
                np.nanpercentile(plot_eeg, 99, axis=0)
                - np.nanpercentile(plot_eeg, 1, axis=0)
            )
        )
        scale = float(self.display_scale.value())
        mode = self.display_mode.currentText()

        if mode.startswith("Auto-normalized"):
            # Remove each channel's DC level and normalize each channel by its
            # own robust amplitude. For viewing only.
            denom = np.nanpercentile(np.abs(plot_eeg), 99, axis=0)
            denom[~np.isfinite(denom) | (denom <= 0)] = 1.0
            plot_eeg = plot_eeg / denom
            spacing = 2.0
            robust_ptp = float(
                np.nanmedian(
                    np.nanpercentile(plot_eeg, 99, axis=0)
                    - np.nanpercentile(plot_eeg, 1, axis=0)
                )
            )
            y_unit_text = "normalized"
        else:
            plot_eeg = plot_eeg * scale
            spacing = self.y_spacing.value()
            robust_ptp = float(
                np.nanmedian(
                    np.nanpercentile(plot_eeg, 99, axis=0)
                    - np.nanpercentile(plot_eeg, 1, axis=0)
                )
            )
            y_unit_text = "display units"

        while len(self.curves) < n_channels:
            color = pg.intColor(len(self.curves), hues=max(8, n_channels), values=1, maxValue=220)
            curve = self.plot_widget.plot(pen=pg.mkPen(color=color, width=1.2))
            self.curves.append(curve)
        for curve in self.curves[n_channels:]:
            curve.clear()

        labels = self.device.channel_names[:n_channels]
        y_ticks = [((n_channels - i - 1) * spacing, label) for i, label in enumerate(labels)]
        self.plot_widget.getAxis("left").setTicks([y_ticks])
        self.plot_widget.setYRange(-spacing, n_channels * spacing, padding=0.05)

        plot_motion = self.plot_motion.currentText()
        if plot_motion.startswith("Sweep"):
            self._draw_sweep_plot(plot_eeg, spacing, n_channels)
        else:
            self._draw_scrolling_plot(plot_eeg, time_axis, spacing, n_channels)

        chunk_text = ""
        if self.latest_chunk_shape is not None:
            chunk_text = f"; latest chunk={self.latest_chunk_shape[0]}x{self.latest_chunk_shape[1]}"
        if self.recording_active and self.recording is not None:
            elapsed_text = self._format_elapsed(self._recording_elapsed_seconds())
            self.status.setText(
                f"Recording raw EEG: {elapsed_text}, {self.recording.n_samples} samples; "
                f"mode={mode}; plot={plot_motion}; raw median p99-p01={raw_robust_ptp:.3g}; "
                f"display median p99-p01={robust_ptp:.3g} {y_unit_text}{chunk_text}"
            )
        else:
            self.status.setText(
                f"Live EEG running: {self.total_eeg_samples_read} samples read; "
                f"{eeg.shape[0]} samples in view; mode={mode}; plot={plot_motion}; raw median p99-p01={raw_robust_ptp:.3g}; "
                f"display median p99-p01={robust_ptp:.3g} {y_unit_text}{chunk_text}"
            )



    def _draw_scrolling_plot(
        self, plot_eeg: np.ndarray, time_axis: np.ndarray, spacing: float, n_channels: int
    ) -> None:
        """Draw a conventional scrolling window with the newest sample at the right edge."""
        self.sweep_cursor_line.setVisible(False)
        for ch in range(n_channels):
            y = plot_eeg[:, ch] + (n_channels - ch - 1) * spacing
            self.curves[ch].setData(time_axis, y)
        self.plot_widget.setLabel("bottom", "Time before newest sample", units="s")
        self.plot_widget.setXRange(-self.window_seconds.value(), 0, padding=0)

    def _draw_sweep_plot(self, plot_eeg: np.ndarray, spacing: float, n_channels: int) -> None:
        """Draw a fixed-axis sweep display with a left-to-right update cursor.

        The x-axis stays fixed from 0 to the selected window length. Incoming
        samples are written at their modulo position on that axis, and a vertical
        cursor marks the next write position. This avoids the right-to-left
        motion of a scrolling strip chart and is closer to common EEG review
        displays.
        """
        if self.device is None:
            return
        fs = float(self.device.sampling_rate)
        max_samples = max(1, int(self.window_seconds.value() * fs))
        n_samples = plot_eeg.shape[0]
        first_global_index = max(0, self.total_eeg_samples_read - n_samples)

        sweep = np.full((max_samples, n_channels), np.nan, dtype=np.float64)
        positions = (np.arange(first_global_index, first_global_index + n_samples) % max_samples).astype(int)
        valid = positions < max_samples
        sweep[positions[valid], :] = plot_eeg[valid, :n_channels]

        cursor_index = int(self.total_eeg_samples_read % max_samples)
        # Leave a narrow blank band immediately ahead of the cursor so the
        # boundary between freshly written samples and older samples is visible.
        blank_samples = max(2, int(0.025 * fs))
        blank_indices = (cursor_index + np.arange(blank_samples)) % max_samples
        sweep[blank_indices, :] = np.nan

        x_axis = np.arange(max_samples, dtype=np.float64) / fs
        for ch in range(n_channels):
            y = sweep[:, ch] + (n_channels - ch - 1) * spacing
            self.curves[ch].setData(x_axis, y)

        cursor_time = cursor_index / fs
        self.sweep_cursor_line.setPos(cursor_time)
        self.sweep_cursor_line.setVisible(True)
        self.plot_widget.setLabel("bottom", "Sweep time", units="s")
        self.plot_widget.setXRange(0, self.window_seconds.value(), padding=0)

    @staticmethod
    def _format_elapsed(seconds: float) -> str:
        """Format elapsed recording time as HH:MM:SS.t."""
        seconds = max(0.0, float(seconds))
        total_seconds = int(seconds)
        tenths = int((seconds - total_seconds) * 10)
        hours, remainder = divmod(total_seconds, 3600)
        minutes, secs = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{tenths:d}"

    def _recording_elapsed_seconds(self) -> float:
        """Return sample-based recording duration for manual time notes."""
        if self.recording is None or self.device is None:
            return self.last_recording_elapsed_seconds
        elapsed = self.recording.n_samples / float(self.device.sampling_rate)
        self.last_recording_elapsed_seconds = elapsed
        return elapsed

    def _update_recording_timer(self) -> None:
        """Update the visible recording timer.

        The value is sample-based, not wall-clock based. This makes manually
        recorded time points directly compatible with sample-based cropping
        during offline analysis.
        """
        elapsed = self._recording_elapsed_seconds()
        self.recording_timer_label.setText(f"Recording time: {self._format_elapsed(elapsed)}")

    def _clear_buffers(self) -> None:
        self.eeg_buffer.clear()
        self.timestamp_buffer.clear()
        self.buffer_sample_count = 0
        self.total_eeg_samples_read = 0
        self.latest_chunk_shape = None
        for curve in self.curves:
            curve.clear()
        if hasattr(self, "sweep_cursor_line"):
            self.sweep_cursor_line.setVisible(False)

    def _display_filter_settings(self) -> dict:
        bandpass_enabled = self.bandpass_enabled.isChecked()
        return {
            "enabled": self.filter_enabled.isChecked(),
            "bandpass_enabled": bandpass_enabled,
            "bandpass_low_hz": self.low_cut.value() if bandpass_enabled else None,
            "bandpass_high_hz": self.high_cut.value() if bandpass_enabled else None,
            "notch": self.notch_combo.currentText(),
            "display_mode": self.display_mode.currentText(),
            "display_scale": self.display_scale.value(),
            "plot_motion": self.plot_motion.currentText(),
            "note": "These settings affect display only; raw EEG is saved unfiltered and unscaled.",
        }

    def _choose_output_dir(self) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose recording output directory")
        if path:
            self.output_dir_edit.setText(path)

    def _update_state(self) -> None:
        connected = self.device is not None and self.device.connected
        streaming = connected and bool(self.device.streaming)
        mode = self.device.mode if connected else None

        self.connect_btn.setEnabled(not connected)
        self.disconnect_btn.setEnabled(connected and not self.recording_active)
        self.board_combo.setEnabled(not connected)
        self.fs_combo.setEnabled(not connected)
        self.serial_edit.setEnabled(not connected)
        self.impedance_btn.setEnabled(connected and not self.recording_active)
        self.eeg_btn.setEnabled(connected and not self.recording_active)
        self.record_btn.setEnabled(connected and not self.recording_active)
        self.stop_record_btn.setEnabled(self.recording_active)
        self.output_dir_edit.setEnabled(not self.recording_active)
        self.output_browse_btn.setEnabled(not self.recording_active)
        self.marker_btn.setEnabled(self.recording_active)

        if streaming and mode == "impedance":
            self.impedance_btn.setText("Restart impedance check")
            self.eeg_btn.setText("Start live EEG")
        elif streaming and mode == "eeg":
            self.impedance_btn.setText("Start impedance check")
            self.eeg_btn.setText("Restart live EEG")
        else:
            self.impedance_btn.setText("Start impedance check")
            self.eeg_btn.setText("Start live EEG")

    def _show_error(self, title: str, message: str) -> None:
        QtWidgets.QMessageBox.critical(self, title, message)
        self.status.setText(f"{title}: {message}")

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802 - Qt API name
        if self.recording_active:
            answer = QtWidgets.QMessageBox.question(
                self,
                "Recording is active",
                "Stop and save the recording before closing?",
                QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
            )
            if answer == QtWidgets.QMessageBox.StandardButton.Yes:
                self._stop_recording()
            else:
                event.ignore()
                return
        if self.device is not None:
            self.device.disconnect()
        event.accept()


def run(default_board: str = "ant", channel_names: Optional[List[str]] = None) -> int:
    app = QtWidgets.QApplication(sys.argv)
    pg.setConfigOptions(antialias=True)
    window = MainWindow(default_board=default_board, channel_names=channel_names)
    window.show()
    return app.exec()
