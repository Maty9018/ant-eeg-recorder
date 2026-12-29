"""ANT Neuro EE-511 acquisition wrapper built on BrainFlow.

This module intentionally contains no GUI code. It provides a small, testable
adapter around the BrainFlow BoardShim API for three tasks:

1. connect to an ANT Neuro EE-511 board;
2. switch between impedance and EEG streaming modes;
3. return data chunks in a GUI-friendly shape: samples x channels.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, OrderedDict as OrderedDictType
from collections import OrderedDict

import numpy as np

from brainflow.board_shim import (
    BoardIds,
    BoardShim,
    BrainFlowError,
    BrainFlowExitCodes,
    BrainFlowInputParams,
)


BoardKind = Literal["ant"]


DEFAULT_EE511_SAMPLING_RATES = [500, 512, 1000, 1024, 2000, 2048, 4000, 4096]
DEFAULT_EE511_CHANNEL_NAMES = [f"Ch-{i:02d}" for i in range(1, 25)]


def load_channel_names(path: Optional[Path | str]) -> Optional[List[str]]:
    """Load EEG channel names from a JSON, CSV, or plain text file.

    Supported formats:
    - JSON list: ["Fp1", "Fp2", ...]
    - JSON object: {"channel_names": ["Fp1", "Fp2", ...]}
    - text/CSV: one channel name per line, or a single comma-separated line

    Empty lines and lines starting with "#" are ignored. The caller validates
    whether the number of labels matches the number of EEG channels reported by
    BrainFlow.
    """
    if path is None:
        return None

    channel_path = Path(path)
    if not channel_path.exists():
        raise FileNotFoundError(f"Channel-name file not found: {channel_path}")

    text = channel_path.read_text(encoding="utf-8-sig").strip()
    if not text:
        raise ValueError(f"Channel-name file is empty: {channel_path}")

    if channel_path.suffix.lower() == ".json":
        payload = json.loads(text)
        if isinstance(payload, dict):
            payload = payload.get("channel_names")
        if not isinstance(payload, list):
            raise ValueError("JSON channel-name file must be a list or contain a 'channel_names' list.")
        names = [str(item).strip() for item in payload]
    else:
        lines = [line.strip() for line in text.splitlines()]
        lines = [line for line in lines if line and not line.startswith("#")]
        if len(lines) == 1 and "," in lines[0]:
            names = [item.strip() for item in lines[0].split(",")]
        else:
            names = lines

    names = [name for name in names if name]
    if not names:
        raise ValueError(f"No channel names found in: {channel_path}")
    return names


@dataclass
class EEGChunk:
    """One EEG data chunk returned by BrainFlow.

    Attributes:
        eeg: EEG samples with shape ``samples x eeg_channels``.
        timestamps: BrainFlow timestamps with shape ``samples``. Values are Unix
            timestamps in seconds when provided by the board.
        raw_board_data: Original BrainFlow matrix with shape
            ``brainflow_rows x samples``. The recording path saves ``eeg`` and
            ``timestamps``.
    """

    eeg: np.ndarray
    timestamps: np.ndarray
    raw_board_data: np.ndarray


class ANTDevice:
    """Small BrainFlow adapter for ANT EE-511 acquisition."""

    def __init__(
        self,
        board_kind: BoardKind = "ant",
        sampling_rate: int = 2048,
        serial_number: str = "",
        drop_startup_seconds: float = 1.0,
        channel_names: Optional[List[str]] = None,
    ) -> None:
        self.board_kind = board_kind
        self.requested_sampling_rate = int(sampling_rate)
        self.sampling_rate = int(sampling_rate)
        self.serial_number = serial_number.strip()
        self.drop_startup_seconds = float(drop_startup_seconds)
        self.channel_names = list(channel_names or DEFAULT_EE511_CHANNEL_NAMES)

        self.board_id = self._resolve_board_id(board_kind)
        self.board: Optional[BoardShim] = None
        self.board_info: Dict[str, Any] = {}

        self.eeg_channel_indices: List[int] = []
        self.timestamp_channel_index: Optional[int] = None
        self.resistance_channel_indices: List[int] = []
        self.resistance_channel_names: List[str] = []

        self.connected = False
        self.streaming = False
        self.mode: Optional[Literal["eeg", "impedance"]] = None
        self._stream_started_at: Optional[float] = None

    @staticmethod
    def _resolve_board_id(board_kind: BoardKind) -> int:
        if board_kind == "ant":
            return BoardIds.ANT_NEURO_EE_511_BOARD.value
        raise ValueError(f"Unsupported board kind: {board_kind}")

    def connect(self) -> None:
        """Prepare a BrainFlow session.

        This does not start streaming. Call ``start_impedance_stream`` or
        ``start_eeg_stream`` afterwards.
        """
        if self.connected:
            return

        BoardShim.disable_board_logger()
        params = BrainFlowInputParams()
        if self.serial_number:
            params.serial_number = self.serial_number

        try:
            self.board = BoardShim(self.board_id, params)
            self.board.prepare_session()
        except BrainFlowError as exc:
            if exc.exit_code == BrainFlowExitCodes.BOARD_NOT_READY_ERROR:
                raise ConnectionError(
                    "No ANT amplifier was found. Check the driver installation, "
                    "USB connection, and whether another program is already using the amplifier."
                ) from exc
            raise

        self._load_board_metadata()
        self.connected = True

    def _load_board_metadata(self) -> None:
        assert self.board is not None

        # Read the sampling rates and input ranges reported by the amplifier.
        try:
            self.board_info = json.loads(self.board.config_board("get_info"))
        except Exception:
            self.board_info = {}

        self.eeg_channel_indices = list(BoardShim.get_eeg_channels(self.board_id))
        self.resistance_channel_indices = self._safe_get_resistance_channels()
        self.timestamp_channel_index = self._safe_get_timestamp_channel()

        if len(self.channel_names) != len(self.eeg_channel_indices):
            self.channel_names = [f"EEG-{idx}" for idx in self.eeg_channel_indices]

        self.sampling_rate = self._choose_sampling_rate(self.requested_sampling_rate)

        if self.board_kind == "ant":
            self._configure_ant_sampling_and_ranges()

        self.resistance_channel_names = self._make_resistance_channel_names(
            len(self.resistance_channel_indices)
        )

    def _safe_get_resistance_channels(self) -> List[int]:
        try:
            return list(BoardShim.get_resistance_channels(self.board_id))
        except Exception:
            return []

    def _safe_get_timestamp_channel(self) -> Optional[int]:
        try:
            return int(BoardShim.get_timestamp_channel(self.board_id))
        except Exception:
            return None

    def _choose_sampling_rate(self, requested: int) -> int:
        rates = self.board_info.get("sampling_rates") or DEFAULT_EE511_SAMPLING_RATES
        try:
            rates = [int(rate) for rate in rates]
        except Exception:
            rates = DEFAULT_EE511_SAMPLING_RATES
        return min(rates, key=lambda rate: abs(rate - requested))

    def _configure_ant_sampling_and_ranges(self) -> None:
        assert self.board is not None
        self.board.config_board(f"sampling_rate:{self.sampling_rate}")

        reference_ranges = self.board_info.get("reference_ranges") or []
        bipolar_ranges = self.board_info.get("bipolar_ranges") or []

        if reference_ranges:
            self.board.config_board(f"reference_range:{max(reference_ranges)}")
        if bipolar_ranges:
            self.board.config_board(f"bipolar_range:{max(bipolar_ranges)}")

    def _make_resistance_channel_names(self, n_channels: int) -> List[str]:
        if n_channels == 0:
            return []
        if n_channels == len(self.channel_names):
            return list(self.channel_names)
        if n_channels == len(self.channel_names) + 2:
            return list(self.channel_names) + ["REF", "GND"]
        if n_channels == len(self.channel_names) + 6:
            return list(self.channel_names) + ["BIP-1", "BIP-2", "BIP-3", "BIP-4", "REF", "GND"]
        return [f"Imp-{i + 1:02d}" for i in range(n_channels)]

    def start_impedance_stream(self) -> None:
        """Switch the board to impedance mode and start streaming."""
        self._require_connected()
        self._stop_stream_if_needed()

        assert self.board is not None
        if self.board_kind == "ant":
            self.board.config_board("impedance_mode:1")
        self.board.start_stream()
        self.streaming = True
        self.mode = "impedance"
        self._stream_started_at = time.time()

    def read_impedances(self) -> "OrderedDictType[str, float]":
        """Read latest impedance values in Ohm.

        Returns an ordered mapping of channel label to impedance in Ohm. The
        mapping is empty when the amplifier has not returned impedance values.
        """
        self._require_streaming("impedance")

        if not self.resistance_channel_indices:
            return OrderedDict()

        assert self.board is not None
        data = self.board.get_board_data()
        if data.size == 0 or data.shape[1] == 0:
            return OrderedDict()

        values = data[self.resistance_channel_indices, -1]
        return OrderedDict(
            (name, float(value))
            for name, value in zip(self.resistance_channel_names, values)
        )

    def start_eeg_stream(self) -> None:
        """Switch the board to EEG mode and start streaming."""
        self._require_connected()
        self._stop_stream_if_needed()

        assert self.board is not None
        if self.board_kind == "ant":
            self.board.config_board("impedance_mode:0")
        self.board.start_stream()
        self.streaming = True
        self.mode = "eeg"
        self._stream_started_at = time.time()

    def read_eeg_chunk(self) -> Optional[EEGChunk]:
        """Read and clear the latest BrainFlow buffer.

        Returns ``None`` when no samples are available or while the configured
        startup period is being discarded.
        """
        self._require_streaming("eeg")
        assert self.board is not None

        data = self.board.get_board_data()
        if data.size == 0 or data.shape[1] == 0:
            return None

        if self._stream_started_at is not None:
            elapsed = time.time() - self._stream_started_at
            if elapsed < self.drop_startup_seconds:
                return None

        eeg = data[self.eeg_channel_indices, :].T.astype(np.float64, copy=True)

        if self.timestamp_channel_index is not None and self.timestamp_channel_index < data.shape[0]:
            timestamps = data[self.timestamp_channel_index, :].astype(np.float64, copy=True)
        else:
            # Used only if the board reports no timestamp channel: local clock time.
            n_samples = eeg.shape[0]
            now = time.time()
            timestamps = now - (np.arange(n_samples - 1, -1, -1) / self.sampling_rate)

        return EEGChunk(eeg=eeg, timestamps=timestamps, raw_board_data=data)

    def stop_stream(self) -> None:
        self._stop_stream_if_needed()
        self.mode = None

    def disconnect(self) -> None:
        self._stop_stream_if_needed()
        if self.board is not None:
            try:
                self.board.release_session()
            finally:
                self.board = None
        self.connected = False
        self.mode = None

    def _stop_stream_if_needed(self) -> None:
        if self.board is not None and self.streaming:
            try:
                self.board.stop_stream()
            finally:
                self.streaming = False
                self._stream_started_at = None

    def _require_connected(self) -> None:
        if not self.connected or self.board is None:
            raise RuntimeError("Device is not connected.")

    def _require_streaming(self, expected_mode: Literal["eeg", "impedance"]) -> None:
        self._require_connected()
        if not self.streaming or self.mode != expected_mode:
            raise RuntimeError(f"Device is not streaming in {expected_mode!r} mode.")

    def __enter__(self) -> "ANTDevice":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.disconnect()
