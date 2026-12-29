"""Raw EEG recording buffer, manual marker handling, and file writer."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class RecordingMarker:
    """Manual marker created during recording.

    Markers are intentionally minimal. The experimenter can write the meaning of
    each marker by hand in the experiment logbook.
    """

    marker_index: int
    sample_index: int
    time_seconds: float
    wall_time_local: str

    def as_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable representation of the marker."""
        return {
            "marker_index": self.marker_index,
            "sample_index": self.sample_index,
            "time_seconds": self.time_seconds,
            "wall_time_local": self.wall_time_local,
        }


@dataclass
class RecordingBuffer:
    """Collect raw EEG chunks, manual markers, and save them with metadata."""

    sampling_rate: int
    channel_names: List[str]
    output_dir: Path
    display_filter_settings: Dict[str, object]
    impedance_snapshot: Optional[Dict[str, object]] = None
    chunks: List[np.ndarray] = field(default_factory=list)
    timestamp_chunks: List[np.ndarray] = field(default_factory=list)
    markers: List[RecordingMarker] = field(default_factory=list)
    started_at: Optional[datetime] = None

    def start(self) -> None:
        """Reset the buffer and start a new recording session."""
        self.chunks.clear()
        self.timestamp_chunks.clear()
        self.markers.clear()
        self.started_at = datetime.now().astimezone()
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def n_samples(self) -> int:
        """Number of raw EEG samples currently stored in memory."""
        return int(sum(chunk.shape[0] for chunk in self.chunks))

    def append(self, eeg: np.ndarray, timestamps: np.ndarray) -> None:
        """Append one raw EEG chunk and its BrainFlow timestamps."""
        if self.started_at is None:
            raise RuntimeError("Recording has not been started.")
        if eeg.size == 0:
            return
        self.chunks.append(np.asarray(eeg, dtype=np.float64).copy())
        self.timestamp_chunks.append(np.asarray(timestamps, dtype=np.float64).copy())

    def add_marker(self) -> RecordingMarker:
        """Add a minimal manual marker at the current sample-based recording time.

        Markers are stored separately from the raw EEG matrix. They do not add a
        trigger channel and do not modify the saved raw EEG samples.
        """
        if self.started_at is None:
            raise RuntimeError("Recording has not been started.")
        sample_index = self.n_samples
        time_seconds = sample_index / float(self.sampling_rate)
        marker = RecordingMarker(
            marker_index=len(self.markers) + 1,
            sample_index=sample_index,
            time_seconds=time_seconds,
            wall_time_local=datetime.now().astimezone().isoformat(),
        )
        self.markers.append(marker)
        return marker

    def save(self, prefix: str = "ant_eeg") -> Tuple[Path, Path, Path]:
        """Save raw EEG, metadata, and manual marker events.

        Returns:
            Paths to the ``.npz`` data file, metadata JSON file, and markers CSV
            file, in that order.
        """
        if self.started_at is None:
            raise RuntimeError("Recording has not been started.")
        if not self.chunks:
            raise RuntimeError("No EEG samples were recorded.")

        raw_eeg = np.vstack(self.chunks)
        timestamps = np.concatenate(self.timestamp_chunks)
        started = self.started_at
        stopped = datetime.now().astimezone()
        stem = f"{prefix}_{started.strftime('%Y%m%d_%H%M%S')}"

        npz_path = self.output_dir / f"{stem}.npz"
        json_path = self.output_dir / f"{stem}_metadata.json"
        markers_path = self.output_dir / f"{stem}_markers.csv"

        marker_sample_indices = np.array([m.sample_index for m in self.markers], dtype=np.int64)
        marker_times_seconds = np.array([m.time_seconds for m in self.markers], dtype=np.float64)
        marker_wall_times = np.array([m.wall_time_local for m in self.markers], dtype=object)

        np.savez_compressed(
            npz_path,
            raw_eeg=raw_eeg,
            timestamps=timestamps,
            sampling_rate=np.array([self.sampling_rate], dtype=np.int64),
            channel_names=np.array(self.channel_names, dtype=object),
            marker_sample_indices=marker_sample_indices,
            marker_times_seconds=marker_times_seconds,
            marker_wall_times_local=marker_wall_times,
        )

        with markers_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "marker_index",
                    "sample_index",
                    "time_seconds",
                    "wall_time_local",
                ],
            )
            writer.writeheader()
            for marker in self.markers:
                writer.writerow(marker.as_dict())

        marker_dicts = [marker.as_dict() for marker in self.markers]
        metadata = {
            "format_version": 3,
            "data_file": npz_path.name,
            "markers_file": markers_path.name,
            "raw_eeg_shape": list(raw_eeg.shape),
            "timestamp_shape": list(timestamps.shape),
            "sampling_rate_hz": self.sampling_rate,
            "channel_names": self.channel_names,
            "units": {
                "raw_eeg": "Values as returned by BrainFlow for the EE-511. No scaling or filtering is applied.",
                "timestamps": "Unix timestamp seconds from BrainFlow",
                "marker_times_seconds": "Seconds from recording start, computed from sample count and sampling rate",
                "marker_sample_indices": "Zero-based sample index in the saved raw_eeg array",
            },
            "started_at_local": started.isoformat(),
            "stopped_at_local": stopped.isoformat(),
            "duration_seconds_from_samples": raw_eeg.shape[0] / float(self.sampling_rate),
            "manual_markers": marker_dicts,
            "impedance_snapshot_before_recording": self.impedance_snapshot,
            "display_filter_only": self.display_filter_settings,
            "note": "The saved raw_eeg array is not filtered, scaled, or modified by GUI display settings or manual markers. Manual markers are saved as separate metadata and CSV rows.",
        }
        json_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        return npz_path, json_path, markers_path
