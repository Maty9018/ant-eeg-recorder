"""Launch the minimal ANT EE-511 GUI."""

from __future__ import annotations

import argparse
from pathlib import Path

from ant_eeg_mvp.ant_device import load_channel_names
from ant_eeg_mvp.gui import run


def main() -> int:
    parser = argparse.ArgumentParser(description="ANT EE-511 minimal EEG recorder GUI")
    parser.add_argument(
        "--channel-names",
        type=Path,
        default=Path(__file__).resolve().parent / "channel_names.json",
        help="Path to a JSON/TXT/CSV file containing 24 EEG channel names.",
    )
    args = parser.parse_args()
    channel_names = load_channel_names(args.channel_names) if args.channel_names.exists() else None
    return run(channel_names=channel_names)


if __name__ == "__main__":
    raise SystemExit(main())
