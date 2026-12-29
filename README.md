# ANT Neuro EE-511 EEG Recorder

A small GUI for recording EEG with the ANT Neuro EE-511 (eego 24) amplifier, based on [BrainFlow](https://brainflow.org).

## Functions

- electrode impedance check;
- live EEG display with an optional display-only filter;
- saving of raw, unfiltered EEG;
- manual markers during recording.

Hardware triggers and real-time data output are not included.

## Requirements

- 64-bit Python 3.11
- the packages listed in `requirements.txt`
- the ANT Neuro eego amplifier driver

## Installation

With conda:

```bash
conda env create -f environment.yml
conda activate ant-eeg-mvp
```

With pip:

```bash
python -m pip install -r requirements.txt
```

## Usage

```bash
python run_gui.py
```

1. Select a sampling rate and click `Connect`. The serial number is only needed when several amplifiers are connected.
2. Click `Start impedance check` and prepare the cap.
3. Click `Start live EEG` to view the signals.
4. Click `Start recording`.
5. Click `Mark` or press `M` to add a marker.
6. Click `Stop & save`.

If the amplifier is not found, check the driver, the USB connection and the power, and close other software that uses the amplifier.

## Display settings

Display settings never change the saved data. The 50 Hz notch filter is on by default (60 Hz is available). The bandpass filter is off by default.

- `Auto-normalized` centres and scales each channel independently.
- `Absolute scale` uses the `Display scale` and `Y spacing` settings.

## Saved files

Each recording is saved in the selected output folder as three files:

| File | Content |
|---|---|
| `ant_eeg_YYYYMMDD_HHMMSS.npz` | raw EEG, timestamps, sampling rate, channel names, markers |
| `ant_eeg_YYYYMMDD_HHMMSS_metadata.json` | recording settings, start and stop time, markers, last impedance check |
| `ant_eeg_YYYYMMDD_HHMMSS_markers.csv` | markers |

`raw_eeg` has the shape samples x channels and contains the values returned by BrainFlow, without scaling or filtering. Marker times are counted in samples from the start of the recording.

```python
import numpy as np

data = np.load("ant_eeg_YYYYMMDD_HHMMSS.npz", allow_pickle=True)
eeg = data["raw_eeg"]
fs = int(data["sampling_rate"][0])
```

## Channel labels

Channel labels are read from `channel_names.json`, which lists 24 names in acquisition order. Adapt this file to the cap in use, or pass another file:

```bash
python run_gui.py --channel-names path/to/channel_names.json
```

## Notice

For research use only. This software is not a medical device and is provided without warranty. It is not affiliated with or endorsed by ANT Neuro.
