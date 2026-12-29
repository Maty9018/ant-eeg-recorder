"""Display-only online filtering helpers.

The functions in this module are intended for visualization only. Save raw EEG
before calling these functions, then filter a copy for plotting.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
from brainflow.data_filter import DataFilter, DetrendOperations, FilterTypes, NoiseTypes


NotchSetting = Literal["none", "50", "60"]


def filter_for_display(
    eeg_samples: np.ndarray,
    sampling_rate: int,
    bandpass_low_hz: Optional[float] = 1.0,
    bandpass_high_hz: Optional[float] = 40.0,
    notch: NotchSetting = "50",
    order: int = 4,
) -> np.ndarray:
    """Return a filtered copy of EEG data for plotting.

    Args:
        eeg_samples: EEG array with shape ``samples x channels``.
        sampling_rate: Sampling rate in Hz.
        bandpass_low_hz: Lower cutoff for display bandpass. Use ``None`` to skip.
        bandpass_high_hz: Upper cutoff for display bandpass. Use ``None`` to skip.
        notch: ``"50"``, ``"60"``, or ``"none"``.
        order: IIR filter order.

    Returns:
        Filtered copy with the same shape as input.
    """
    if eeg_samples.size == 0:
        return eeg_samples.copy()

    filtered = np.asarray(eeg_samples, dtype=np.float64).copy()
    n_samples, n_channels = filtered.shape

    # BrainFlow IIR filters are not useful on extremely short buffers.
    if n_samples < max(16, int(0.25 * sampling_rate)):
        filtered -= np.nanmean(filtered, axis=0, keepdims=True)
        return filtered

    low = bandpass_low_hz
    high = bandpass_high_hz
    use_bandpass = low is not None and high is not None and 0 < low < high < sampling_rate / 2

    for ch in range(n_channels):
        channel_data = filtered[:, ch]
        try:
            DataFilter.detrend(channel_data, DetrendOperations.CONSTANT.value)
            if use_bandpass:
                center = (float(low) + float(high)) / 2.0
                width = float(high) - float(low)
                DataFilter.perform_bandpass(
                    channel_data,
                    int(sampling_rate),
                    center,
                    width,
                    int(order),
                    FilterTypes.BUTTERWORTH.value,
                    0,
                )
            if notch == "50":
                DataFilter.remove_environmental_noise(
                    channel_data,
                    int(sampling_rate),
                    NoiseTypes.FIFTY.value,
                )
            elif notch == "60":
                DataFilter.remove_environmental_noise(
                    channel_data,
                    int(sampling_rate),
                    NoiseTypes.SIXTY.value,
                )
        except Exception:
            # If a filter cannot be applied, show the mean-centred signal.
            channel_data -= np.nanmean(channel_data)

    return filtered
