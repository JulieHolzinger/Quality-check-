import numpy as np
from scipy.signal import find_peaks, peak_widths, savgol_filter
from scipy.integrate import simpson

def detect_uv_peaks(times, intensities, rt_range, min_prominence=0.01, min_height=0.0, min_width=0.0, smoothing_enable=False, smoothing_window_points=9, smoothing_poly_order=2, baseline_enable=False, baseline_lambda=1e5, baseline_p=0.001, integration_method="simpson", interp_factor=10, blank_trace=None):
    rt_mask = (times >= rt_range[0]) & (times <= rt_range[1])
    filtered_times = times[rt_mask]
    filtered_intensities = intensities[rt_mask].astype(float)
    # Blank subtraction
    if blank_trace is not None:
        blank_times, blank_intensities = blank_trace
        b_interp = np.interp(filtered_times, blank_times, blank_intensities, left=blank_intensities[0], right=blank_intensities[-1])
        filtered_intensities = filtered_intensities - b_interp
        filtered_intensities[filtered_intensities < 0] = 0.0
    # Smoothing
    if smoothing_enable and len(filtered_intensities) >= smoothing_window_points and smoothing_window_points >= 5:
        if smoothing_window_points % 2 == 0:
            smoothing_window_points += 1
        if smoothing_window_points > len(filtered_intensities):
            smoothing_window_points = len(filtered_intensities) - 1 if len(filtered_intensities) % 2 == 0 else len(filtered_intensities)
        try:
            filtered_intensities = savgol_filter(filtered_intensities, smoothing_window_points, smoothing_poly_order)
            filtered_intensities[filtered_intensities < 0] = 0.0
        except Exception:
            pass
    if len(filtered_intensities) == 0:
        return []
    peaks, _ = find_peaks(filtered_intensities, height=min_height, prominence=min_prominence)
    if len(peaks) == 0:
        return []
    # Get left/right bases at baseline (rel_height=1.0)
    results_full = peak_widths(filtered_intensities, peaks, rel_height=0.7)
    left_bases = results_full[2]
    right_bases = results_full[3]
    peak_list = []
    for i, peak_idx in enumerate(peaks):
        rt = filtered_times[peak_idx]
        if rt < 1.5:
            continue
        height = filtered_intensities[peak_idx]
        left_idx = int(np.floor(left_bases[i]))
        right_idx = int(np.ceil(right_bases[i]))
        left_idx = max(left_idx, 0)
        right_idx = min(right_idx, len(filtered_times) - 1)
        area_times = filtered_times[left_idx:right_idx+1]
        area_intensities = filtered_intensities[left_idx:right_idx+1]
        area = simpson(area_intensities, area_times) if len(area_times) > 1 else 0.0
        peak_list.append({"rt": rt, "intensity": height, "area": area, "left": filtered_times[left_idx], "right": filtered_times[right_idx]})
    return peak_list
