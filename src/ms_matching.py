import numpy as np

def match_ms_peaks_best_per_peak(uv_peaks, ms_times, ms_spectra, mz_targets, rt_window=0.05, mz_tolerance=0.5):
    """
    For each UV peak, find the best (highest intensity) MS match among the Excel m/z targets.
    Returns: list of dicts, one per UV peak (with keys: type, ms_rt, uv_rt, mz, intensity, area)
    """
    matches = []
    for peak in uv_peaks:
        rt = peak['rt']
        area = peak['area']
        left = peak.get('left', None)
        right = peak.get('right', None)
        best = None
        best_intensity = -np.inf
        best_info = None
        for j, ms_rt in enumerate(ms_times):
            if abs(ms_rt - rt) <= rt_window:
                mzs = ms_spectra[j]['mz']
                ints = ms_spectra[j]['intensity']
                for i, mz_target in enumerate(mz_targets):
                    if isinstance(mz_target, dict):
                        mz_val = mz_target.get('mz', None)
                        mtype = mz_target.get('type', f'mol_{i+1}')
                    else:
                        mz_val = mz_target
                        mtype = f'mol_{i+1}'
                    if mz_val is None:
                        continue
                    # Add +1 for positive ionization mode [M+H]+
                    mz_val_protonated = mz_val + 1.0
                    mz_mask = np.abs(mzs - mz_val_protonated) <= mz_tolerance
                    if np.any(mz_mask):
                        idx = np.argmax(ints[mz_mask])
                        intensity = ints[mz_mask][idx]
                        if intensity > best_intensity:
                            best_intensity = intensity
                            best_info = {
                                'type': mtype,
                                'ms_rt': ms_rt,
                                'uv_rt': rt,
                                'mz': mz_val_protonated,
                                'intensity': intensity,
                                'area': area,
                                'left': left,
                                'right': right
                            }
        if best_info is not None:
            matches.append(best_info)
    return matches
