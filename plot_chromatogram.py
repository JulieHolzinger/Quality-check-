import os
import matplotlib.pyplot as plt
from src.data_loader import DataLoader, load_config
from src.peak_detection import detect_uv_peaks
from src.ms_matching import match_ms_peaks_best_per_peak
import numpy as np

def get_blank_trace(data_loader, config):
    uv_cfg = config.get('peak_detection', {}).get('uv', {})
    if not uv_cfg.get('subtract_blank', False):
        return None
    blank_file = os.path.join(data_loader.spectra_dir, data_loader.uv_subdir, 'blank(PDA-Ch1).CDF')
    if not os.path.exists(blank_file):
        print(f"Blank file not found: {blank_file}")
        return None
    try:
        import netCDF4
        with netCDF4.Dataset(blank_file, 'r') as nc:
            if 'ordinate_values' in nc.variables:
                intensities = np.array(nc.variables['ordinate_values'][:])
            else:
                print("No ordinate_values found in blank CDF file")
                return None
            if 'actual_sampling_interval' in nc.variables:
                interval = nc.variables['actual_sampling_interval'][0]
            else:
                interval = 1.0
            times = np.arange(0, interval * len(intensities), interval) / 60.0
            min_length = min(len(times), len(intensities))
            times = times[:min_length]
            intensities = intensities[:min_length]
            return times, intensities
    except Exception as e:
        print(f"Error loading blank UV data: {e}")
        return None

def get_best_per_molecule(matches):
    # For each molecule type, keep only the match with highest MS intensity (across all peaks)
    best = {}
    for m in matches:
        t = m['type']
        if t not in best or m['intensity'] > best[t]['intensity']:
            best[t] = m  # This match's area is the area of the UV peak for this best MS match
    return list(best.values())

def plot_uv_ms_chromatogram(sample_id, uv_times, uv_intensities, ms_times, ms_tics, matches, save_dir):
    # Layout: UV above MS, legend to the right
    fig = plt.figure(figsize=(12, 8))
    ax1 = fig.add_axes([0.08, 0.55, 0.72, 0.35])  # UV
    ax2 = fig.add_axes([0.08, 0.13, 0.72, 0.35])  # MS
    legend_ax = fig.add_axes([0.82, 0.13, 0.16, 0.77])  # Legend
    legend_ax.axis('off')
    # Color scheme
    colors = {'peptide': '#6a5acd', 'amine': '#1e90ff', 'acid': '#d1b3ff', 'side_product': 'gray', None: 'orange'}
    # --- Only keep best per molecule ---
    best_per_molecule = get_best_per_molecule(matches)
    # Calculate total area for percentage calculation
    total_area = sum(match['area'] for match in best_per_molecule) if best_per_molecule else 1.0
    # --- UV Chromatogram (top) ---
    ax1.plot(uv_times, uv_intensities, color='green', label='UV Chromatogram')
    for match in best_per_molecule:
        color = colors.get(match['type'], 'orange')
        area_mask = (uv_times >= match['left']) & (uv_times <= match['right'])
        area_times = uv_times[area_mask]
        area_intensities = uv_intensities[area_mask]
        ax1.fill_between(area_times, area_intensities, color=color, alpha=0.4)
        ax1.axvline(match['left'], color=color, linestyle='--', alpha=0.7)
        ax1.axvline(match['right'], color=color, linestyle='--', alpha=0.7)
    ax1.set_ylabel('UV Intensity')
    ax1.set_title(f'{sample_id} UV Chromatogram')
    # --- MS Chromatogram (bottom) ---
    if ms_times is not None and ms_tics is not None and len(ms_times) > 0 and len(ms_tics) > 0:
        ax2.plot(ms_times, ms_tics, color='blue', label='MS TIC (positive mode)')
        ax2.set_ylabel('TIC')
        ax2.set_title(f'{sample_id} MS Chromatogram (TIC, positive mode)')
        for match in best_per_molecule:
            color = colors.get(match['type'], 'orange')
            idx = np.argmin(np.abs(np.array(ms_times) - match['ms_rt']))
            tic_val = ms_tics[idx]
            # Removed the scatter dot on the MS chromatogram
            ax2.axvline(match['ms_rt'], color=color, linestyle=':', alpha=0.7)
    else:
        ax2.set_title('No MS data available')
        ax2.set_ylabel('TIC')
    ax2.set_xlabel('Retention Time (min)')
    # --- Legend (right): best per molecule ---
    legend_ax.set_title('Legend', fontsize=12, fontweight='bold', pad=18)
    y_start = 0.95
    y_step = 0.13
    for i, match in enumerate(best_per_molecule):
        color = colors.get(match['type'], 'orange')
        y = y_start - i * y_step
        area_percent = (match['area'] / total_area) * 100
        info_text = (f"{match['type']}\nm/z={match['mz']}\narea={match['area']:.3f}\n{area_percent:.1f}%")
        legend_ax.text(0.5, y, info_text, fontsize=11, color='black', va='top', ha='center',
                       bbox=dict(boxstyle="round,pad=0.3", fc=color, alpha=0.2, edgecolor=None))
    fig.suptitle(f"Chromatogram for sample {sample_id}")
    plt.savefig(os.path.join(save_dir, f"{sample_id}_chromatogram.png"), dpi=300)
    plt.close(fig)
    print(f"Saved chromatogram for {sample_id} to {os.path.join(save_dir, f'{sample_id}_chromatogram.png')}")

def process_sample(sample_id, config, data_loader, save_dir):
    uv_data = data_loader.load_uv_data(sample_id)
    if uv_data is None:
        print(f"No UV data found for {sample_id}")
        return
    uv_times, uv_intensities = uv_data
    uv_cfg = config.get('peak_detection', {}).get('uv', {})
    blank_trace = get_blank_trace(data_loader, config)
    peaks = detect_uv_peaks(
        uv_times, uv_intensities,
        rt_range=uv_cfg.get('rt_range_minutes', [0, 6.5]),
        min_prominence=uv_cfg.get('min_prominence', 0.01),
        min_height=uv_cfg.get('min_height', 0.0),
        min_width=uv_cfg.get('min_width_sec', 0) / 60.0,
        smoothing_enable=uv_cfg.get('smoothing_enable', False),
        smoothing_window_points=uv_cfg.get('smoothing_window_points', 9),
        smoothing_poly_order=uv_cfg.get('smoothing_poly_order', 2),
        baseline_enable=uv_cfg.get('baseline_enable', False),
        baseline_lambda=uv_cfg.get('baseline_lambda', 1e5),
        baseline_p=uv_cfg.get('baseline_p', 0.001),
        integration_method=uv_cfg.get('integration_method', "simpson"),
        interp_factor=uv_cfg.get('interp_factor', 10),
        blank_trace=blank_trace
    )
    if not peaks:
        print(f"No peaks found for {sample_id}!")
        ms_cfg = config.get('peak_detection', {}).get('ms', {})
        ms_data = data_loader.load_ms_data(sample_id, mode='positive')
        targets = data_loader.get_targets_for_sample(sample_id)
        ms_times, ms_tics = None, None
        matches = []
        if ms_data is not None and targets:
            ms_times, ms_tics, ms_spectra = ms_data
            print(f"ms_times: {len(ms_times) if ms_times is not None else 0}, ms_tics: {len(ms_tics) if ms_tics is not None else 0}")
            matches = match_ms_peaks_best_per_peak([], ms_times, ms_spectra, targets, rt_window=ms_cfg.get('rt_search_window_ms', 0.05), mz_tolerance=ms_cfg.get('mz_tolerance', 0.5))
            print(f"matches: {len(matches)}")
        plot_uv_ms_chromatogram(sample_id, uv_times, uv_intensities, ms_times, ms_tics, matches, save_dir)
        return
    ms_cfg = config.get('peak_detection', {}).get('ms', {})
    ms_data = data_loader.load_ms_data(sample_id, mode='positive')
    
    targets = data_loader.get_targets_for_sample(sample_id)
    
    ms_times, ms_tics = None, None
    matches = []
    if ms_data is not None and targets:
        ms_times, ms_tics, ms_spectra = ms_data
        print(f"ms_times: {len(ms_times) if ms_times is not None else 0}, ms_tics: {len(ms_tics) if ms_tics is not None else 0}")
        matches = match_ms_peaks_best_per_peak(peaks, ms_times, ms_spectra, targets, rt_window=ms_cfg.get('rt_search_window_ms', 0.05), mz_tolerance=ms_cfg.get('mz_tolerance', 0.5))
        print(f"matches: {len(matches)}")
    plot_uv_ms_chromatogram(sample_id, uv_times, uv_intensities, ms_times, ms_tics, matches, save_dir)

if __name__ == "__main__":
    config = load_config()
    data_loader = DataLoader(config)
    save_dir = "analysis_results"
    sample = config.get('sample', None)
    if sample is None or not sample:
        # Single well mode
        sample_id = 'C1'  # Change as needed
        process_sample(sample_id, config, data_loader, save_dir)
    else:
        # Batch mode
        for sample_id in sample:
            process_sample(sample_id, config, data_loader, save_dir)
