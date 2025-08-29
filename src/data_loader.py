import os
import numpy as np
import netCDF4
import yaml
from pyteomics import mzml
import pandas as pd

def load_config(config_path=None):
    if config_path is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        config_path = os.path.join(base_dir, 'config', 'config.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

class DataLoader:
    def __init__(self, config=None):
        self.config = config or load_config()
        self.paths = self.config['paths']
        self.spectra_dir = self.paths['spectra_dir']
        self.uv_subdir = self.paths.get('uv_subdir', 'uv')
        self.ms_subdir = self.paths.get('ms_subdir', 'ms')
        self.uv_pattern = self.paths['uv_pattern']
        self.ms_pattern = self.paths['ms_pattern']
        self.excel_file = self.paths.get('excel_file', None)
        self._peptide_info = None

    def get_uv_file_path(self, sample_id):
        # Use spectra_dir/uv_subdir/pattern
        return os.path.join(self.spectra_dir, self.uv_subdir, f"{sample_id}(PDA-Ch1).CDF")

    def get_ms_file_path(self, sample_id):
        # Use spectra_dir/ms_subdir/pattern
        return os.path.join(self.spectra_dir, self.ms_subdir, f"{sample_id}.mzML")

    def load_uv_data(self, sample_id):
        uv_file = self.get_uv_file_path(sample_id)
        if not os.path.exists(uv_file):
            print(f"UV file not found: {uv_file}")
            return None
        try:
            with netCDF4.Dataset(uv_file, 'r') as nc:
                if 'ordinate_values' in nc.variables:
                    intensities = np.array(nc.variables['ordinate_values'][:])
                else:
                    print("No ordinate_values found in CDF file")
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
            print(f"Error loading UV data from {uv_file}: {e}")
            return None

    def load_ms_data(self, sample_id, mode='positive'):
        ms_file = self.get_ms_file_path(sample_id)
        if not os.path.exists(ms_file):
            print(f"MS file not found: {ms_file}")
            return None
        try:
            with mzml.read(ms_file) as reader:
                spectra_raw = [s for s in reader if f'{mode} scan' in str(s)]
                print(f"Number of spectra found for mode '{mode}': {len(spectra_raw)}")
            times = [float(s['scanList']['scan'][0]['scan start time']) / 60 for s in spectra_raw]
            tics = [s['total ion current'] for s in spectra_raw]
            spectra = []
            for s in spectra_raw:
                mz_array = s.get('m/z array', [])
                intensity_array = s.get('intensity array', [])
                spectra.append({'mz': np.array(mz_array), 'intensity': np.array(intensity_array)})
            return times, tics, spectra
        except Exception as e:
            print(f"Error loading MS data from {ms_file}: {e}")
            return None

    def load_peptide_info(self):
        if self._peptide_info is not None:
            return self._peptide_info
        if self.excel_file is None or not os.path.exists(self.excel_file):
            print(f"Excel file not found: {self.excel_file}")
            return None
        df = pd.read_excel(self.excel_file)
        self._peptide_info = df
        return df

    def get_targets_for_sample(self, sample_id):
        df = self.load_peptide_info()
        if df is None:
            return []
        row = df[df['sample'] == sample_id]
        if row.empty:
            return []
        # Expect columns: amine-capped, amine, acid, and their m/z values
        targets = []
        for col in ['amine-capped', 'amine', 'acid']:
            mz_col = col + '_mz'
            if mz_col in row:
                val = row.iloc[0][mz_col]
                if pd.notnull(val):
                    targets.append({'type': col, 'mz': float(val)})
        return targets
