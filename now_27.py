import xarray as xr
import pandas as pd
import numpy as np
import os

def inspect_argo_file(nc_file_path: str):
    """Inspect the NetCDF file structure"""
    print("="*50)
    print(f"INSPECTING: {nc_file_path}")
    print("="*50)
    ds = xr.open_dataset(nc_file_path)

    print(f"File dimensions: {dict(ds.sizes)}")
    print(f"Available variables: {list(ds.variables.keys())}")

    key_vars = ['platform_number', 'cycle_number', 'latitude', 'longitude',
                'pres', 'temp', 'psal', 'juld']

    print("\nKey variable check:")
    for var in key_vars:
        if var in ds:
            shape = ds[var].shape
            print(f"✓ {var}: shape {shape}")
            try:
                value = ds[var].values[0] if len(shape) > 0 else ds[var].values
                print(f"    Value: {value}")
            except:
                print(f"    Value: (couldn't extract)")
        else:
            print(f"✗ {var}: missing")
    ds.close()
    print("="*50)


def convert_netcdf_to_csv(nc_file_path: str, output_csv_path: str):
    """Convert Argo NetCDF file to CSV"""
    print(f"\nCONVERTING NetCDF → CSV: {nc_file_path}")
    ds = xr.open_dataset(nc_file_path)

    n_prof = ds.sizes.get('n_prof', 1)
    n_levels = ds.sizes.get('n_levels', 0)

    # Extract metadata
    profile_info = {
        'platform_number': ds['platform_number'].values[0] if 'platform_number' in ds else 'unknown',
        'latitude': float(ds['latitude'].values[0]) if 'latitude' in ds else np.nan,
        'longitude': float(ds['longitude'].values[0]) if 'longitude' in ds else np.nan,
        'cycle_number': int(ds['cycle_number'].values[0]) if 'cycle_number' in ds else np.nan,
        'juld': float(ds['juld'].values[0]) if 'juld' in ds else np.nan,
    }

    variables_to_extract = {
        'pres': 'Pressure',
        'temp': 'Temperature',
        'psal': 'Salinity',
        'pres_qc': 'Pressure QC',
        'temp_qc': 'Temperature QC',
        'psal_qc': 'Salinity QC'
    }

    profile_data = []
    for level in range(n_levels):
        row_data = profile_info.copy()
        row_data['depth_level'] = level
        for var_name in variables_to_extract.keys():
            if var_name in ds:
                try:
                    value = ds[var_name].values[0, level]
                    if isinstance(value, bytes):
                        value = value.decode('utf-8').strip()
                    elif isinstance(value, np.ma.MaskedArray):
                        value = value.data if not value.mask else np.nan
                    elif np.isscalar(value) and np.isnan(value):
                        value = np.nan
                    row_data[var_name] = value
                except Exception:
                    row_data[var_name] = np.nan
            else:
                row_data[var_name] = np.nan
        profile_data.append(row_data)

    df = pd.DataFrame(profile_data)
    measurement_cols = ['pres', 'temp', 'psal']
    available_measurement_cols = [col for col in measurement_cols if col in df.columns]
    if available_measurement_cols:
        df_clean = df.dropna(subset=available_measurement_cols, how='all')
    else:
        df_clean = df

    df_clean.to_csv(output_csv_path, index=False)
    print(f"✓ Saved CSV: {output_csv_path}")
    ds.close()
    return df_clean


def convert_csv_to_netcdf(csv_file_path: str, output_nc_path: str):
    """Convert CSV back to NetCDF"""
    print(f"\nCONVERTING CSV → NetCDF: {csv_file_path}")
    df = pd.read_csv(csv_file_path)

    # Split metadata and data
    metadata_cols = ['platform_number', 'latitude', 'longitude', 'cycle_number', 'juld']
    data_cols = [c for c in df.columns if c not in metadata_cols]

    # Create coordinates
    depth_level = df['depth_level'].values
    n_levels = len(depth_level)

    # Build Dataset
    ds = xr.Dataset()

    # Add metadata as scalars
    for meta in metadata_cols:
        if meta in df.columns:
            ds[meta] = ((), df[meta].iloc[0])

    # Add data variables
    for col in data_cols:
        if col != 'depth_level':
            ds[col] = ('depth_level', df[col].values)

    # Add coordinate
    ds = ds.assign_coords(depth_level=('depth_level', depth_level))

    # Save to NetCDF
    ds.to_netcdf(output_nc_path)
    print(f"✓ Saved NetCDF: {output_nc_path}")
    return ds


if __name__ == "__main__":
    # Example usage
    nc_input = "netcdfdata/nodc_D1901740_001.nc"
    csv_output = "csvdata/converted_profile.csv"
    nc_output = "netcdfdata/reconverted_profile.nc"

    if os.path.exists(nc_input):
        inspect_argo_file(nc_input)
        df = convert_netcdf_to_csv(nc_input, csv_output)
        print(df.head())
    else:
        print("NetCDF input not found, skipping NetCDF→CSV.")

    if os.path.exists(csv_output):
        ds = convert_csv_to_netcdf(csv_output, nc_output)
        print(ds)
    else:
        print("CSV file not found, skipping CSV→NetCDF.")
