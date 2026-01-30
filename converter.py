import xarray as xr
import pandas as pd
import numpy as np
import os

def inspect_argo_file(nc_file_pasth):
    """Inspect the NetCDF file structure"""
    print("="*50)
    print(f"INSPECTING: {nc_file_path}")
    print("="*50)
    
    ds = xr.open_dataset(nc_file_path)
    
    # Use .sizes instead of .dims to avoid FutureWarning
    print(f"File dimensions: {dict(ds.sizes)}")
    print(f"Available variables: {list(ds.variables.keys())}")
    
    # Check key variables (lowercase names)
    key_vars = ['platform_number', 'cycle_number', 'latitude', 'longitude', 
                'pres', 'temp', 'psal', 'juld']
    
    print("\nKey variable check:")
    for var in key_vars:
        if var in ds:
            shape = ds[var].shape
            print(f"✓ {var}: shape {shape}")
            
            # Show sample values for metadata
            if var in ['platform_number', 'cycle_number', 'latitude', 'longitude']:
                try:
                    value = ds[var].values[0] if len(shape) > 0 else ds[var].values
                    print(f"    Value: {value}")
                except:
                    print(f"    Value: (couldn't extract)")
        else:
            print(f"✗ {var}: missing")
    
    ds.close()
    print("="*50)

def convert_single_argo_to_csv(nc_file_path, output_csv_path):
    """Convert single Argo NetCDF file to CSV with proper structure"""
    
    print(f"\nCONVERTING: {nc_file_path}")
    print("-"*30)
    
    # Load the dataset
    ds = xr.open_dataset(nc_file_path)
    
    # Use .sizes instead of .dims (lowercase dimension names)
    n_prof = ds.sizes.get('n_prof', 1)
    n_levels = ds.sizes.get('n_levels', 0)
    
    print(f"Number of profiles: {n_prof}")
    print(f"Number of depth levels: {n_levels}")
    
    # Extract profile metadata (lowercase variable names)
    try:
        profile_info = {
            'platform_number': ds['platform_number'].values[0] if 'platform_number' in ds else 'unknown',
            'latitude': float(ds['latitude'].values[0]) if 'latitude' in ds else np.nan,
            'longitude': float(ds['longitude'].values[0]) if 'longitude' in ds else np.nan,
            'cycle_number': int(ds['cycle_number'].values[0]) if 'cycle_number' in ds else np.nan,
            'juld': float(ds['juld'].values[0]) if 'juld' in ds else np.nan,
        }
        
        print(f"Float ID: {profile_info['platform_number']}")
        print(f"Location: {profile_info['latitude']:.3f}°, {profile_info['longitude']:.3f}°")
        print(f"Cycle: {profile_info['cycle_number']}")
        
    except Exception as e:
        print(f"Warning: Could not extract metadata - {e}")
        profile_info = {}
    
    # Extract measurement arrays (lowercase variable names)
    variables_to_extract = {
        'pres': 'Pressure',
        'temp': 'Temperature', 
        'psal': 'Salinity',
        'pres_qc': 'Pressure QC',
        'temp_qc': 'Temperature QC',
        'psal_qc': 'Salinity QC'
    }
    
    # Initialize data storage
    profile_data = []
    
    for level in range(n_levels):
        # Start with profile metadata
        row_data = profile_info.copy()
        row_data['depth_level'] = level
        
        # Extract measurements for this depth level
        for var_name, var_desc in variables_to_extract.items():
            if var_name in ds:
                try:
                    # Get value at profile 0, level i
                    value = ds[var_name].values[0, level]
                    
                    # Handle different data types
                    if isinstance(value, bytes):
                        value = value.decode('utf-8').strip()
                    elif isinstance(value, np.ma.MaskedArray):
                        value = value.data if not value.mask else np.nan
                    elif np.isscalar(value) and np.isnan(value):
                        value = np.nan
                    
                    row_data[var_name] = value
                    
                except Exception as e:
                    row_data[var_name] = np.nan
                    if level == 0:  # Only warn once
                        print(f"Warning: Could not extract {var_name} - {e}")
            else:
                row_data[var_name] = np.nan
        
        profile_data.append(row_data)
    
    # Create DataFrame
    df = pd.DataFrame(profile_data)
    
    # Remove rows where all measurement variables are NaN
    measurement_cols = ['pres', 'temp', 'psal']
    available_measurement_cols = [col for col in measurement_cols if col in df.columns]
    
    if available_measurement_cols:
        df_clean = df.dropna(subset=available_measurement_cols, how='all')
        print(f"Valid measurements: {len(df_clean)} out of {len(df)} depth levels")
    else:
        df_clean = df
        print("Warning: No measurement data found")
    
    # Save to CSV
    df_clean.to_csv(output_csv_path, index=False)
    print(f"✓ Saved to: {output_csv_path}")
    
    # Show sample of the data
    print("\nSample data (first 5 rows):")
    print(df_clean.head())
    
    ds.close()
    return df_clean

# Main execution
if __name__ == "__main__":
    # UPDATE THESE PATHS TO YOUR FILES
    input_file = r"netcdfdata/nodc_D1901740_001.nc"  # Your NetCDF file
    output_file = r"csv data/converted_profile.csv"           # Output CSV file
    
    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"ERROR: File '{input_file}' not found!")
        print("Please update the 'input_file' variable with the correct path.")
    else:
        # Step 1: Inspect the file structure
        inspect_argo_file(input_file)
        
        # Step 2: Convert to CSV
        df = convert_single_argo_to_csv(input_file, output_file)
        
        print(f"\n🎉 CONVERSION COMPLETE!")
        print(f"📁 Output file: {output_file}")
        print(f"📊 Data shape: {df.shape[0]} rows × {df.shape[1]} columns")
        
        # Show column names
        print(f"📋 Columns: {list(df.columns)}")
