import requests
from bs4 import BeautifulSoup
import os
import xarray as xr
import numpy as np

# Try GPU libraries
try:
    import cupy as cp
    import cudf
    GPU_AVAILABLE = True
    print("✅ GPU acceleration enabled (CuPy + cuDF)")
except ImportError:
    import pandas as pd
    GPU_AVAILABLE = False
    print("⚠️ GPU not available, falling back to CPU (NumPy + pandas)")

BASE_URL = "https://www.ncei.noaa.gov/data/oceans/argo/gadr/data/indian/2019/04/"
OUTPUT_DIR = "argo_csv"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def scrape_nc_links(base_url):
    """Scrape all .nc file links from NOAA directory"""
    r = requests.get(base_url)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")

    links = []
    for a in soup.find_all("a", href=True):
        if a["href"].endswith(".nc"):
            links.append(base_url + a["href"])
    return links

def convert_nc_to_csv(nc_file, csv_file):
    """Convert a NetCDF file to CSV with all variables (GPU if available)"""
    ds = xr.open_dataset(nc_file)
    n_levels = ds.sizes.get("n_levels", 0)

    profile_info = {
        "platform_number": ds["platform_number"].values[0] if "platform_number" in ds else "unknown",
        "latitude": float(ds["latitude"].values[0]) if "latitude" in ds else np.nan,
        "longitude": float(ds["longitude"].values[0]) if "longitude" in ds else np.nan,
        "cycle_number": int(ds["cycle_number"].values[0]) if "cycle_number" in ds else np.nan,
        "juld": float(ds["juld"].values[0]) if "juld" in ds else np.nan,
    }

    variables_to_extract = list(ds.variables.keys())
    profile_data = []
    for level in range(n_levels):
        row_data = profile_info.copy()
        row_data["depth_level"] = level

        for var in variables_to_extract:
            try:
                values = ds[var].values
                if values.ndim == 2:
                    value = values[0, level]
                elif values.ndim == 1 and len(values) == n_levels:
                    value = values[level]
                elif values.ndim == 1:
                    value = values[0]
                else:
                    continue

                if isinstance(value, bytes):
                    value = value.decode("utf-8").strip()
                elif isinstance(value, np.ma.MaskedArray):
                    value = value.data if not value.mask else np.nan

                row_data[var] = value
            except:
                row_data[var] = np.nan

        profile_data.append(row_data)

    # GPU dataframe
    if GPU_AVAILABLE:
        df = cudf.DataFrame(profile_data)
        df = df.dropna(axis=1, how="all")
        df.to_pandas().to_csv(csv_file, index=False)  # fallback save
    else:
        import pandas as pd
        df = pd.DataFrame(profile_data).dropna(axis=1, how="all")
        df.to_csv(csv_file, index=False)

    ds.close()
    return df

if __name__ == "__main__":
    links = scrape_nc_links(BASE_URL)
    print(f"Found {len(links)} NetCDF files")

    for i, link in enumerate(links, 1):
        filename = link.split("/")[-1]
        local_nc = os.path.join("temp_" + filename)
        csv_file = os.path.join(OUTPUT_DIR, filename.replace(".nc", ".csv"))

        if os.path.exists(csv_file):
            print(f"[{i}/{len(links)}] Skipping {filename} (already converted)")
            continue

        print(f"[{i}/{len(links)}] Downloading {filename}")
        with requests.get(link, stream=True) as r:
            r.raise_for_status()
            with open(local_nc, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)

        print(f"   → Converting {filename} to CSV")
        try:
            df = convert_nc_to_csv(local_nc, csv_file)
            print(f"   ✓ Saved: {csv_file}")
        except Exception as e:
            print(f"   ✗ Failed to convert {filename}: {e}")

        os.remove(local_nc)

    print("\n🎉 ALL FILES PROCESSED!")
