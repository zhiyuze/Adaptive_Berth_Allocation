345463_data_cleaning.py
# Purpose: Clean raw AIS data, coordinate conversion, outlier handling.

import os
import sys
import glob
import pandas as pd
import numpy as np
from shapely.geometry import Point, Polygon

# Add root directory to sys.path to import config_params
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(root_dir)

import config_params as config

def load_raw_data(raw_dir):
    """Load all CSV files from the raw directory."""
    all_files = glob.glob(os.path.join(raw_dir, "*.csv"))
    if not all_files:
        print(f"No CSV files found in {raw_dir}")
        return pd.DataFrame()
    
    print(f"Found {len(all_files)} CSV files. Loading...")
    df_list = []
    for filename in all_files:
        try:
            df = pd.read_csv(filename, usecols=config.RAW_AIS_COLUMNS)
            df_list.append(df)
        except Exception as e:
            print(f"Error loading {filename}: {e}")
    
    if not df_list:
        return pd.DataFrame()
        
    return pd.concat(df_list, ignore_index=True)

def clean_data(df):
    """Clean invalid values and outliers."""
    print("Cleaning data...")
    
    # 1. Convert event_time to datetime
    df['event_time'] = pd.to_datetime(df['event_time'])
    
    # 2. Remove invalid SOG, COG, Heading
    df = df[df['sog'] >= 0]
    df = df[df['cog'] >= 0]
    df = df[df['heading'] >= 0]
    
    # 3. Physical outliers
    df = df[(df['lat'] >= -90) & (df['lat'] <= 90)]
    df = df[(df['lon'] >= -180) & (df['lon'] <= 180)]
    
    # 4. Sort by MMSI and time
    df = df.sort_values(['mmsi', 'event_time'])
    
    return df

def filter_relevant_voyages(df, anchorage_polygon):
    """
    Filter ships that have at least one point within a broad buffer of the anchorage.
    """
    print("Filtering relevant voyages...")
    
    min_lon, min_lat, max_lon, max_lat = anchorage_polygon.bounds
    buffer = 1.0 
    
    relevant_mmsis = df[
        (df['lon'] >= min_lon - buffer) & 
        (df['lon'] <= max_lon + buffer) & 
        (df['lat'] >= min_lat - buffer) & 
        (df['lat'] <= max_lat + buffer)
    ]['mmsi'].unique()
    
    print(f"Filtered {len(relevant_mmsis)} relevant MMSIs from {df['mmsi'].nunique()} total.")
    return df[df['mmsi'].isin(relevant_mmsis)]

def main():
    raw_dir = config.RAW_AIS_DIR
    output_dir = config.PROCESSED_AIS_DIR
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # 1. Load
    df = load_raw_data(raw_dir)
    if df.empty:
        print("No data loaded. Exiting.")
        return

    # 2. Clean
    df = clean_data(df)
    
    # 3. Filter
    if config.TARGET_ANCHORAGE_GIS:
        anchorage_poly = Polygon(config.TARGET_ANCHORAGE_GIS)
        df = filter_relevant_voyages(df, anchorage_poly)
        
    # 4. Save grouped data
    output_path = os.path.join(output_dir, "cleaned_ais_data.parquet")
    print(f"Saving cleaned data to {output_path}...")
    df.to_parquet(output_path, index=False)
    print("Done.")

if __name__ == "__main__":
    main()
