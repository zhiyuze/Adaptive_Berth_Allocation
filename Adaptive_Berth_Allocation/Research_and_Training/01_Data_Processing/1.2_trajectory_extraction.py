# 1.2_trajectory_extraction.py
# Purpose: Extract ship trajectories from 50NM boundary to anchorage.

import os
import sys
import pandas as pd
import numpy as np
from shapely.geometry import Point, Polygon
from datetime import timedelta

# Add root directory to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(root_dir)

import config_params as config

def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate Haversine distance in Nautical Miles."""
    R = 3440.065 # Radius of Earth in NM
    
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    
    return R * c

def get_anchorage_center(polygon_coords):
    """Compute centroid of anchorage polygon."""
    poly = Polygon(polygon_coords)
    return poly.centroid.y, poly.centroid.x # lat, lon

def process_voyage(df_voyage, anchorage_poly, anchorage_center):
    """
    Process a single voyage to extract the sample (X, Y).
    Returns: (X_df, Y_value) or (None, None)
    """
    # 1. Find T_end: First point inside anchorage
    # We need to check each point. Efficient way?
    # For now, iterate.
    t_end_idx = -1
    for i, row in df_voyage.iterrows():
        pt = Point(row['lon'], row['lat'])
        if anchorage_poly.contains(pt):
            t_end_idx = i
            break
            
    if t_end_idx == -1:
        return None, None # Never entered anchorage
        
    t_end_row = df_voyage.loc[t_end_idx]
    T_end = t_end_row['event_time']
    
    # 2. Find T_start: First point <= 50NM
    # We look backwards from T_end
    # Calculate distances for all points up to T_end
    subset = df_voyage.loc[:t_end_idx].copy()
    center_lat, center_lon = anchorage_center
    
    subset['dist'] = haversine_distance(subset['lat'], subset['lon'], center_lat, center_lon)
    
    # Find first point where dist <= 50. 
    # Actually, the ship comes from far away (>50) and enters <=50.
    # So we want the first point in the sequence that is <= 50.
    # But wait, if it starts at 40NM, is that valid? 
    # User says: "T_start: Determine the first time point in the trajectory where distance <= 50 NM".
    # So we scan from start of voyage.
    
    t_start_candidates = subset[subset['dist'] <= config.PREDICT_AREA_NM]
    if t_start_candidates.empty:
        return None, None
        
    t_start_row = t_start_candidates.iloc[0]
    T_start = t_start_row['event_time']
    
    # Check validity: T_start must be before T_end
    if T_start >= T_end:
        return None, None
        
    # 3. Resample and Extract History
    # We need 96 points ending at T_start. 
    # Interval = 5 min. Total history = 96 * 5 = 480 min = 8 hours.
    # History Start = T_start - 8 hours.
    
    T_history_start = T_start - timedelta(minutes=config.SAMPLE_INTERVAL_MIN * config.INPUT_SEQ_LEN)
    
    # Get raw data in [T_history_start, T_start]
    # We might need to look a bit wider to interpolate correctly at the edges
    mask = (df_voyage['event_time'] >= T_history_start - timedelta(minutes=30)) & \
           (df_voyage['event_time'] <= T_start + timedelta(minutes=30))
    history_raw = df_voyage[mask].copy()
    
    if history_raw.empty:
        return None, None
        
    # Resample
    history_raw.set_index('event_time', inplace=True)
    
    # Create target timeline
    target_timeline = pd.date_range(end=T_start, periods=config.INPUT_SEQ_LEN, freq=f'{config.SAMPLE_INTERVAL_MIN}min')
    
    # Reindex and interpolate
    # We need to handle duplicates if any
    history_raw = history_raw[~history_raw.index.duplicated(keep='first')]
    
    # Combine with target timeline to ensure we have the points
    # method='time' interpolation works best for irregular time series
    try:
        resampled = history_raw.reindex(history_raw.index.union(target_timeline)).interpolate(method='time').reindex(target_timeline)
    except Exception as e:
        # print(f"Interpolation error: {e}")
        return None, None
        
    # Check if we have enough valid data (no NaNs)
    if resampled.isnull().any().any():
        return None, None
        
    # 4. Calculate Label Y
    delta_t = (T_end - T_start).total_seconds() / 60.0 # Minutes
    
    # 5. Feature Engineering on X (resampled)
    X = resampled.reset_index().rename(columns={'index': 'event_time'})
    X['dist_to_anchorage'] = haversine_distance(X['lat'], X['lon'], center_lat, center_lon)
    
    # Heading change rate?
    X['heading_change'] = X['heading'].diff().fillna(0)
    
    # Add MMSI (constant)
    X['mmsi'] = df_voyage['mmsi'].iloc[0]
    
    return X, delta_t

def main():
    input_path = os.path.join(config.PROCESSED_AIS_DIR, "cleaned_ais_data.parquet")
    if not os.path.exists(input_path):
        print(f"Input file not found: {input_path}")
        return
        
    print("Loading cleaned data...")
    df = pd.read_parquet(input_path)
    
    if config.TARGET_ANCHORAGE_GIS:
        anchorage_poly = Polygon(config.TARGET_ANCHORAGE_GIS)
        anchorage_center = get_anchorage_center(config.TARGET_ANCHORAGE_GIS)
    else:
        print("TARGET_ANCHORAGE_GIS not defined in config.")
        return

    # Group by MMSI
    # To handle multiple voyages per MMSI, we split by time gap > 24h
    print("Extracting trajectories...")
    
    voyage_count = 0
    
    # Prepare output directories
    base_out = os.path.join(config.PROCESSED_AIS_DIR, "Anchorage_Target") # Using generic name
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(base_out, split), exist_ok=True)
        
    # Iterate MMSIs
    for mmsi, group in df.groupby('mmsi'):
        group = group.sort_values('event_time')
        
        # Split into voyages based on 24h gap
        group['time_diff'] = group['event_time'].diff()
        group['voyage_id'] = (group['time_diff'] > timedelta(hours=24)).cumsum()
        
        for v_id, voyage_df in group.groupby('voyage_id'):
            if len(voyage_df) < 20: # Skip tiny fragments
                continue
                
            X, Y = process_voyage(voyage_df.reset_index(drop=True), anchorage_poly, anchorage_center)
            
            if X is not None:
                # Save
                voyage_count += 1
                
                # Random split
                r = np.random.rand()
                if r < 0.7:
                    split = 'train'
                elif r < 0.85:
                    split = 'val'
                else:
                    split = 'test'
                
                # Save X (features) and Y (label)
                # We can save Y as a separate file or in the filename or metadata
                # User said: "Output to /processed_ais/Anchorage_X/ folder"
                # Let's save as CSV: MMSI_VoyageID_Label.csv
                
                filename = f"{mmsi}_{v_id}_{Y:.2f}.csv"
                save_path = os.path.join(base_out, split, filename)
                X.to_csv(save_path, index=False)
                
    print(f"Extracted {voyage_count} valid voyages.")

if __name__ == "__main__":
    main()
