import pandas as pd
import numpy as np
import pickle
import os
import joblib
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler

# --- Configuration ---
DATA_DIR = r"Data/AIS_Trips"
OUTPUT_DIR = r"Data/Model_Input_650cap"   # NEW Separate directory for TTA-Capped experiment
INPUT_FILE_NAME = "downstream_trips_clean.pkl"
INPUT_FILE = os.path.join(DATA_DIR, INPUT_FILE_NAME)

# Anchor & Trig
ANCHOR_LAT = 29.916143
ANCHOR_LON = 115.404468
TRIGGER_DIST_KM = 90.0    # 90km Trigger
INPUT_LEN = 60            # 60 minutes lookback (60 points)
FREQ = '1min'             # 1 minute frequency
CORE_MIN_TTA = 300.0
CORE_MAX_TTA = 650.0
TAIL_MAX_TTA = 750.0
TAIL_KEEP_PROB = 0.10

# --- Utils ---
def haversine_np(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    km = 6367 * c
    return km

def interpolate_trip(df, trigger_time):
    # Target Index: [trigger - 89 min, ..., trigger]
    target_index = pd.date_range(end=trigger_time, periods=INPUT_LEN, freq=FREQ)
    target_timestamps = target_index.astype(np.int64) // 10**9
    
    original_timestamps = df['TIME'].values
    
    # Coverage check
    if original_timestamps[0] > target_timestamps[0]:
        return None
    
    new_data = {}
    
    # Linear Interpolation
    new_data['DRLATITUDE'] = np.interp(target_timestamps, original_timestamps, df['DRLATITUDE'].values)
    new_data['DRLONGITUDE'] = np.interp(target_timestamps, original_timestamps, df['DRLONGITUDE'].values)
    new_data['Speed_kmh'] = np.interp(target_timestamps, original_timestamps, df['Speed_kmh'].values)
    
    # Circular Interpolation for COG
    angles_rad = np.radians(df['DRDIRECTION'].values)
    angles_unwrapped = np.unwrap(angles_rad)
    angles_interp_rad = np.interp(target_timestamps, original_timestamps, angles_unwrapped)
    angles_interp_deg = np.degrees(angles_interp_rad) % 360.0
    new_data['DRDIRECTION'] = angles_interp_deg
    
    # Recalculate Distance
    new_data['Dist_Anchor'] = haversine_np(
        new_data['DRLONGITUDE'], new_data['DRLATITUDE'],
        ANCHOR_LON, ANCHOR_LAT
    )
    
    return pd.DataFrame(new_data, index=target_index)

def process_downstream():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    rng = np.random.default_rng(42)
        
    print(f"Loading {INPUT_FILE}...")
    with open(INPUT_FILE, 'rb') as f:
        trips = pickle.load(f)
        
    print(f"Processing {len(trips)} downstream trips...")
    
    valid_samples = [] # List of tuples: (X_enc, X_mark, Y, trigger_time)
    skipped_low_tta = 0
    skipped_high_tta = 0
    skipped_tail_sampling = 0
    kept_core = 0
    kept_tail = 0
    
    for trip_df in tqdm(trips):
        if 'Dist_Anchor' not in trip_df.columns:
            trip_df['Dist_Anchor'] = haversine_np(
                trip_df['DRLONGITUDE'], trip_df['DRLATITUDE'],
                ANCHOR_LON, ANCHOR_LAT
            )
            
        # 1. Trigger @ 50km
        distances = trip_df['Dist_Anchor'].values
        diffs = np.abs(distances - TRIGGER_DIST_KM)
        min_idx = np.argmin(diffs)
        
        # Tolerance check (e.g. within 5km of 50km boundary to be safe?)
        # For strict 50km, we take the closest point. 
        # If the closest point is wildly off (e.g. 80km), we skip.
        if diffs[min_idx] > 5.0:
            continue
            
        trigger_row = trip_df.iloc[min_idx]
        t_trigger = trigger_row['TIME']
        trigger_dt = pd.to_datetime(t_trigger, unit='s')
        
        # Y (TTA)
        arrival_row = trip_df.iloc[-1]
        t_arrival = arrival_row['TIME']
        tta_minutes = (t_arrival - t_trigger) / 60.0
        
        # Keep core window [300, 650] and only a small sampled tail (650, 750].
        if tta_minutes <= 0:
            continue

        if tta_minutes < CORE_MIN_TTA:
            skipped_low_tta += 1
            continue

        if tta_minutes > TAIL_MAX_TTA:
            skipped_high_tta += 1
            continue

        if tta_minutes > CORE_MAX_TTA:
            if rng.random() > TAIL_KEEP_PROB:
                skipped_tail_sampling += 1
                continue
            kept_tail += 1
        else:
            kept_core += 1
            
        # Gap Filter: Ensure there are no massive data gaps (>60 mins) around the trigger point
        start_check_idx = max(0, min_idx - 10)
        end_check_idx = min(len(trip_df), min_idx + 10)
        gaps = np.diff(trip_df['TIME'].iloc[start_check_idx : end_check_idx].values)
        if len(gaps) > 0 and np.max(gaps) > 3600:
            continue
            
        # 2. Resample
        df_resampled = interpolate_trip(trip_df, trigger_dt)
        if df_resampled is None:
            continue
            
        # --- Advanced Anomaly Filters (Post-Interpolation) ---
        # 1. Speed Anomaly: Max speed > 80 km/h (impossible) or < 0.5 km/h (completely stalled)
        if df_resampled['Speed_kmh'].max() > 80.0 or df_resampled['Speed_kmh'].max() < 0.5:
            continue
            
        # 2. Distance Anomaly: Distance > 150km means it traveled >60km in 1 hour (unrealistic)
        if df_resampled['Dist_Anchor'].max() > 150.0:
            continue
            
        # 3. Features
        # X_enc: [Lat, Lon, Speed, sin(COG), cos(COG), Dist]
        cog_rad = np.radians(df_resampled['DRDIRECTION'].values)
        x_enc = np.stack([
            df_resampled['DRLATITUDE'].values,
            df_resampled['DRLONGITUDE'].values,
            df_resampled['Speed_kmh'].values,
            np.sin(cog_rad),
            np.cos(cog_rad),
            df_resampled['Dist_Anchor'].values
        ], axis=1) # (90, 6)
        
        # X_mark: [Month, Day, Weekday, Hour, Minute]
        times = df_resampled.index
        x_mark = np.stack([
            times.month.values,
            times.day.values,
            times.weekday.values,
            times.hour.values,
            times.minute.values
        ], axis=1) # (90, 5)
        
        valid_samples.append({
            'X_enc': x_enc,
            'X_mark': x_mark,
            'Y': tta_minutes,
            'trigger_time': t_trigger
        })
        
    print(f"Generated {len(valid_samples)} valid samples.")
    print(
        "TTA filter summary: "
        f"core_kept={kept_core}, tail_kept={kept_tail}, "
        f"low_skipped={skipped_low_tta}, high_skipped={skipped_high_tta}, "
        f"tail_skipped_by_sampling={skipped_tail_sampling}"
    )
    if len(valid_samples) == 0:
        return

    # 4. Sort by Trigger Time
    print("Sorting samples by time...")
    valid_samples.sort(key=lambda x: x['trigger_time'])
    
    # 5. Split (40/10/50) - Optimized for large test scenarios
    N = len(valid_samples)
    idx_train = int(N * 0.4)
    idx_val = int(N * 0.5) # 40% + 10%
    
    train_samples = valid_samples[:idx_train]
    val_samples = valid_samples[idx_train:idx_val]
    test_samples = valid_samples[idx_val:]
    
    print(f"Split sizes: Train={len(train_samples)}, Val={len(val_samples)}, Test={len(test_samples)}")
    
    def stack_samples(samples):
        X_enc = np.array([s['X_enc'] for s in samples])
        X_mark = np.array([s['X_mark'] for s in samples])
        Y = np.array([s['Y'] for s in samples]).reshape(-1, 1)
        Timestamps = np.array([s['trigger_time'] for s in samples])
        return X_enc, X_mark, Y, Timestamps
    
    train_X_enc, train_X_mark, train_Y, train_Times = stack_samples(train_samples)
    val_X_enc, val_X_mark, val_Y, val_Times = stack_samples(val_samples)
    test_X_enc, test_X_mark, test_Y, test_Times = stack_samples(test_samples)
    
    # 6. Normalization (Fit on Train ONLY)
    print("Fitting scalers on Train set...")
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    
    # Fit X
    N_tr, L, F = train_X_enc.shape
    train_X_flat = train_X_enc.reshape(-1, F)
    scaler_x.fit(train_X_flat)
    
    # Fit Y
    scaler_y.fit(train_Y)
    
    # Transform All
    def transform_X(X, scaler):
        N, L, F = X.shape
        X_flat = X.reshape(-1, F)
        X_scaled = scaler.transform(X_flat)
        return X_scaled.reshape(N, L, F)
        
    train_X_enc_scaled = transform_X(train_X_enc, scaler_x)
    val_X_enc_scaled = transform_X(val_X_enc, scaler_x)
    test_X_enc_scaled = transform_X(test_X_enc, scaler_x)
    
    train_Y_scaled = scaler_y.transform(train_Y)
    val_Y_scaled = scaler_y.transform(val_Y)
    test_Y_scaled = scaler_y.transform(test_Y)
    
    # 7. Save
    print(f"Saving to {OUTPUT_DIR}...")
    
    # Scalers
    joblib.dump(scaler_x, os.path.join(OUTPUT_DIR, "downstream_scaler_x.pkl"))
    joblib.dump(scaler_y, os.path.join(OUTPUT_DIR, "downstream_scaler_y.pkl"))
    
    # Tensors
    np.save(os.path.join(OUTPUT_DIR, "downstream_train_X_enc.npy"), train_X_enc_scaled)
    np.save(os.path.join(OUTPUT_DIR, "downstream_train_X_mark.npy"), train_X_mark)
    np.save(os.path.join(OUTPUT_DIR, "downstream_train_Y.npy"), train_Y_scaled)
    
    np.save(os.path.join(OUTPUT_DIR, "downstream_val_X_enc.npy"), val_X_enc_scaled)
    np.save(os.path.join(OUTPUT_DIR, "downstream_val_X_mark.npy"), val_X_mark)
    np.save(os.path.join(OUTPUT_DIR, "downstream_val_Y.npy"), val_Y_scaled)
    
    np.save(os.path.join(OUTPUT_DIR, "downstream_test_X_enc.npy"), test_X_enc_scaled)
    np.save(os.path.join(OUTPUT_DIR, "downstream_test_X_mark.npy"), test_X_mark)
    np.save(os.path.join(OUTPUT_DIR, "downstream_test_Y.npy"), test_Y_scaled)
    
    # Timestamps
    np.save(os.path.join(OUTPUT_DIR, "downstream_train_timestamps.npy"), train_Times)
    np.save(os.path.join(OUTPUT_DIR, "downstream_val_timestamps.npy"), val_Times)
    np.save(os.path.join(OUTPUT_DIR, "downstream_test_timestamps.npy"), test_Times)
    
    print("Done. Shapes:")
    print(f"Train X_enc: {train_X_enc_scaled.shape}")
    print(f"Val X_enc:   {val_X_enc_scaled.shape}")
    print(f"Test X_enc:  {test_X_enc_scaled.shape}")

if __name__ == "__main__":
    process_downstream()
