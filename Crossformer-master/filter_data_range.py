import numpy as np
import os
import pickle
import joblib

# --- CONFIG ---
SOURCE_DIR = "../Data/Model_Input"
OUTPUT_DIR = "../Data/Model_Input_300_650_tail"
SCALER_Y_PATH = os.path.join(SOURCE_DIR, "downstream_scaler_y.pkl")
CORE_MIN_TTA = 300
CORE_MAX_TTA = 650
TAIL_MAX_TTA = 750
TAIL_KEEP_PROB = 0.10

def load_scaler(path):
    try:
        return joblib.load(path)
    except:
        with open(path, 'rb') as f:
            return pickle.load(f)

def process_split(split_name):
    print(f"\nPROCESSING {split_name} SET...")
    seed_map = {"train": 42, "val": 43, "test": 44}
    rng = np.random.default_rng(seed_map.get(split_name, 42))
    
    # Source paths
    src_x = os.path.join(SOURCE_DIR, f"downstream_{split_name}_X_enc.npy")
    src_x_mark = os.path.join(SOURCE_DIR, f"downstream_{split_name}_X_mark.npy")
    src_y = os.path.join(SOURCE_DIR, f"downstream_{split_name}_Y.npy")
    src_ts = os.path.join(SOURCE_DIR, f"downstream_{split_name}_timestamps.npy")

    # Output paths
    out_x = os.path.join(OUTPUT_DIR, f"downstream_{split_name}_X_enc.npy")
    out_x_mark = os.path.join(OUTPUT_DIR, f"downstream_{split_name}_X_mark.npy")
    out_y = os.path.join(OUTPUT_DIR, f"downstream_{split_name}_Y.npy")
    out_ts = os.path.join(OUTPUT_DIR, f"downstream_{split_name}_timestamps.npy")
    
    # Load
    X = np.load(src_x)
    X_mark = np.load(src_x_mark)
    Y = np.load(src_y) # Scaled
    try:
        TS = np.load(src_ts)
        has_ts = True
    except:
        has_ts = False
        print("   (No timestamp file found, skipping TS)")
        
    print(f"   Original Shape: {X.shape}")
    
    # Inverse Transform Y to check TTA
    scaler = load_scaler(SCALER_Y_PATH)
    Y_real = scaler.inverse_transform(Y).flatten()
    
    # Filter Mask: keep core [300, 650], keep only a small random tail (650, 750]
    mask_core = (Y_real >= CORE_MIN_TTA) & (Y_real <= CORE_MAX_TTA)
    mask_tail_candidate = (Y_real > CORE_MAX_TTA) & (Y_real <= TAIL_MAX_TTA)
    mask_tail_keep = np.zeros_like(mask_tail_candidate, dtype=bool)
    tail_indices = np.where(mask_tail_candidate)[0]
    if len(tail_indices) > 0:
        tail_keep_flags = rng.random(len(tail_indices)) <= TAIL_KEEP_PROB
        mask_tail_keep[tail_indices] = tail_keep_flags
    mask = mask_core | mask_tail_keep

    core_count = int(mask_core.sum())
    tail_kept_count = int(mask_tail_keep.sum())
    kept_count = np.sum(mask)
    removed_count = len(Y_real) - kept_count
    
    print(
        f"   Kept: {kept_count} (core={core_count}, tail={tail_kept_count}) | "
        f"Removed: {removed_count} ({removed_count/len(Y_real)*100:.1f}%)"
    )
    
    # Apply Mask
    X_clean = X[mask]
    X_mark_clean = X_mark[mask]
    Y_clean = Y[mask]
    if has_ts:
        TS_clean = TS[mask]

    # Save cleaned split to independent output directory
    np.save(out_x, X_clean)
    np.save(out_x_mark, X_mark_clean)
    np.save(out_y, Y_clean)
    if has_ts:
        np.save(out_ts, TS_clean)
    print("   ✅ Cleaned split saved to output directory.")

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Keep scaler files aligned with the filtered dataset directory for downstream scripts.
    for scaler_name in ["downstream_scaler_x.pkl", "downstream_scaler_y.pkl"]:
        src_scaler = os.path.join(SOURCE_DIR, scaler_name)
        dst_scaler = os.path.join(OUTPUT_DIR, scaler_name)
        if os.path.exists(src_scaler):
            with open(src_scaler, "rb") as fin, open(dst_scaler, "wb") as fout:
                fout.write(fin.read())

    print(
        "🧹 STARTING DATA CLEANING (non-destructive) "
        f"(core={CORE_MIN_TTA}-{CORE_MAX_TTA}, tail<={TAIL_MAX_TTA}, keep={TAIL_KEEP_PROB:.0%})"
    )
    print(f"Source: {SOURCE_DIR}")
    print(f"Output: {OUTPUT_DIR}")
    process_split("train")
    process_split("val")
    process_split("test")
    print("\n🎉 All sets processed. Full dataset remains unchanged.")

if __name__ == "__main__":
    main()
