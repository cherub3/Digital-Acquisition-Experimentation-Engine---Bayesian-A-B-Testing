import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

print("="*60)
print("🚀 STARTING ELITE ENTERPRISE DATA SIMULATION...")
print("="*60)

# ==========================================
# 1. SET PARAMETERS & FILE PATHS
# ==========================================
n_visitors = 500000 
start_date = datetime(2026, 3, 1)
np.random.seed(42) # Ensures you get the exact same data every time you run this

# Your exact project path mapping
output_dir = r"E:\Project\Digital Acquisition Experimentation Engine - Bayesian AB Testing\dataset"
output_file = os.path.join(output_dir, "raw_digital_applications.csv")

# Ensure the directory exists
os.makedirs(output_dir, exist_ok=True)

# ==========================================
# 2. GENERATE BASELINE DATA (With 60/40 Split)
# ==========================================
print(f"[1/4] Generating {n_visitors:,} traffic logs and assigning segments...")
user_ids = [f"USR_{i:07d}" for i in range(n_visitors)]
timestamps = [start_date + timedelta(seconds=int(np.random.randint(0, 1209600))) for _ in range(n_visitors)] # 14 days of seconds

# Segments: 75% Retail, 15% Wealth, 10% Small Business
customer_segments = np.random.choice(['Retail', 'Wealth', 'Small Business'], n_visitors, p=[0.75, 0.15, 0.10])

# RISK MANAGEMENT REALISM: 60% traffic to Standard (A), 40% to Redesign (B)
variants = np.random.choice(['Variant_A', 'Variant_B'], n_visitors, p=[0.60, 0.40])

# ==========================================
# 3. SEGMENT-BASED CONVERSION LOGIC
# ==========================================
print("[2/4] Applying segment-based conversion probabilities...")
# Base rates: Variant A is ~6.5%, Variant B is ~8.5%
# Multipliers: Wealth converts highest (+3%), Small Biz (+1%), Retail (Base)

# Using numpy vectorization for massive speed optimization (instead of a slow for-loop)
base_rates = np.where(variants == 'Variant_A', 0.065, 0.085)

# Add segment multipliers
segment_bonus = np.select(
    [customer_segments == 'Wealth', customer_segments == 'Small Business'], 
    [0.030, 0.010], 
    default=0.000
)

final_probabilities = base_rates + segment_bonus
conversions = np.random.binomial(1, final_probabilities)

# Create the initial clean DataFrame
df = pd.DataFrame({
    'user_id': user_ids,
    'timestamp': timestamps,
    'customer_segment': customer_segments,
    'variant': variants,
    'converted': conversions
})

# ==========================================
# 4. INJECT INTENTIONAL "DIRTY DATA"
# ==========================================
print("[3/4] Injecting enterprise tracking failures (The 'Fresher Flex')...")

# Error 1: Ad-blocker failures (Missing variant pixel)
missing_variant_idx = np.random.choice(df.index, 2000, replace=False)
df.loc[missing_variant_idx, 'variant'] = np.nan

# Error 2: System timeouts (Converted, but missing timestamp)
missing_time_idx = np.random.choice(df[df['converted'] == 1].index, 1000, replace=False)
df.loc[missing_time_idx, 'timestamp'] = np.nan

# Error 3: UNIX Epoch glitches (1970 dates) & Future Dates (2030)
glitch_idx = np.random.choice(df.dropna(subset=['timestamp']).index, 500, replace=False)
df.loc[glitch_idx[:250], 'timestamp'] = datetime(1970, 1, 1)
df.loc[glitch_idx[250:], 'timestamp'] = datetime(2030, 1, 1)

# Error 4: Server retries (Exact duplicates) - Appended at the end
duplicates = df.sample(1500, random_state=42)
df = pd.concat([df, duplicates], ignore_index=True)

# ==========================================
# 5. SHUFFLE AND SAVE
# ==========================================
print("[4/4] Shuffling data and saving to disk...")
df = df.sample(frac=1, random_state=42).reset_index(drop=True) # Shuffle the rows so errors are scattered

# Save directly to your E: drive dataset folder
df.to_csv(output_file, index=False)

print("\n" + "="*60)
print(f"✅ SUCCESS! Elite Dataset saved to:\n{output_file}")
print(f"Total Rows Generated: {len(df):,}")
print("="*60)