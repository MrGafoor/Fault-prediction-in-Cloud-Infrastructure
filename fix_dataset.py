import pandas as pd

# Load your existing dataset
df = pd.read_csv("dataset_main_backup.csv")

# CHANGE THIS to your node memory (example: 8GB)
TOTAL_MEMORY_BYTES = 8 * 1024 * 1024 * 1024  

# Normalize memory to 0–1
df["Memory"] = df["Memory"] / TOTAL_MEMORY_BYTES

# Save fixed dataset
df.to_csv("dataset_fixed.csv", index=False)

print("✅ Dataset fixed and saved as dataset_fixed.csv")