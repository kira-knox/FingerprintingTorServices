import pandas as pd

# Replace with the actual path to your training CSV
train_csv = "tor_cell_trace_features_mode1.csv"

# Load the CSV
df = pd.read_csv(train_csv)

# Columns to drop (metadata, not features)
drop_cols = ['label', 'fold_id', 'mode', 'trace_id']
if 'url_label' in df.columns:
    drop_cols.append('url_label')

# Remaining columns are your features
feature_cols = [col for col in df.columns if col not in drop_cols]

print(f"✅ Number of features: {len(feature_cols)}")
print(f"🧠 Feature names:\n{feature_cols}")
