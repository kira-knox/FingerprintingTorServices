import pandas as pd
import ast
from concurrent.futures import ThreadPoolExecutor

def main():
    # Input and output files
    input_file = '../tor_cell_trace_features.csv'
    mode1_output_file = 'tor_cell_trace_features_mode1.csv'
    mode3_output_file = 'tor_cell_trace_features_mode3.csv'

    # Load dataset
    df = pd.read_csv(input_file)

    # Identify list-like columns (those that look like "[...]" strings)
    list_like_cols = [col for col in df.columns if df[col].astype(str).str.startswith('[').any()]
    print(f"🔍 Found list-based columns: {list_like_cols}")

    # Drop original list columns
    df = df.drop(columns=list_like_cols)

    # Round numeric columns
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].round(4)

    # Save split CSVs
    if 'mode' in df.columns:
        df_mode1 = df[df['mode'] == 1]
        df_mode3 = df[df['mode'] == 3]
        df_mode1.to_csv(mode1_output_file, index=False)
        df_mode3.to_csv(mode3_output_file, index=False)
        print(f"✅ Saved mode 1 to: {mode1_output_file}")
        print(f"✅ Saved mode 3 to: {mode3_output_file}")
    else:
        print("⚠️ 'mode' column not found — could not split data by mode.")

if __name__ == '__main__':
    main()