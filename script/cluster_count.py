import pandas as pd
import argparse

def count_clusters(parquet_file, output_csv=None):
    # Step 1: Read parquet file
    df = pd.read_parquet(parquet_file)

    # Step 2: Count unique cluster IDs per bucket
    result = df.groupby("bucket")["cluster"].nunique().reset_index()
    result = result.rename(columns={"cluster": "unique_clusters"})

    # Step 3: Output results
    if output_csv:
        result.to_csv(output_csv, index=False)
        print(f"Results saved to {output_csv}")
    else:
        print(result)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Count unique clusters per bucket from a parquet file.")
    parser.add_argument("parquet_file", help="Path to the input parquet file")
    parser.add_argument("--output_csv", help="Path to save the output as CSV (optional)", default=None)

    args = parser.parse_args()
    count_clusters(args.parquet_file, args.output_csv)