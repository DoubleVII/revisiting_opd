"""
Add env_kwargs field to an existing parquet file.

Usage:
    python add_env_kwargs.py --input data.parquet --output data_with_env_kwargs.parquet
    # Or overwrite in-place:
    python add_env_kwargs.py --input data.parquet
"""

import argparse

import pandas as pd


def add_env_kwargs(input_path: str, output_path: str = None):
    if output_path is None:
        output_path = input_path

    df = pd.read_parquet(input_path)

    def make_env_kwargs(row):
        prompt = row.get("prompt", None)
        if prompt and len(prompt) > 0:
            question = prompt[0]["content"]
        else:
            question = ""
        data_source = row.get("data_source", "unknown")
        return {"question": question, "data_source": data_source}

    df["env_kwargs"] = df.apply(make_env_kwargs, axis=1)

    df.to_parquet(output_path)
    print(f"Written {len(df)} rows to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input parquet file")
    parser.add_argument("--output", default=None, help="Output parquet file (defaults to overwriting input)")
    args = parser.parse_args()
    add_env_kwargs(args.input, args.output)
