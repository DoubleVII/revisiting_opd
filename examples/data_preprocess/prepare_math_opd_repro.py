import argparse
import os
from typing import Any

import datasets

from verl.utils.reward_score.math import last_boxed_only_string, remove_boxed


def extract_math_solution(solution: str) -> str:
    boxed = last_boxed_only_string(solution)
    if boxed is None:
        return solution.strip()
    return remove_boxed(boxed)


def to_str(value: Any) -> str:
    return value if isinstance(value, str) else str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default="/home/nfs06/yangs/data/math_opd_repro")
    parser.add_argument("--train_source", default="DigitalLearningGmbH/MATH-lighteval")
    parser.add_argument("--val_source", default="Maxwell-Jia/AIME_2024")
    parser.add_argument("--train_limit", type=int, default=None)
    parser.add_argument("--val_limit", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.local_dir, exist_ok=True)

    train_dataset = datasets.load_dataset(args.train_source)["train"]
    val_dataset = datasets.load_dataset(args.val_source, split="train")

    if args.train_limit is not None:
        train_dataset = train_dataset.select(range(min(args.train_limit, len(train_dataset))))
    if args.val_limit is not None:
        val_dataset = val_dataset.select(range(min(args.val_limit, len(val_dataset))))

    def map_train(example: dict, idx: int) -> dict:
        question = example["problem"].strip()
        ground_truth = extract_math_solution(example["solution"])
        return {
            "data_source": "math_lighteval",
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": ground_truth},
            "prompt": [{"role": "user", "content": question}],
            "extra_info": {
                "split": "train",
                "index": idx,
                "question": question,
                "answer": ground_truth,
            },
            "env_kwargs": {
                "question": question,
                "ground_truth": ground_truth,
                "data_source": "math_lighteval",
            },
        }

    def map_val(example: dict, idx: int) -> dict:
        question = example["Problem"].strip()
        ground_truth = to_str(example["Answer"])
        return {
            "data_source": "aime24",
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": ground_truth},
            "prompt": [{"role": "user", "content": question}],
            "extra_info": {
                "split": "test",
                "index": idx,
                "question": question,
                "answer": ground_truth,
            },
            "env_kwargs": {
                "question": question,
                "ground_truth": ground_truth,
                "data_source": "aime24",
            },
        }

    train_dataset = train_dataset.map(
        map_train,
        with_indices=True,
        remove_columns=train_dataset.column_names,
        desc="Formatting MATH train split",
    )
    val_dataset = val_dataset.map(
        map_val,
        with_indices=True,
        remove_columns=val_dataset.column_names,
        desc="Formatting AIME 2024 validation split",
    )

    train_path = os.path.join(args.local_dir, "train.parquet")
    val_path = os.path.join(args.local_dir, "test.parquet")
    train_dataset.to_parquet(train_path)
    val_dataset.to_parquet(val_path)

    print(f"Saved train: {train_path} ({len(train_dataset)} rows)")
    print(f"Saved test:  {val_path} ({len(val_dataset)} rows)")


if __name__ == "__main__":
    main()
