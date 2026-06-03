import unittest

import numpy as np
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.trainer.ppo.opsd_utils import (
    attach_opsd_metadata,
    build_opsd_teacher_batch,
    extract_opsd_teacher_prompt,
)


class FakeTokenizer:
    pad_token_id = 0

    def __init__(self):
        self.texts = []

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False, **kwargs):
        text = "\n".join(message["content"] for message in messages)
        if add_generation_prompt:
            text += "\nAssistant:"
        return text

    def __call__(self, prompts, return_tensors="pt", padding=True, add_special_tokens=False):
        self.texts = list(prompts)
        encoded = [[ord(char) % 251 + 1 for char in prompt] for prompt in prompts]
        max_len = max(len(ids) for ids in encoded)
        input_ids = []
        attention_mask = []
        for ids in encoded:
            pad = [self.pad_token_id] * (max_len - len(ids))
            input_ids.append(ids + pad)
            attention_mask.append([1] * len(ids) + [0] * len(pad))
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


class TestOPSDUtils(unittest.TestCase):
    def test_teacher_prompt_extraction_fallback_order(self):
        sample = {
            "extra_info": {"teacher_prompt": "extra teacher prompt"},
            "teacher_prompt": "top-level teacher prompt",
        }
        self.assertEqual(
            extract_opsd_teacher_prompt(
                sample,
                ["extra_info.opsd_teacher_prompt", "extra_info.teacher_prompt", "teacher_prompt"],
            ),
            "extra teacher prompt",
        )

        sample = {"teacher_prompt": "top-level teacher prompt"}
        self.assertEqual(
            extract_opsd_teacher_prompt(
                sample,
                ["extra_info.opsd_teacher_prompt", "extra_info.teacher_prompt", "teacher_prompt"],
            ),
            "top-level teacher prompt",
        )

    def test_teacher_batch_preserves_responses_and_recomputes_masks(self):
        config = OmegaConf.create(
            {
                "algorithm": {
                    "opsd": {
                        "enable": True,
                        "teacher_prompt_paths": [
                            "extra_info.opsd_teacher_prompt",
                            "extra_info.teacher_prompt",
                            "teacher_prompt",
                        ],
                    }
                },
                "data": {
                    "max_prompt_length": 64,
                    "truncation": "right",
                    "apply_chat_template_kwargs": {},
                },
            }
        )
        data = {
            "input_ids": torch.tensor([[0, 0, 11, 12, 13, 21, 22], [0, 14, 15, 16, 17, 23, 24]]),
            "attention_mask": torch.tensor([[0, 0, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1, 1]]),
            "position_ids": torch.tensor([[0, 0, 0, 1, 2, 3, 4], [0, 0, 1, 2, 3, 4, 5]]),
            "prompts": torch.tensor([[0, 0, 11, 12, 13], [0, 14, 15, 16, 17]]),
            "responses": torch.tensor([[21, 22], [23, 24]]),
            "raw_prompt": np.array(
                [
                    [{"role": "user", "content": "Problem A"}],
                    [{"role": "user", "content": "Problem B"}],
                ],
                dtype=object,
            ),
            "extra_info": np.array(
                [
                    {"teacher_prompt": "Full teacher prompt A"},
                    {"teacher_prompt": "Full teacher prompt B"},
                ],
                dtype=object,
            ),
        }
        batch = DataProto.from_single_dict(data)

        attach_opsd_metadata(batch, config)
        teacher_batch = build_opsd_teacher_batch(batch, FakeTokenizer(), config)

        self.assertTrue(torch.equal(teacher_batch.batch["responses"], batch.batch["responses"]))
        self.assertEqual(teacher_batch.batch["input_ids"].shape[0], 2)
        self.assertEqual(teacher_batch.batch["input_ids"].shape[1], 66)
        self.assertEqual(teacher_batch.batch["attention_mask"].shape, teacher_batch.batch["input_ids"].shape)
        self.assertEqual(teacher_batch.batch["position_ids"].shape, teacher_batch.batch["input_ids"].shape)
        self.assertTrue((teacher_batch.batch["attention_mask"][:, -2:] == 1).all())


if __name__ == "__main__":
    unittest.main()
