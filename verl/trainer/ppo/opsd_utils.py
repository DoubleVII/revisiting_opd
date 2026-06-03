from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, ListConfig

from verl import DataProto
from verl.utils.model import compute_position_id_with_mask
from verl.utils.torch_functional import postprocess_data


DEFAULT_OPSD_TEACHER_PROMPT_PATHS = [
    "extra_info.opsd_teacher_prompt",
    "extra_info.teacher_prompt",
    "opsd_teacher_prompt",
    "teacher_prompt",
]


def opsd_enabled(config: Any) -> bool:
    return bool(_select(config, "algorithm.opsd.enable", False))


def opsd_fixed_teacher(config: Any) -> bool:
    return bool(_select(config, "algorithm.opsd.fixed_teacher", True))


def get_opsd_teacher_prompt_paths(config: Any) -> list[str]:
    prompt_paths = _select(config, "algorithm.opsd.teacher_prompt_paths", DEFAULT_OPSD_TEACHER_PROMPT_PATHS)
    if isinstance(prompt_paths, (ListConfig, tuple)):
        return [str(path) for path in prompt_paths]
    if isinstance(prompt_paths, list):
        return [str(path) for path in prompt_paths]
    return DEFAULT_OPSD_TEACHER_PROMPT_PATHS


def attach_opsd_metadata(batch: DataProto, config: Any) -> None:
    """Extract the prebuilt OPSD teacher prompt before rollout pops metadata."""
    if not opsd_enabled(config):
        return

    teacher_prompts = []
    prompt_paths = get_opsd_teacher_prompt_paths(config)
    batch_size = len(batch.batch["input_ids"])

    for index in range(batch_size):
        sample = _sample_dict_from_dataproto(batch, index)
        teacher_prompt = extract_opsd_teacher_prompt(sample, prompt_paths)
        if teacher_prompt is None:
            raise ValueError(
                f"OPSD teacher prompt is missing for sample index {index}. "
                f"Tried paths: {prompt_paths}"
            )
        teacher_prompts.append(teacher_prompt)

    batch.non_tensor_batch["opsd_teacher_prompt"] = np.array(teacher_prompts, dtype=object)


def extract_opsd_metadata_sample(gen_batch: DataProto, item: int) -> dict[str, Any]:
    result = {}
    for key, value in gen_batch.non_tensor_batch.items():
        if key.startswith("opsd_"):
            result[key] = value[item]
    return result


def extract_opsd_teacher_prompt(sample: dict[str, Any], prompt_paths: list[str]) -> Any | None:
    for path in prompt_paths:
        value = _get_path(sample, path)
        if _has_prompt_value(value):
            return value
    return None


def build_opsd_teacher_batch(
    batch: DataProto,
    tokenizer: Any,
    config: Any,
) -> DataProto:
    """Return a copy of batch whose prompt context is OPSD teacher context.

    The student rollout tokens in `responses` are preserved exactly. The returned
    DataProto is only for teacher/ref distribution computation.
    """
    if "opsd_teacher_prompt" not in batch.non_tensor_batch:
        raise ValueError("OPSD metadata is missing from rollout batch")

    apply_chat_template_kwargs = _select(config, "data.apply_chat_template_kwargs", {}) or {}
    prompts = []
    for teacher_prompt in batch.non_tensor_batch["opsd_teacher_prompt"]:
        prompts.append(_render_teacher_prompt(teacher_prompt, tokenizer, apply_chat_template_kwargs))

    encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    prompt_ids, prompt_attention_mask = postprocess_data(
        input_ids=encoded["input_ids"],
        attention_mask=encoded["attention_mask"],
        max_length=int(_select(config, "data.max_prompt_length")),
        pad_token_id=tokenizer.pad_token_id,
        left_pad=True,
        truncation=str(_select(config, "data.truncation", "error")),
    )

    device = batch.batch["responses"].device
    prompt_ids = prompt_ids.to(device)
    prompt_attention_mask = prompt_attention_mask.to(device)
    responses = batch.batch["responses"]
    response_length = responses.size(-1)
    response_attention_mask = batch.batch["attention_mask"][:, -response_length:].to(device)

    input_ids = torch.cat([prompt_ids, responses], dim=-1)
    attention_mask = torch.cat([prompt_attention_mask, response_attention_mask], dim=-1)
    position_ids = compute_position_id_with_mask(attention_mask)

    teacher_batch = deepcopy(batch)
    teacher_batch.batch["prompts"] = prompt_ids
    teacher_batch.batch["input_ids"] = input_ids
    teacher_batch.batch["attention_mask"] = attention_mask
    teacher_batch.batch["position_ids"] = position_ids
    return teacher_batch


def _sample_dict_from_dataproto(batch: DataProto, index: int) -> dict[str, Any]:
    sample: dict[str, Any] = {}
    for key, value in batch.non_tensor_batch.items():
        sample[key] = value[index]
    return sample


def _render_teacher_prompt(teacher_prompt: Any, tokenizer: Any, apply_chat_template_kwargs: dict[str, Any]) -> str:
    if isinstance(teacher_prompt, np.ndarray):
        teacher_prompt = teacher_prompt.tolist()
    if isinstance(teacher_prompt, (list, tuple)):
        return tokenizer.apply_chat_template(
            list(teacher_prompt),
            add_generation_prompt=True,
            tokenize=False,
            **apply_chat_template_kwargs,
        )
    return str(teacher_prompt)


def _has_prompt_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, np.ndarray):
        return value.size > 0
    if isinstance(value, (list, tuple)):
        return len(value) > 0
    return True


def _get_path(data: Any, path: str) -> Any:
    cur = data
    for part in path.split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        else:
            cur = getattr(cur, part, None)
        if cur is None:
            return None
    return cur


def _select(config: Any, path: str, default: Any = None) -> Any:
    if isinstance(config, (DictConfig, ListConfig)):
        return OmegaConfSelect(config, path, default)
    return _get_path(config, path) if _get_path(config, path) is not None else default


def OmegaConfSelect(config: Any, path: str, default: Any = None) -> Any:
    from omegaconf import OmegaConf

    value = OmegaConf.select(config, path)
    return default if value is None else value
