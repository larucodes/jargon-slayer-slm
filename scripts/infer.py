"""Run inference with base Qwen2.5-1.5B-Instruct or a fine-tuned PEFT LoRA adapter.

Usage examples:
  # Base model inference on test_20.jsonl
  python scripts/infer.py --input data/test_20.jsonl --output outputs/base/predictions.jsonl --load_in_4bit

  # LoRA adapter inference on test_20.jsonl
  python scripts/infer.py --input data/test_20.jsonl --adapter_path adapter --output outputs/lora/predictions.jsonl --load_in_4bit
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

SYSTEM_PROMPT = (
    "You are an information extraction assistant for a textile B2B distributor.\n"
    "Extract structured order/enquiry details from the noisy Hinglish WhatsApp message.\n"
    "Return ONLY a valid JSON object with exactly these 5 keys:\n"
    '- "item": fabric/product name in normalized lowercase English (string or null)\n'
    '- "quantity": numeric quantity (integer or null)\n'
    '- "unit": one of "m", "kg", "rolls", "than", "pcs", or null\n'
    '- "color": color in normalized lowercase English (string or null)\n'
    '- "intent": one of "price_check", "order", "availability", "other"\n'
    "Do not include markdown fences, explanations, or extra keys."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run structured JSON extraction inference on Hinglish textile messages."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/test_20.jsonl"),
        help="Input JSONL dataset path (default: data/test_20.jsonl).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL predictions path. Defaults to outputs/lora/predictions.jsonl if --adapter_path is set, else outputs/base/predictions.jsonl.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help=f"Base Hugging Face model ID (default: {DEFAULT_MODEL_NAME}).",
    )
    parser.add_argument(
        "--adapter_path",
        type=Path,
        default=None,
        help="Optional path to PEFT LoRA adapter directory (e.g., adapter).",
    )
    parser.add_argument(
        "--load_in_4bit",
        action="store_true",
        help="Load base model in 4-bit NF4 quantization via bitsandbytes (recommended for Colab T4).",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=128,
        help="Maximum new tokens to generate per example (default: 128).",
    )
    parser.add_argument(
        "--device_map",
        type=str,
        default="auto",
        help="Transformers device_map setting (default: auto).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of input rows to run.",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_num} of {path}: {exc}") from exc
    return rows


def load_model_and_tokenizer(
    model_name: str,
    adapter_path: Path | None,
    load_in_4bit: bool,
    device_map: str,
):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {"device_map": device_map}
    if load_in_4bit:
        compute_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
    else:
        model_kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    if adapter_path is not None:
        if not adapter_path.exists():
            raise FileNotFoundError(f"LoRA adapter directory not found: {adapter_path}")
        model = PeftModel.from_pretrained(model, str(adapter_path))

    model.eval()
    return model, tokenizer


def build_prompt(tokenizer, user_text: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def run_inference(args: argparse.Namespace) -> None:
    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    output_path = args.output
    if output_path is None:
        output_path = (
            Path("outputs/lora/predictions.jsonl")
            if args.adapter_path is not None
            else Path("outputs/base/predictions.jsonl")
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(args.input)
    if args.limit is not None:
        rows = rows[: args.limit]

    mode_label = f"LoRA ({args.adapter_path})" if args.adapter_path else "Base"
    print(f"Loading {args.model_name} [{mode_label}] (4bit={args.load_in_4bit})...")
    model, tokenizer = load_model_and_tokenizer(
        model_name=args.model_name,
        adapter_path=args.adapter_path,
        load_in_4bit=args.load_in_4bit,
        device_map=args.device_map,
    )

    predictions: list[dict[str, Any]] = []
    total_start = time.perf_counter()

    for row in tqdm(rows, desc=f"Inferring [{mode_label}]"):
        prompt = build_prompt(tokenizer, row["input"])
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        elapsed = time.perf_counter() - t0

        generated_tokens = output_ids[0, prompt_len:]
        raw_output = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

        predictions.append(
            {
                "id": row.get("id"),
                "family": row.get("family"),
                "family_name": row.get("family_name"),
                "input": row["input"],
                "target": row.get("target"),
                "raw_output": raw_output,
                "latency_sec": round(elapsed, 4),
            }
        )

    total_elapsed = time.perf_counter() - total_start
    with output_path.open("w", encoding="utf-8") as f:
        for pred in predictions:
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")

    avg_latency = total_elapsed / len(predictions) if predictions else 0.0
    print(
        f"Saved {len(predictions)} predictions to {output_path} "
        f"(total={total_elapsed:.2f}s, avg={avg_latency:.2f}s/row)"
    )


def main() -> None:
    args = parse_args()
    run_inference(args)


if __name__ == "__main__":
    main()
