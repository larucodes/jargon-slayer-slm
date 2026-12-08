# Jargon Slayer SLM

Fine-tuning **Qwen/Qwen2.5-1.5B-Instruct** with LoRA (`peft==0.13.2`) to convert noisy **Hinglish textile B2B WhatsApp orders and price enquiries** into strict, normalized 5-key JSON records.

---

## Overview

Indian textile B2B distributors (Surat, Bhiwandi, Ahmedabad, Delhi, Tiruppur) receive high-volume WhatsApp messages mixing Hindi, English, SMS abbreviations, slang color terms, and inconsistent units (e.g., `"Arre rayon 14kg me blk shade 15 rls ka kya lagayenge bhai"`).

This project trains a compact **1.5B Small Language Model** with Low-Rank Adaptation (LoRA) to extract and normalize every message into a strict JSON object with **no markdown fences or commentary**:

```json
{
  "item": "string | null",
  "quantity": "int | null",
  "unit": "\"m\" | \"kg\" | \"rolls\" | \"than\" | \"pcs\" | null",
  "color": "string | null",
  "intent": "\"price_check\" | \"order\" | \"availability\" | \"other\""
}
```

---

## Repository Structure

- [data/train_180.jsonl](file:///c:/Users/laran/OneDrive/Desktop/jargon-slayer-slm/data/train_180.jsonl) — 180 synthetic training examples (template families 1–8)
- [data/test_20.jsonl](file:///c:/Users/laran/OneDrive/Desktop/jargon-slayer-slm/data/test_20.jsonl) — 20 unseen evaluation examples (template families 9–10, zero input overlap with train)
- [scripts/generate_data.py](file:///c:/Users/laran/OneDrive/Desktop/jargon-slayer-slm/scripts/generate_data.py) — Deterministic generator (`SEED = 42`) for all 10 template families
- [scripts/infer.py](file:///c:/Users/laran/OneDrive/Desktop/jargon-slayer-slm/scripts/infer.py) — Deterministic inference runner for Base or PEFT LoRA models
- [scripts/evaluate.py](file:///c:/Users/laran/OneDrive/Desktop/jargon-slayer-slm/scripts/evaluate.py) — Strict `json.loads()` exact-match evaluator, per-field scorer, and Base-vs-LoRA error diff generator
- [final_slm.ipynb](file:///c:/Users/laran/OneDrive/Desktop/jargon-slayer-slm/final_slm.ipynb) — End-to-end Colab training and evaluation notebook
- [adapter/](file:///c:/Users/laran/OneDrive/Desktop/jargon-slayer-slm/adapter/adapter_config.json) — Trained LoRA adapter weights (`adapter_model.safetensors`) and tokenizer artifacts
- [outputs/base/predictions.jsonl](file:///c:/Users/laran/OneDrive/Desktop/jargon-slayer-slm/outputs/base/predictions.jsonl) & [outputs/lora/predictions.jsonl](file:///c:/Users/laran/OneDrive/Desktop/jargon-slayer-slm/outputs/lora/predictions.jsonl) — Test predictions on `test_20.jsonl`
- [report/eval_report.md](file:///c:/Users/laran/OneDrive/Desktop/jargon-slayer-slm/report/eval_report.md), [report/eval_summary.json](file:///c:/Users/laran/OneDrive/Desktop/jargon-slayer-slm/report/eval_summary.json), & [report/evaluation_report.pdf](file:///c:/Users/laran/OneDrive/Desktop/jargon-slayer-slm/report/evaluation_report.pdf) — Evaluation artifacts and 2-page report
- [requirements.txt](file:///c:/Users/laran/OneDrive/Desktop/jargon-slayer-slm/requirements.txt) — Python dependencies

---

## Dataset Design (`10` Disjoint Template Families)

| Split | Families | Rows | Intent Breakdown | Structure Focus |
| --- | --- | ---: | --- | --- |
| **Train** (`data/train_180.jsonl`) | 1–8 | 180 | `order`: 60, `price_check`: 53, `availability`: 45, `other`: 22 | Direct orders, rate checks, stock checks, multiline SMS shorthand, Hinglish color/unit slang, conditional repeat orders, partial nulls, general B2B chatter |
| **Test** (`data/test_20.jsonl`) | 9–10 | 20 | `order`: 6, `price_check`: 5, `availability`: 5, `other`: 4 | Unseen conversational voice-note Hinglish (Family 9) & unseen compact bracketed/piped pings (Family 10) |

Key normalizations learned by the model:
- **Items**: `malmal` → `muslin cotton`, `jorjet silk` → `silk georgette`, `kambric` → `cambric cotton`, `14kg rayon` → `rayon 14kg`, `polyviscose` → `poly viscose`
- **Units**: `mtr` / `mtrs` / `meters` → `m`, `rls` → `rolls`, `thn` / `thans` → `than`, `pc` / `pieces` → `pcs`, `kilo` → `kg`
- **Colors**: `safed` → `white`, `blk` / `kala` → `black`, `gulabi` → `pink`, `mehroon` → `maroon`, `firozi` → `sky blue`, `biscuit` → `beige`, `ylw` → `yellow`

---

## Experimentation Log

All experiments used `Qwen/Qwen2.5-1.5B-Instruct` (`torch.float16`, `device_map="auto"`), greedy decoding (`do_sample=False`, `max_new_tokens=128`), and assistant-only SFT loss masking (`labels = -100` on system + user prompt tokens, `batch_size=4`).

- **LoRA Configuration** (`peft==0.13.2`): `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `bias="none"`, `target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`
- **Trainable Parameters**: `18,464,768` / `1,562,179,072` (`1.1820%`)
- **Optimizer & Schedule**: `AdamW` (`weight_decay=0.01`), gradient norm clipping (`1.0`), cosine LR schedule with 10% linear warmup

| Run | Configuration | Training Loss | Test Exact Match | Outcome & Notes |
| --- | --- | --- | ---: | --- |
| **1. Zero-Shot Base** | Pretrained `Qwen2.5-1.5B-Instruct`, no fine-tuning | — | **0.00% (0/20)** | 17/20 wrapped JSON in ` ```json ` markdown fences; remaining 3/20 failed item/unit/intent normalization. |
| **2. Failed LoRA Run** | `lr=3e-3`, `1 epoch` (45 steps) | Ep 1: `0.5042` | — | Learning rate ~15x too high; learned JSON format on `test_001` but dropped `color` (`null`) and misclassified `intent` (`"price_check"` instead of `"other"`). |
| **3. Eval Key Fix** | `lr=2e-4`, `3 epochs` (initial Cell 1 dump) | — | *0.00% (false read)* | Initial Cell 1 script saved predictions under `"raw_prediction"`, whereas `evaluate.py` reads `"raw_output"` / `"prediction"` / `"output"`. Fixed in Cell 2 without retraining. |
| **4. Final LoRA Run** | `lr=2e-4`, `3 epochs` (135 steps, 13 warmup) | Ep 1: `0.2082` → Ep 2: `0.0169` → Ep 3: `0.0035` | **75.00% (15/20)** | Clean convergence; **100% Valid JSON**, **100% Exact Keys**, **15 LoRA Wins**, **0 Regressions**. |

---

## Results: Base (0%) vs. LoRA (75% Exact Match)

Evaluated strictly on the 20 unseen examples in `data/test_20.jsonl` via `python scripts/evaluate.py`:

| Metric | Base Model | LoRA Adapter | Delta |
| --- | ---: | ---: | ---: |
| **Exact Match** | **0.00% (0/20)** | **75.00% (15/20)** | **+75.00%** |
| **Valid JSON** | 15.00% (3/20) | 100.00% (20/20) | +85.00% |
| **Exact Keys** | 15.00% (3/20) | 100.00% (20/20) | +85.00% |
| Field: `item` | 5.00% (1/20) | 95.00% (19/20) | +90.00% |
| Field: `quantity` | 15.00% (3/20) | 100.00% (20/20) | +85.00% |
| Field: `unit` | 10.00% (2/20) | 100.00% (20/20) | +90.00% |
| Field: `color` | 15.00% (3/20) | 85.00% (17/20) | +70.00% |
| Field: `intent` | 5.00% (1/20) | 90.00% (18/20) | +85.00% |

**Error Diff Summary**: Both Passed `0` | LoRA Wins `15` | Regressions `0` | Both Failed `5`

---

## Failure Analysis

### Base Model Failure Modes (20/20 failed)
1. **Markdown Fence Wrapping (17/20)**: Despite explicit system-prompt instructions, the zero-shot model wrapped JSON responses in ```` ```json ... ``` ```` blocks, causing strict `json.loads()` parsing to fail (`Expecting value: line 1 column 1`).
2. **Missing Domain Normalization (3/3 valid JSON rows)**: Even when raw JSON parsed cleanly (`test_012`, `test_014`, `test_020`), the base model copied raw surface strings (`"malmal"`, `"knit jersey"`) or hallucinated units (`"unit": "card"` for `"shade card"`).

### LoRA Remaining Failures (5/20 failed: `test_001`, `test_007`, `test_009`, `test_012`, `test_015`)

| Test ID | Unseen Input | Gold vs. LoRA Prediction | Root Cause |
| --- | --- | --- | --- |
| `test_001` | `Kal jo slaty cotton jersey ka swatch dikhaya tha uska photo firse bhejna` | `color`: `"grey"` vs **`"sky blue"`** | **Out-of-vocabulary slang color**: `"grey"` appeared only once in `train_180.jsonl` (`train_061`, as `"gray"`), and `"slaty"` appeared **0 times** in training. |
| `test_009` | `Abhi godown check krke batana linen slub fabric slaty ready mil payega kya` | `color`: `"grey"` vs **`"slate blue"`** | Same unseen `"slaty"` gap — the model fell back to pretrained phonetic priors (`slate` → `"slate blue"` / `"sky blue"`). |
| `test_007` | `Suno Delhi transport wale ne abhi tak bilty upload nahi ki hai zara dekhna` | `item`: `null`, `color`: `null` vs **`"polyester georgette"`, `"yellow"`** | **Null-entity under-representation**: Only 5/180 training rows had all-null `item`/`color` (17/22 `"other"` rows still named a fabric). The model hallucinated entities on unseen bilty chatter. |
| `test_012` | `Ready? (knit jersey) -> 6 rolls [any shade]` | `intent`: `"availability"` vs **`"order"`** | **Ambiguous `"ready"` + quantity prior**: In training, `"ready"` appeared 8× as `availability` and 6× as `order` (`"Agar ... ready h to 6 rolls dispatch krdo"`). Unseen arrow syntax + explicit qty biased toward `"order"`. |
| `test_015` | `[poly crepe / black] -> 30 thans confirm krna` | `intent`: `"order"` vs **`"availability"`** | **Unseen `"confirm krna"` phrasing**: Training `"confirm"` examples always said `"confirm order"` / `"Order confirm:"`. Without `"order"`, `"confirm krna"` in bracketed syntax was misread as stock confirmation. |

### Recommended Fixes for v2
1. Ensure every alias in `COLORS` and `ITEMS` (especially `"slaty"` → `"grey"`) has balanced coverage across training folds.
2. Increase pure all-null `"other"` examples (bilty/LR, NEFT payment, GST/ledger queries) from 5/180 (~2.8%) to ~10–15% of training data to curb entity hallucination.
3. Add compact question/confirmation edge cases (`"Ready?"`, `"confirm krna"`) to disambiguate `order` vs. `availability` when quantities are present.

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Regenerate datasets
python scripts/generate_data.py

# 2. Run inference (Base vs. LoRA)
python scripts/infer.py --input data/test_20.jsonl --output outputs/base/predictions.jsonl --load_in_4bit
python scripts/infer.py --input data/test_20.jsonl --adapter_path adapter --output outputs/lora/predictions.jsonl --load_in_4bit

# 3. Evaluate Exact Match & generate diffs
python scripts/evaluate.py --base outputs/base/predictions.jsonl --lora outputs/lora/predictions.jsonl
```
