---
base_model: Qwen/Qwen3-VL-8B-Instruct
language:
- en
license: apache-2.0
pipeline_tag: image-text-to-text
tags:
- spatial-reasoning
- world-models
- qwen3-vl
- relational-supervision
---

# WorldIDE-8B

Official model checkpoint (`Qwen3-VL-8B-Instruct` backbone) for **Supervise Relations, Not Answers: Relational State Identification for Spatial World Models** ([arXiv:2611.41228](https://arxiv.org/abs/2611.41228)).

- **Project Homepage:** [`yihaohu0118.github.io/WorldIDE`](https://yihaohu0118.github.io/WorldIDE/)
- **GitHub Code Repository:** [`yihaohu0118/WorldIDE`](https://github.com/yihaohu0118/WorldIDE)
- **Model Checkpoint:** [`mis2/WorldIDE-8B`](https://huggingface.co/mis2/WorldIDE-8B)
- **Training Annotations, Synth Media & Diagnostics:** [`mis2/WorldIDE-Annotations`](https://huggingface.co/datasets/mis2/WorldIDE-Annotations)
- **Paper:** [arXiv:2611.41228](https://arxiv.org/abs/2611.41228)

---

## Model Summary

- **Base Model:** `Qwen/Qwen3-VL-8B-Instruct` (config SHA-256 `5cd45286...`, weight index `520b2e05...`, tokenizer `a5d85b6d...`)
- **Checkpoint Marker SHA-256:** `0f1e054316cdbada3e1959e36c354cd03a08ed0ddddda53a2ee42792dc93c8a4`
- **Training Data:** 45,472 source-grounded relational examples (`categorical` 30,635 / `metric` 2,545 / `trajectory` 6,381 / `observer_motion` 5,911)
- **Normalized Family Loss Mass:** `(1/12, 1/3, 1/3, 1/4)`
- **Training Budget:** 1 epoch, 1,421 optimizer updates, global batch size 32, seed 509, lr `2e-6`, cosine schedule, `bfloat16`, FlashAttention 2, GPU-only ZeRO-3 (no CPU/NVMe offload)

---

## Quickstart Inference

```python
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "mis2/WorldIDE-8B"
processor = AutoProcessor.from_pretrained(
    model_id,
    trust_remote_code=True,
    use_fast=True,
    fix_mistral_regex=False,  # preserves exact frozen tokenizer regex behavior
)
processor.image_processor.size = {
    "shortest_edge": 128 * 28 * 28,
    "longest_edge": 256 * 28 * 28,  # 200,704 pixels (exact paper training/eval cap)
}

model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
    attn_implementation="flash_attention_2",  # use "sdpa" if FlashAttention 2 is unavailable
).eval()

frames = [Image.open(p).convert("RGB") for p in ["frame_00.jpg", "frame_01.jpg", "frame_02.jpg"]]
messages = [{
    "role": "user",
    "content": [{"type": "image", "image": im} for im in frames]
    + [{"type": "text", "text": "After the camera turned right, which side is the sofa on?"}],
}]
prompt = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, add_vision_id=True
)
inputs = processor(text=[prompt], images=frames, padding=True, return_tensors="pt").to(model.device)
with torch.inference_mode():
    out = model.generate(**inputs, do_sample=False, max_new_tokens=128, use_cache=True)
print(processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip())
```

A ready-to-run CLI wrapper is included at [`scripts/eval/infer_worldide.py`](../scripts/eval/infer_worldide.py).

---

## Complete Benchmark Performance (Greedy Decoding)

| Benchmark | Population | Base (`Qwen3-VL-8B`) | Joint Control | **WorldIDE** | $\Delta$ vs. Base |
|---|---|---:|---:|---:|---:|
| OST-Bench | 1,386 scenes / 9,528 items | 50.78 | 64.10 | **64.55** | +13.78 |
| UCS-Bench | 532 videos / 8,114 Qs | 45.24 | 58.71 | **58.39** | +13.15 |
| SIS-Bench | 1,601 videos / 4,856 Qs | 65.09 | 77.76 | **77.90** | +12.81 |
| **Mean** | Equal-weight 3-bench | 53.70 | 66.86 | **66.95** | **+13.25** |

## Related Control & Ablation Checkpoints

See [ARTIFACT_INVENTORY.json](ARTIFACT_INVENTORY.json) for exact SHA-256 shard digests of all paper checkpoints:
- **Joint Control** (`chrono_source35`, marker `b176a071...`), **`w/o categorical`** (`98276b50...`), and **`w/o observer motion`** (`516f96c5...`) are archived in public Hugging Face Storage Bucket [`HU22333/arr-spatial-dev2-archive`](https://huggingface.co/buckets/HU22333/arr-spatial-dev2-archive) and can be downloaded and SHA-256 verified into standard HF directories via [`scripts/release/download_archived_checkpoints.py`](../scripts/release/download_archived_checkpoints.py).
- **`w/o trajectory`** and **`w/o metric`** weights are not hosted; both are deterministically reproducible via [`scripts/data/build_worldide_family_ablation.py`](../scripts/data/build_worldide_family_ablation.py) and [`scripts/train/run_worldide_family_ablation_sft.py`](../scripts/train/run_worldide_family_ablation_sft.py) (seed 509, 1,421 updates).

## Intended Use & Limitations

- Designed for research on streaming spatial understanding, cross-operation distinguishability, and visual state representations.
- Not audited for safety-critical embodied control, autonomous navigation, or surveillance.
- Signed observer-relative directional discrimination (`signed_sector`) remains challenging (`3.13%` native PairAcc) and should not be assumed solved by aggregate QA accuracy.
- Upstream physical-space overlap disclosure is published in [`data/audits/scene_overlap_summary.md`](../data/audits/scene_overlap_summary.md).

## Citation

```bibtex
@article{hu2026worldide,
  title={Supervise Relations, Not Answers: Relational State Identification for Spatial World Models},
  author={Hu, Yihao and Wang, Pan and Lin, Yitong and Zeng, Xianglong and Liu, Deyuan and Wan, Mingda and Wang, Hang and Tong, Yongqi and Wu, Wei and Wen, Zhihao},
  journal={arXiv preprint arXiv:2611.41228},
  year={2026}
}
```
