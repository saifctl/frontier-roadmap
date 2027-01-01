"""Unsloth QLoRA SFT skeleton for a 4B model on a Colab T4 (15 GiB VRAM).

Features:
  - 4-bit NF4 QLoRA via Unsloth FastLanguageModel (default: unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit)
  - LoRA r=16, alpha=16 across attention + MLP projections
  - Built-in tiny Alpaca-style dataset (or optional Hugging Face dataset via DATASET_NAME)
  - Smoke-check mode by default (MAX_STEPS=3, EXPORT_GGUF=0) to verify training starts cleanly on T4
  - Optional GGUF export (EXPORT_GGUF=1, QUANT_METHOD=q4_k_m) to feed back into lab01/lab02

Run via:
    colab --auth=adc exec -s train --timeout 300 -f labs/lab03-posttrain/train_qlora_sft.py

Optional env vars (--env KEY=VALUE):
    MODEL_NAME       HF model id (default: unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit)
    MAX_SEQ_LEN      Sequence length (default: 1024)
    LORA_R           LoRA rank (default: 16)
    MAX_STEPS        Optimizer steps (default: 3 for smoke check; set 60+ for a real tune)
    BATCH_SIZE       Per-device train batch size (default: 2)
    GRAD_ACCUM       Gradient accumulation steps (default: 4)
    LEARNING_RATE    Peak learning rate (default: 2e-4)
    DATASET_NAME     Optional HF dataset (e.g. yahma/alpaca-cleaned); empty uses built-in tiny Alpaca set
    OUTPUT_DIR       Checkpoint/adapter directory (default: /content/lab03_outputs)
    EXPORT_GGUF      Set to 1 to export merged GGUF after training (default: 0)
    QUANT_METHOD     GGUF quantization method (default: q4_k_m)
    RESULT_JSON      Path to save JSON summary (default: /content/lab03_result.json)
"""

import json
import os
import time
from pathlib import Path

MODEL_NAME = os.environ.get("MODEL_NAME", "unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit")
FALLBACK_MODEL = "unsloth/Qwen3-4B-unsloth-bnb-4bit"
MAX_SEQ_LEN = int(os.environ.get("MAX_SEQ_LEN", "1024"))
LORA_R = int(os.environ.get("LORA_R", "16"))
MAX_STEPS = int(os.environ.get("MAX_STEPS", "3"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "2"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "4"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "2e-4"))
DATASET_NAME = os.environ.get("DATASET_NAME", "").strip()
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/content/lab03_outputs"))
EXPORT_GGUF = os.environ.get("EXPORT_GGUF", "0") == "1"
QUANT_METHOD = os.environ.get("QUANT_METHOD", "q4_k_m")
RESULT_JSON = Path(os.environ.get("RESULT_JSON", "/content/lab03_result.json"))

ALPACA_PROMPT = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}{eos}"""

TINY_ALPACA_DATA = [
    {
        "instruction": "Explain why KV cache quantization helps fit longer contexts on a 15 GB GPU.",
        "input": "Model: Qwen3-4B Q4_K_M, GPU: Tesla T4 15 GiB.",
        "output": "Quantizing K and V tensors from fp16 to q8_0 or q4_0 cuts KV cache memory by ~2x to ~4x, freeing VRAM for longer context windows or higher batch concurrency without changing model weights.",
    },
    {
        "instruction": "Write a concise Python function to compute tokens per second.",
        "input": "Inputs: token_count (int), elapsed_sec (float).",
        "output": "def tokens_per_sec(token_count: int, elapsed_sec: float) -> float:\n    return token_count / elapsed_sec if elapsed_sec > 0 else 0.0",
    },
    {
        "instruction": "Summarize how speculative decoding preserves exact output distribution.",
        "input": "",
        "output": "A small draft model proposes K tokens cheaply, and the target model verifies all K tokens in a single parallel forward pass. Rejected tokens are resampled from the adjusted target distribution, guaranteeing lossless equivalence.",
    },
    {
        "instruction": "Convert this benchmark summary into valid JSON.",
        "input": "context 2048, kv f16, prompt 420 tok/s, gen 34.5 tok/s",
        "output": '{"context": 2048, "kv_type": "f16", "prompt_tok_s": 420.0, "gen_tok_s": 34.5}',
    },
    {
        "instruction": "What CUDA compute capability does the NVIDIA Tesla T4 have?",
        "input": "",
        "output": "The NVIDIA Tesla T4 uses the Turing architecture with CUDA compute capability 7.5 (sm_75). It supports fp16 Tensor Cores and int8/int4 MMA, but does not have native bf16 hardware support.",
    },
    {
        "instruction": "Give one reason to use QLoRA r=16 instead of full fine-tuning for a 4B model on a T4.",
        "input": "",
        "output": "Full fp16 fine-tuning with AdamW states requires over 32 GB of VRAM for a 4B model, exceeding the T4's 15 GB limit. 4-bit QLoRA with r=16 trains only ~1% of parameters and fits comfortably under 8 GB.",
    },
    {
        "instruction": "Explain the difference between prefill (pp) and token generation (tg) bottlenecks.",
        "input": "",
        "output": "Prefill processes many prompt tokens in parallel and is typically compute-bound, whereas autoregressive token generation reads all model weights for one token per step and is memory-bandwidth-bound.",
    },
    {
        "instruction": "List two llama.cpp flags needed to test q8_0 KV cache quantization.",
        "input": "",
        "output": "Pass `--cache-type-k q8_0 --cache-type-v q8_0` together with Flash Attention (`-fa on` in llama-cli or `-fa 1` in llama-bench), which is required for quantized V cache.",
    },
    {
        "instruction": "Why does speculative decoding typically achieve higher acceptance rates on JSON or code than open-ended prose?",
        "input": "",
        "output": "Structured outputs like JSON and boilerplate code have lower token entropy and predictable syntax, so a small draft model matches the target model's top tokens more frequently.",
    },
    {
        "instruction": "Write a bash one-liner to check GPU memory usage via nvidia-smi.",
        "input": "",
        "output": "nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader",
    },
    {
        "instruction": "What does LoRA rank r control during fine-tuning?",
        "input": "",
        "output": "Rank r sets the inner dimension of the low-rank update matrices A and B added to each adapted weight matrix, trading off adapter capacity against trainable parameter count and memory.",
    },
    {
        "instruction": "Explain why detached subprocess execution is helpful when running long jobs via Colab CLI.",
        "input": "",
        "output": "Client-side exec RPC timeouts can interrupt long-running cells; spawning a detached process with start_new_session=True logging to /content lets the job finish reliably while polling its log.",
    },
    {
        "instruction": "Estimate the weight footprint of a 4B parameter model quantized to Q4_K_M.",
        "input": "",
        "output": "At roughly 4.8 bits per parameter on average, a 4B Q4_K_M GGUF occupies approximately 2.4 to 2.5 GiB on disk and in VRAM.",
    },
    {
        "instruction": "What is the role of the EOS token in instruction fine-tuning?",
        "input": "",
        "output": "Appending the EOS token to each training response teaches the model when to stop generating so it does not ramble past the end of an answer at inference time.",
    },
    {
        "instruction": "Name the two main targets built in lab01 for benchmarking and interactive runs.",
        "input": "",
        "output": "llama-bench measures standardized prompt-processing and generation throughput, while llama-cli executes end-to-end prompts with configurable KV cache types and speculative draft models.",
    },
    {
        "instruction": "Why should you pin CMAKE_CUDA_ARCHITECTURES=75 when compiling llama.cpp on a T4?",
        "input": "",
        "output": "Pinning architecture 75 compiles CUDA kernels solely for Turing (sm_75) instead of generating PTX/SASS for many GPU generations, drastically cutting compile time on Colab's 2-vCPU VM.",
    },
]


def load_model_and_tokenizer():
    from unsloth import FastLanguageModel

    candidates = [MODEL_NAME]
    if FALLBACK_MODEL not in candidates:
        candidates.append(FALLBACK_MODEL)

    last_err = None
    for name in candidates:
        try:
            print(f"Loading 4-bit model: {name} (max_seq_len={MAX_SEQ_LEN})...")
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=name,
                max_seq_length=MAX_SEQ_LEN,
                dtype=None,  # Auto-selects fp16 on Tesla T4 (sm_75)
                load_in_4bit=True,
                token=False,
            )
            return name, model, tokenizer
        except Exception as exc:
            print(f"Failed to load {name}: {exc}")
            last_err = exc
    raise RuntimeError(f"Could not load any candidate model: {last_err}")


def build_dataset(tokenizer):
    from datasets import Dataset, load_dataset

    eos = tokenizer.eos_token or ""

    def fmt(example):
        return {
            "text": ALPACA_PROMPT.format(
                instruction=example.get("instruction", ""),
                input=example.get("input", ""),
                output=example.get("output", ""),
                eos=eos,
            )
        }

    if DATASET_NAME:
        print(f"Loading HF dataset: {DATASET_NAME} (first 256 rows)...")
        ds = load_dataset(DATASET_NAME, split="train[:256]")
    else:
        print(f"Using built-in tiny Alpaca dataset ({len(TINY_ALPACA_DATA)} examples)...")
        ds = Dataset.from_list(TINY_ALPACA_DATA)

    return ds.map(fmt)


def main() -> None:
    import unsloth  # noqa: F401 — must be imported before torch/trl/peft for Unsloth patches
    import torch
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from trl import SFTConfig, SFTTrainer

    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()

    loaded_model_name, model, tokenizer = load_model_and_tokenizer()

    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=LORA_R,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,} / {total:,} ({100.0 * trainable / total:.2f}%)")

    dataset = build_dataset(tokenizer)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    use_bf16 = is_bfloat16_supported()
    sft_args = SFTConfig(
        output_dir=str(OUTPUT_DIR),
        dataset_text_field="text",
        max_length=MAX_SEQ_LEN,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        warmup_steps=1,
        max_steps=MAX_STEPS,
        learning_rate=LEARNING_RATE,
        fp16=not use_bf16,
        bf16=use_bf16,
        logging_steps=1,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=42,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=sft_args,
    )

    print(f"Starting QLoRA SFT (max_steps={MAX_STEPS}, r={LORA_R}, fp16={not use_bf16}, bf16={use_bf16})...")
    t_train = time.time()
    train_stats = trainer.train()
    train_sec = time.time() - t_train

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
    adapter_dir = OUTPUT_DIR / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"Saved LoRA adapter to {adapter_dir}")

    gguf_exported = False
    gguf_dir = OUTPUT_DIR / "gguf"
    if EXPORT_GGUF:
        print(f"Exporting merged GGUF ({QUANT_METHOD}) to {gguf_dir}...")
        model.save_pretrained_gguf(
            str(gguf_dir),
            tokenizer,
            quantization_method=QUANT_METHOD,
        )
        gguf_exported = True
    else:
        print("Skipping GGUF export (set EXPORT_GGUF=1 to export).")

    loss_history = [
        {"step": h["step"], "loss": h["loss"]}
        for h in trainer.state.log_history
        if "loss" in h
    ]

    summary = {
        "model_name": loaded_model_name,
        "gpu": torch.cuda.get_device_name(0),
        "lora_r": LORA_R,
        "max_seq_len": MAX_SEQ_LEN,
        "max_steps": MAX_STEPS,
        "batch_size": BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "fp16": not use_bf16,
        "bf16": use_bf16,
        "dataset_size": len(dataset),
        "trainable_params": trainable,
        "total_params": total,
        "train_runtime_sec": round(train_sec, 2),
        "total_wall_sec": round(time.time() - t_start, 2),
        "final_train_loss": round(float(train_stats.training_loss), 4),
        "loss_history": loss_history,
        "peak_vram_gib": round(peak_vram_gb, 2),
        "adapter_dir": str(adapter_dir),
        "gguf_exported": gguf_exported,
        "quant_method": QUANT_METHOD,
    }
    RESULT_JSON.write_text(json.dumps(summary, indent=2))
    print("\n=== LAB03 SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
