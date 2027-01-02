# frontier-roadmap

Public experiments in frontier AI infrastructure. Each project is picked
to either land a cutting-edge job or seed a business while the field is
still thin.

Everything here runs on a single Colab Tesla T4 — commodity hardware on
purpose. The question underneath most of this work: how much of the
"frontier" actually needs a datacenter?

## Labs

- **lab01 — llama.cpp inference.** Decode throughput vs context depth vs
  KV-cache quantization. Headline finding: quantized KV was *slower*
  than fp16 on Turing — dequant cost beats the memory savings on this
  architecture.
- **lab02 — speculative decoding.** Draft-model acceptance rates on real
  workloads. 1.19–1.53× speedup on JSON, an actual slowdown on code and
  prose with a 0.6B draft — weight ratio matters more than the technique.
- **lab03 — post-training loop.** QLoRA fine-tune → GGUF export →
  llama.cpp serving, end to end on the T4.
- **lab04 — LastKV shared-KV retrofit.** 19.6× measured KV compression at
  8k context on Qwen3-0.6B, a distillation ablation that found exactly
  where the adapter-only ceiling is, and a full sm_75 compatibility
  matrix.

Methodology and raw numbers in [labs/results/](labs/results/). Every
figure comes from a real GPU run; anything not yet re-verified is marked
UNVERIFIED rather than smoothed over.

Bugs found along the way were reported upstream:
[Zefan-Cai/LastKV #8–#12](https://github.com/Zefan-Cai/LastKV/issues).

## Roadmap

[TODO.md](TODO.md) — the ranked list of what's next and why.

## Reproduce

All labs run headlessly through
[google-colab-cli](https://github.com/googlecolab/google-colab-cli) on a
T4. No datacenter required — that's the point.
