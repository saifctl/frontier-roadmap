# frontier-roadmap

Public experiments in frontier AI infrastructure. Each project is picked
to either land a cutting-edge job or seed a business while the field is
still thin.

Everything here runs on a single Colab Tesla T4 — commodity hardware on
purpose. The question underneath most of this work: how much of the
"frontier" actually needs a datacenter?

## Labs

- **lab01 — llama.cpp inference.** Decode throughput vs context depth vs
  KV-cache quantization. Headline finding: quantized KV decoded *slower*
  than fp16 on the T4 — 32.6 (q8_0) and 36.2 (q4_0) vs 48.3 tok/s at 8k
  depth. Dequantization cost is the likely cause; we didn't profile it.
- **lab02 — speculative decoding.** Qwen3-0.6B draft, one prompt per
  category, single reported runs. With a 4B target, JSON sped up 1.19×
  (draft max 5) to 1.53× (draft max 8), while code and prose slowed down:
  0.78×/0.79× at 5, 0.16×/0.14× at 8. With a 14B target (draft max 5):
  JSON 1.39×, prose 1.15×, code 0.92×. The payoff depended on the
  prompt, and at draft max 5 the larger target did better on all three.
- **lab03 — post-training loop.** QLoRA fine-tune → GGUF export →
  llama.cpp serving, end to end on the T4.
- **lab04 — LastKV shared-KV retrofit.** 19.6× smaller KV cache at 8k
  context on Qwen3-0.6B, but decode was 3.8× slower there and quality is
  not usable yet: adapter-only test perplexity is 365 vs 21.5 stock
  (S=1024). Adapter-only training plateaued within its 300-step budget;
  also unfreezing attention cut validation perplexity from 223 to 97
  (stock 20.5), with its held-out test run still UNVERIFIED. Plus an
  sm_75 compatibility matrix.

Methodology and results tables in [labs/results/](labs/results/); the
scripts' raw JSON output is not in the repo. Every figure comes from a
real GPU run; anything not yet re-verified is marked UNVERIFIED rather
than smoothed over.

Bugs found along the way were reported upstream:
[Zefan-Cai/LastKV #8–#12](https://github.com/Zefan-Cai/LastKV/issues).

## Roadmap

[TODO.md](TODO.md) — the ranked list of what's next and why.

## Reproduce

All labs run headlessly through
[google-colab-cli](https://github.com/googlecolab/google-colab-cli) on a
T4. No datacenter required — that's the point.

## License

[Apache-2.0](LICENSE). Copyright 2027 saifctl.
