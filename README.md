# frontier-roadmap

Building frontier AI-infrastructure skills in public — projects picked to
either land a cutting-edge job or seed a business while the field is still thin.

## What I'm doing

Running real inference experiments on a Colab T4 and publishing the numbers:

- **[lab01-llamacpp](labs/lab01-llamacpp)** — llama.cpp decode tok/s vs
  context depth vs KV-cache quantization
- **[lab02-speculative](labs/lab02-speculative)** — speculative decoding
  acceptance rates on real workloads (JSON vs code vs prose)
- **[lab03-posttrain](labs/lab03-posttrain)** — full loop: QLoRA fine-tune →
  GGUF export → serve
- **[lab04-lastkv](labs/lab04-lastkv)** — LastKV shared-KV retrofit on
  commodity hardware: 19.6× measured KV compression at 8k, distillation
  ablations, sm_75 compatibility matrix

Results in [labs/results/](labs/results/) — every number from a real GPU run;
unverified work is marked UNVERIFIED.

Upstream bugs found along the way are filed on
[Zefan-Cai/LastKV](https://github.com/Zefan-Cai/LastKV/issues) (#8–#11).

## Project list

[TODO.md](TODO.md) — ranked projects and follow-ups.

## Running the labs yourself

Everything runs on a headless Colab T4 via
[google-colab-cli](https://github.com/googlecolab/google-colab-cli).
Start here: [docs/guest-colab-prompt.md](docs/guest-colab-prompt.md).
