# Projects & follow-ups

Ranking rule: each project must produce (a) a public artifact (repo + writeup),
(b) a number someone can quote, and (c) a skill that transfers to inference
infrastructure — the part of AI where money currently concentrates.

## Tier 1 — do first

- [ ] **LastKV on commodity GPU** — run the `LastKV-Qwen3.5-4B` retrofit (or the
  retrofit CLI on a small donor) on the T4 and reproduce the KV-compression
  claim at small scale: cache bytes/token before vs after, perplexity delta.
  Artifact: benchmark repo + post. Why: KV cache is *the* inference bottleneck;
  nobody has public "does it work on a $200 card" data. Repo: github.com/Zefan-Cai/LastKV
  - [x] Small-donor retrofit on the T4 (Qwen3-0.6B): cache size before/after
    and perplexity delta — [lab04](labs/results/lab04-lastkv.md)
  - [ ] Held-out test perplexity for the unfrozen-attention checkpoint
    (UNVERIFIED: the VM was recycled before it ran)
  - [ ] Post
- [ ] **LastKV backend for llama.cpp** — implement the shared-KV engine spec
  upstream left open (README lists "Apple Silicon MLX / llama.cpp Engine Spec"
  with no backend). A merged llama.cpp PR touching KV-cache internals is the
  single strongest artifact on this list: real upstream contribution to the
  inference project everyone knows. Depends on the llama.cpp lab below for
  a working build + bench loop. (via reacher — spec in Zefan-Cai/LastKV)
  **GATED (owner call): do not start until the LastKV maintainers answer
  Zefan-Cai/LastKV#12 — asked whether the spec is open for external
  implementation, in flight internally, and what conformance target applies.
  Bug reports filed alongside: #8 (cli.py export crash), #9 (sm_75 FA
  dispatch), #10 (FP8 needs sm_89+), #11 (fp16-as-FP8 in paged QSA).**
- [ ] **llama.cpp inference lab** — benchmark harness on the Colab T4:
  tok/s vs context length vs KV-cache quantization (`--cache-type-k/v`), for
  2-3 GGUF models. Artifact: `llama-bench` results table + findings. Why:
  quantified intuition for "what fits in 15GB" is the daily bread of inference work.
  - [x] Harness, results table and findings for one model, Qwen3-4B Q4_K_M —
    [lab01](labs/results/lab01-llamacpp.md)
  - [ ] Same matrix on 1-2 more GGUF models
- [ ] **Speculative decoding on commodity GPU** — llama.cpp has it built in
  (`--model-draft`, `llama-speculative`): Qwen3-0.6B draft + Qwen3-4B target
  fits the T4. Measure: acceptance rate vs task type, end-to-end tok/s gain,
  and ngram-draft vs model-draft. Stacks with KV savings — agents-per-GPU =
  KV footprint × decode speed, both multipliers compound. Exact-output
  guarantee makes it the safest speedup that exists.
  - [x] Model-draft acceptance rate and tok/s on code, JSON and prose, 4B and
    14B targets — [lab02](labs/results/lab02-speculative.md)
  - [ ] ngram-draft vs model-draft comparison
- [ ] **Post-train → quantize → serve loop** — Unsloth QLoRA SFT/DPO of a 4B
  model on the T4, export to GGUF, benchmark in llama.cpp vs stock. The full
  local-AI product pipeline on one runtime; also the practical way to produce
  custom draft models for speculative decoding. Paid subscription capacity —
  idle GPU-hours are the real waste.
  - [x] QLoRA SFT of Qwen3-4B, GGUF export, llama.cpp benchmark vs stock —
    [lab03](labs/results/lab03-posttrain.md)
  - [ ] DPO
- [ ] **Many-agents-on-one-GPU** — the headline LastKV demo, replicated at
  consumer scale: max concurrent long-context sessions a T4 can serve before
  SLO breach, with and without shared-KV. Artifact: concurrency curve. Why:
  "N agents per GPU" is literally how inference economics get quoted.

## Tier 2 — business-shaped

- [ ] **Headless GPU job pipeline** — productize what we just built: submit a
  script → it runs on a free-tier Colab T4 → results land back here, zero
  browser. Wrap as a service/CLI others could use. Why: free-GPU arbitrage is
  a real wedge; nobody packages it.
- [ ] **Agent egress firewall (Cilium × agents)** — per-agent workload identity
  with L7 network policy: `POST /v1/tools/x` allowed, everything else dropped,
  per-agent rate limits. Buildable: CiliumNetworkPolicy + small CRD + demo with
  2-3 agents calling real APIs. Why now: agent sandboxing is punted to the OS
  by every framework; whoever owns "identity + egress for agents" owns a category.
  (via shirudo)
- [ ] **Inference-aware mesh routing** — route requests to model replicas by
  KV-cache occupancy / queue depth instead of round-robin, prefix-aware so
  repeated prefixes hit the replica holding the cache. Buildable: Envoy
  ext_proc + vLLM metrics endpoint + load test showing p99 drop. Why now:
  inference is the most expensive workload and its routing layer is still dumb;
  Envoy AI Gateway is early. (via shirudo)
- [ ] **LLM-cluster egress observability** — Hubble/Cilium exporter attributing
  traffic per inference workload + Tetragon policy flagging prompt payloads
  leaving the cluster. Why now: "who is sending what to which model endpoint"
  is an unanswered enterprise question. (via shirudo)
- [ ] **Windows AI workload scheduler** — Task Scheduler orchestration for local
  agent/inference jobs: retries, dependencies, power-state awareness,
  GPU/CPU/memory limits, artifact capture, webhook triggers. Why now: Windows
  workstations are becoming local AI nodes with no production job infra.
  Pain-proven: the sleeping-laptop problem killed hunts all December.
  (via patrik)
- [ ] **Local-inference observability toolkit** — CLI + service that inventories
  CPU/GPU/NPU, benchmarks llama.cpp/Ollama/ONNX/DirectML models, tracks
  thermals/latency, exports Prometheus. Natural extension of the llama.cpp lab.
  Commercial angle: tuning/support product for local AI. (via patrik)
- [ ] **Agent-native Windows ops console** — typed PowerShell control plane with
  permissions, dry-run, audit logs — deterministic primitives instead of
  free-form shell for agents. (via patrik)

## Follow-ups

- [ ] Verify `--high-mem` entitlement on Colab (interrupted probe)
- [x] LastKV: check whether `lastkv retrofit` runs on Turing (Triton/sm_75
  kernel compat) before committing to Tier 1 #1 — see [labs/results/lab04-lastkv.md](labs/results/lab04-lastkv.md) (`hf_retrofit` works in fp16 on T4; `sliding_1c_kernels`/`qwen3_5` blocked by Ampere-only FA, FP8 blocked on `sm_75`)
- [ ] Colab MCP for agy is configured but its OAuth never completed — the
  CLI path (`--auth=adc`) works; revisit MCP only if we want agents driving Colab
- [x] llama.cpp on the T4: settled on the official prebuilt CUDA binaries
  (`b13893`). The source build reached 36% before Colab recycled the VM, so a
  full source build there stays UNVERIFIED
- [ ] Commit the scripts' raw JSON output under `labs/results/raw/` on the next
  run; the lab01-lab04 originals were never committed and were not found locally
- [ ] Public writeup for lab01-lab04 (ranking rule (a) asks for repo + writeup)
- [ ] Scout (via reacher): REA — open-source MCP server giving agents
  Ghidra/IDA/JADX reverse-engineering; Harness² — Google's open-source
  self-improving agent harness; author's repo hub github.com/patchy631
  (90+ agent projects) as a mining list for Tier 3 candidates
