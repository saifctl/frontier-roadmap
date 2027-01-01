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
- [ ] **llama.cpp inference lab** — benchmark harness on the Colab T4:
  tok/s vs context length vs KV-cache quantization (`--cache-type-k/v`), for
  2-3 GGUF models. Artifact: `llama-bench` results table + findings. Why:
  quantified intuition for "what fits in 15GB" is the daily bread of inference work.
  (build already in flight on session `train`)
- [ ] **Many-agents-on-one-GPU** — the headline LastKV demo, replicated at
  consumer scale: max concurrent long-context sessions a T4 can serve before
  SLO breach, with and without shared-KV. Artifact: concurrency curve. Why:
  "N agents per GPU" is literally how inference economics get quoted.

## Tier 2 — business-shaped

- [ ] **Headless GPU job pipeline** — productize what we just built: submit a
  script → it runs on a free-tier Colab T4 → results land back here, zero
  browser. Wrap as a service/CLI others could use. Why: free-GPU arbitrage is
  a real wedge; nobody packages it.
- [ ] **(pending shirudo)** eBPF/Cilium × AI-infra project
- [ ] **(pending patrik)** Windows-automation × agents project

## Follow-ups

- [ ] Verify `--high-mem` entitlement on Colab (interrupted probe)
- [ ] LastKV: check whether `lastkv retrofit` runs on Turing (Triton/sm_75
  kernel compat) before committing to Tier 1 #1
- [ ] Colab MCP for agy is configured but its OAuth never completed — the
  CLI path (`--auth=adc`) works; revisit MCP only if we want agents driving Colab
- [ ] llama.cpp source build still compiling on `train` (~16% last check);
  llama-cpp-python cu126 wheel install was interrupted — pick whichever lands
