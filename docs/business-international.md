# Business analysis: international markets

- **Date:** 2027-01-02
- **Question:** which businesses can one person start within months, from what
  this repo already has, selling to the US, EU, UK and Gulf?
- **Method:** the repo's own lab results, plus desk research on vendor pages,
  terms and press. No customer has been interviewed.
- **Labels:** `[S]` seen only in a search summary or secondary source, not
  checked at the origin. `[A]` our assumption. Unlabelled external facts were
  read on the linked page or repo on the date above.

## Result

1. **Winner: fixed-fee inference audit.** Measure a client's real workload,
   then tell them what to change and what it saves. It needs the least new
   code, and it tests demand before anything is built.
2. **Runner-up: small on-prem LLM deployments** for organisations that cannot
   send data to an API. Larger contracts and a clearer need, but slower sales
   and more liability. The audit is a cheaper way into the same accounts.
3. **Do not start:** reselling Colab GPU time (the terms forbid it),
   KV-compression serving (the model output is not usable), or an
   inference-aware router (free from Red Hat, Google and NVIDIA).

The main weakness is not technical. The repo shows no customer, no reference
and no production deployment. Every plan below tests that first.

## What the assets are worth

| Asset | What it supports | What it does not support |
|---|---|---|
| Colab T4 subscription | Our own experiments and public benchmarks | Any service sold to others. The [Colab terms](https://colab.research.google.com/terms) bar users to "sell, rent, or otherwise provide direct or indirect access to Colab to any third party". The [FAQ](https://research.google.com/colaboratory/faq.html) says resources are not guaranteed |
| Agent orchestration stack | Lower delivery cost for one person | A product. Client code or data sent to model vendors also needs the client's consent |
| [lab01](../labs/results/lab01-llamacpp.md) | Evidence that a common setting can backfire: at 8k depth, q8_0 KV decoded at 32.6 tok/s against 48.3 for fp16 | Claims beyond one model, one GPU, one request at a time |
| [lab02](../labs/results/lab02-speculative.md) | Same: speculative decoding ranged from 1.53× to 0.14× on a 4B target | General claims. One prompt per category, single runs, and the 1.19× case did not improve wall time |
| [lab03](../labs/results/lab03-posttrain.md) | A working QLoRA → GGUF → serve path, 17 minutes end to end | Task-quality claims. 256 public examples, no quality benchmark |
| [lab04](../labs/results/lab04-lastkv.md) | 19.6× smaller KV cache at 8k, measured to the byte | A serving product. Decode was 3.8× slower, and test perplexity was 365 against 21.5 stock |
| Upstream issues [LastKV #8–#12](https://github.com/Zefan-Cai/LastKV/issues) | Proof of careful debugging | Endorsement. All five are open with no replies yet |

Two gaps affect almost every candidate: the repo has **no vLLM results** and
**no concurrency results**. Most paying inference teams will ask about both.

### Why selling tokens from a T4 does not work

Modal lists a T4 at [$0.000150 per second](https://modal.com/pricing), or
$0.54 per hour. At lab03's 58.7 tok/s, one stream yields 0.21M tokens per
hour, or about **$2.56 per million output tokens** before CPU and memory.
Hosted Qwen3-4B is listed at
[$0.03 to $0.24](https://www.getmaxim.ai/bifrost/llm-cost-calculator/model/qwen3-4b.md)
`[S]`. Batching would have to raise throughput 11× to 85× just to match. We
have not measured batching, and hosts batch too.

Self-hosting therefore sells on data control, latency, offline use or a custom
model. It does not sell on token price at this scale.

## Market notes

- **US:** the largest pool of teams with real inference bills `[A]`, and the
  most crowded. Best fit for remote, fixed-scope work.
- **EU:** data control is a real buying reason, and large firms already sell to
  it. The AI Act is a weaker deadline than it was: high-risk duties moved to
  [December 2027 and August 2028](https://www.orrick.com/en/Insights/2026/07/EU-AI-Act-Update-Digital-Omnibus-Finalizes-8-Compliance-Changes)
  `[S]`. Do not sell on AI Act urgency.
- **UK:** treat as the EU offer in English `[A]`. We did no UK-specific
  research.
- **Gulf:** demand for in-country AI is strong, but buyers work through large
  partners. Saudi agencies are restricted from contracting with foreign firms
  that have no regional headquarters. Contracts up to
  [SAR 1 million are reported exempt](https://enterpriseam.com/ksa/2026/02/24/hq-rule-gets-a-pressure-valve-as-saudi-opens-door-to-strategic-exemptions/)
  `[S]`. For one person this is a subcontracting market, not a first market.

## Candidates

Prices and targets for our own offers are all `[A]`.

### 1. Fixed-fee inference audit

- **Wedge.** Why us: our labs show that standard speed-ups can slow a workload
  down, with the numbers published, including the bad ones. Why now: the
  settings multiply faster than small teams can test them.
- **Customer.** Software companies with 10 to 200 staff, no inference
  specialist, and at least $10k per month in API or GPU spend. At 20% savings
  that floor repays a $5k fee in 2.5 months.
- **Money.** First three at $2,500, then $5,000 fixed. Optional $1,500 per
  month to re-measure after model or traffic changes.
- **Have.** Benchmark scripts, a reporting format, and agents to speed up
  analysis.
- **Must build.** vLLM and concurrency benchmarks, using an existing load tool
  such as [GuideLLM](https://developers.redhat.com/articles/2025/06/20/guidellm-evaluate-llm-deployments-real-world-inference);
  a quality check on the client's own task; a contract and data-handling terms;
  rented GPUs for client work.
- **Competition.** ActiveWizards lists an audit at $3,000 to $6,000 with a
  refund if it finds too little
  ([listing](https://www.activewizards.com/services/llm-cost-audit/)) `[S]`.
  Upwork and Fiverr carry many cheaper ones. Langfuse shows cost per call from
  [$29 per month](https://langfuse.com/pricing), and
  [OpenRouter](https://openrouter.ai/pricing) makes switching models easy.
- **What survives.** Not "we cut your bill": that is a commodity. What is left
  is measured evidence on the client's own traffic for self-host, quantise or
  stay-on-API decisions. This edge is thin and depends on published work.
- **First 90 days.**
  - Days 1–30: publish lab01–lab04 as one post. Add one vLLM concurrency lab.
    Hold 15 buyer calls.
  - Days 31–60: sell and deliver two audits at $2,500.
  - Days 61–90: publish one anonymised case, move to $5,000, offer the
    retainer.
- **Kill if** 40 targeted contacts and 15 calls give no paid audit by day 60;
  or the first three audits find a median saving under 15%; or delivery takes
  over 8 working days each.

### 2. Small on-prem LLM deployments

- **Wedge.** Why us: we have run the full tune, quantise and serve path on one
  15 GiB GPU, and a 14B model with a draft in 9.3 GiB at 2k context. Why now:
  useful open models fit on one workstation card.
- **Customer.** EU and UK law firms, clinics, engineering firms and
  manufacturers with 50 to 500 staff and a rule against external APIs.
- **Money.** $3,000 paid feasibility test, $15,000 to $30,000 deployment, $1,000
  per month support. The client buys the hardware.
- **Have.** Model fit and speed data, the serving path, the tuning path.
- **Must build.** Multi-user serving, login and access control, document
  search, backup, updates, monitoring, a support promise, insurance.
- **Competition.** [BearingPoint](https://www.businesswire.com/news/home/20260525934244/en/),
  Deloitte, Reply, Fujitsu and Mistral at the top end `[S]`.
  [Pragma Code](https://www.pragma-code.de/en/blog-on-premise-ai-deployment-dach)
  already targets German-speaking smaller firms `[S]`. Ollama, LM Studio and
  Open WebUI let an internal IT team do a basic version for free.
- **What survives.** Jobs too small for the large firms, where the client's IT
  team will not own the result. Local IT resellers are better as partners than
  as rivals.
- **First 90 days.**
  - Days 1–30: 15 calls in one sector and one country. Approach five IT
    resellers.
  - Days 31–60: build one reference setup; measure 5, 10 and 20 users.
  - Days 61–90: sell one paid feasibility test.
- **Kill if** there is no paid test by day 90; or buyers require
  certifications we cannot hold; or support exceeds two days per month per
  client.

### 3. Agent egress control

- **Wedge.** Why us: we run several agents against real repos daily, so we have
  the problem. Why now: agents hold credentials and can be steered by text they
  read.
- **Customer.** Platform or security leads at companies running coding agents.
- **Money.** Not a new firewall. A $4,000 fixed review: install an existing
  tool, write the policy, try to get data out, report.
- **Have.** A multi-agent test bed. No egress code and no security track record.
- **Must build.** An attack test suite, policy templates, a public write-up.
- **Competition.**
  - [Pipelock](https://pipelab.org/pricing/): Apache-2.0 core, Pro at $49 per
    month. Its repo is 11 months old, with about 1,080 stars and daily commits.
  - [Docker Sandboxes](https://docs.docker.com/sandboxes/security/):
    outbound network policy enforced by a proxy on the host.
  - Cloudflare Outbound Workers, AWS Network Firewall and Solo.io's
    [agentgateway](https://agentgateway.dev/) `[S]`.
  - [Appsecco](https://appsecco.com/mcp-pentesting): MCP server tests from
    $3,500.
- **What survives.** The product does not: the TODO's claim that nobody owns
  this category is out of date. Independent testing and setup across several
  tools may survive.
- **First 90 days.**
  - Days 1–30: run three existing tools against the same attacks; publish.
  - Days 31–60: 15 security-lead calls.
  - Days 61–90: sell two reviews.
- **Kill if** the comparison draws no inbound request in 30 days; or buyers ask
  for security certifications first; or no review sells by day 90.

### 4. Small-model tuning for one narrow task

- **Wedge.** Why us: lab03 works end to end at low cost. Why now: a tuned small
  model can replace a large one on narrow extraction or classification work,
  if the quality is measured.
- **Customer.** Teams with high volume on one fixed task and labelled data.
- **Money.** $6,000 to $10,000 per model, including an evaluation report;
  retraining billed separately.
- **Have.** The training and export path.
- **Must build.** Task evaluation, data cleaning, and one public result where a
  tuned 4B model matches a large API model.
- **Competition.** Together, Fireworks and
  [Nebius](https://nebius.com/services/token-factory/fine-tuning) tune as a
  service. Nebius also [trains custom draft models](https://docs.tokenfactory.nebius.com/post-training/custom-speculator.md)
  `[S]`. Unsloth makes do-it-yourself tuning free.
- **What survives.** Data and evaluation work, not training. Offline delivery as
  a GGUF file is a small plus.
- **First 90 days.**
  - Days 1–30: publish one honest task benchmark.
  - Days 31–60: offer it to audit clients and 20 outside teams.
  - Days 61–90: deliver one paid model.
- **Kill if** the tuned model trails the API model by over 3 points on the task;
  or prompting a cheap hosted model closes the gap; or no client has usable
  labels.

### 5. Local-inference fleet monitoring, including Windows job scheduling

This merges two TODO items because the buyer and the installed agent are the
same.

- **Wedge.** Why us: benchmark scripts and daily use of Windows agents. Why now:
  some companies put AI-capable workstations on desks with no view of their use.
- **Customer.** IT teams with 50 or more such workstations.
- **Money.** Open-source core, $5 to $10 per machine per month.
- **Have.** llama.cpp scripts that run on Linux T4s. Nothing for Windows.
- **Must build.** Almost all of it: Windows service, installer, signing, fleet
  server, NPU and AMD support.
- **Competition.** Microsoft can add this to Intune or Foundry Local. Prometheus
  exporters, Datadog and Grafana cover GPU metrics. Single-machine benchmark
  tools are [already common](https://dev.to/jovan_chan_9500711396d4e6/how-to-find-the-best-local-llm-for-your-hardware-5-benchmark-tools-compared-2026-3og2)
  `[S]`.
- **What survives.** Possibly cross-vendor fleet reporting. We found no clear
  incumbent, which may mean there is no market.
- **First 90 days.**
  - Days 1–30: 15 IT-lead calls and no code.
  - Days 31–60: a single-machine tool, only if five leads describe the problem
    unprompted.
  - Days 61–90: one 20-machine pilot.
- **Kill if** fewer than five of 15 leads raise the problem themselves, or no
  one will pay for the pilot.

### 6. Headless GPU jobs as a service

- **Wedge.** Why us: we already run this way. Why now: agents need GPUs without
  a browser.
- **Customer.** Solo developers and small research teams.
- **Money.** A margin on GPU time, or a paid command-line tool.
- **Have.** Working Colab runs through Google's own tool.
- **Must build.** Billing, isolation, abuse control and a legal GPU supply.
- **Competition.** Google's
  [colab CLI](https://github.com/googlecolab/google-colab-cli) has `colab run`:
  start a VM, run a script, fetch the files, stop the VM. That is the TODO item
  as written. Modal, [Runpod](https://www.runpod.io/pricing), Replicate and Beam
  sell the legal version by the second.
- **What survives.** Nothing at a profit. The resale ban removes the cheap GPU
  supply, and without it we are a small reseller. A free Windows wrapper could
  earn attention, since the CLI supports only Linux and macOS.
- **First 90 days.** None as a business. At most, two days on a free wrapper
  that uses each user's own account.
- **Kill.** Already met. Reopen only with a supplier contract that allows resale
  at a margin above 30%.

### 7. KV-compression serving

- **Wedge.** Why us: we have public T4 measurements of LastKV. Why now: KV memory
  limits how many long sessions fit on one GPU.
- **Customer.** Operators of many long-context agents.
- **Money.** Later: paid kernel work or support. Not hosting.
- **Have.** The 19.6× memory result and a list of blockers.
- **Must build.** Near-stock quality, a fused attention kernel and a
  concurrency result. Any one of these could fail.
- **Competition.** Stock vLLM, SGLang and llama.cpp. Inferact, founded by the
  vLLM creators, raised
  [$150M](https://techcrunch.com/2026/01/22/inference-startup-inferact-lands-150m-to-commercialize-vllm/)
  `[S]`. The LastKV authors are ahead of us on their own method.
- **What survives.** A merged upstream contribution, as a credential for
  candidate 1.
- **First 90 days.** Research only, on idle Colab time: finish the held-out test,
  then measure sessions per GPU. The llama.cpp backend stays gated on
  [LastKV #12](https://github.com/Zefan-Cai/LastKV/issues/12).
- **Kill if** held-out perplexity stays above 1.2× stock after a full tuning run,
  or decode stays below 0.8× stock. Today they are 17× and 0.26×.

### 8. Inference-aware routing

- **Wedge.** Why us: none; the repo has no routing or Kubernetes work. Why now:
  cache-aware routing does save GPU time.
- **Customer.** Platform teams with several replicas of one model.
- **Money.** Support or setup fees.
- **Have.** Nothing beyond the TODO entry.
- **Must build.** A multi-GPU test cluster and a router better than the free
  ones.
- **Competition.** [llm-d](https://developers.redhat.com/articles/2026/06/11/intelligent-inference-scheduling-llm-d-red-hat-ai)
  routes by cached prefix, and
  [GKE](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/about-gke-inference-gateway.md.txt)
  and [NVIDIA Dynamo](https://docs.nvidia.com/dynamo/dev/components/gateway-api-routing)
  offer similar routing `[S]`. The
  [Gateway API Inference Extension](https://github.com/kubernetes-sigs/gateway-api-inference-extension)
  is at v1.6.2 and [Envoy AI Gateway](https://github.com/envoyproxy/ai-gateway)
  at v1.3.0.
- **What survives.** Setup help, sold as part of an audit.
- **First 90 days.** None. Learn llm-d if an audit client needs it.
- **Kill.** Already met as a product. Reopen if two audit clients ask for it.

## Ranking

| Rank | Candidate | First money `[A]` | New code needed | Asset fit | Main risk |
|---:|---|---|---|---|---|
| 1 | Inference audit | 4–8 weeks | Low | High | Crowded, no references |
| 2 | On-prem deployment | 3–6 months | Medium | Medium | Slow sales, support load |
| 3 | Agent egress review | 2–4 months | Low to medium | Low to medium | No security record |
| 4 | Small-model tuning | 2–4 months | Medium | Medium | Cheap hosted models |
| 5 | Fleet monitoring | 6+ months | High | Low | Microsoft, or no demand |
| 6 | KV-compression serving | 12+ months | High | Medium | Quality never recovers |
| 7 | Inference-aware routing | Unlikely | High | None | Free alternatives |
| 8 | Headless GPU service | Blocked | High | None once resale is ruled out | Colab terms |

**Why the audit wins.** It is the only candidate where existing work is most of
the first delivery. It fails fast and cheaply. Each job also shows which later
offer clients want: on-prem, tuning or agent controls. Its limit is clear: two
audits a month at $5,000 is $10,000 before tax and costs. It is a way to earn
and learn, not a company that scales by itself.

**Why on-prem is second.** The need is durable, and hosted token prices do not
remove it. It ranks lower because login, updates and support are unproven here,
and a failed deployment costs far more than a weak report.

**What would change the order.** If calls show that data control comes up more
often than cost, lead with on-prem. If egress reviews draw inbound requests and
audits do not, switch to those.

## Rules for the first 90 days

1. Run one offer at a time. The audit goes first; candidates 2 to 4 get
   questions in the same calls, not separate builds.
2. Use Colab only for our own research and public benchmarks. Run client work on
   the client's hardware or on rented GPUs under a contract.
3. Close the vLLM and concurrency gaps before charging $5,000.
4. Before the first contract, get local advice on company form, tax, liability
   cover and data-processing terms. This document does not cover them.
5. On day 60, apply the kill criteria as written.

## Limits of this analysis

- Desk research only. Demand, our prices and sales times are untested.
- Competitor prices change, and `[S]` items should be checked before being
  quoted to anyone.
- Ollama, LM Studio, Open WebUI, Datadog, Grafana, Intune, Foundry Local,
  Together, Fireworks, Replicate, Beam, SGLang and Unsloth are named from
  general knowledge; their current plans were not reviewed.
- No market-size figure is given, because none found was reliable enough to use.
- The Colab reading is ours, not legal advice.
