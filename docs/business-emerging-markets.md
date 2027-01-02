# Emerging-Markets Business Analysis (frontier-roadmap Asset Base)

- **Date:** `2027-01-02`
- **Scope:** Solo-founder businesses launchable within 3–6 months targeting emerging markets (MENA/Africa, South & Southeast Asia, LatAm), built strictly from the verified assets in this repository plus the existing execution stack.
- **Epistemic convention:** Hardware benchmarks, VRAM footprints, training times, and KV-compression ratios come directly from [labs/results/](../labs/results/). External market figures (cloud API pricing, GPU rental rates, electricity tariffs, B2B deal sizes) are marked as **estimates** — indicative 2026–2027 ranges, not measured quotes. Any capability not yet verified end-to-end is flagged explicitly rather than assumed away.

---

## 1. Asset Audit: What Works Today vs. What Is Still R&D

A solo founder cannot build a business on unshipped R&D. Before evaluating markets, the existing asset base splits sharply into **deployable today** and **unverified / constrained**.

| Asset | Current State | Verified Numbers / Evidence | Production Usability Today |
|:---|:---|:---|:---|
| `llama.cpp` inference & KV sizing ([lab01](../labs/results/lab01-llamacpp.md)) | **Verified** | `Qwen3-4B Q4_K_M` (`2.33 GiB`) on T4: `63.65 tok/s` (`c=512`, `f16` KV), `48.25 tok/s` (`8k`, `f16`), `36.22 tok/s` (`8k`, `q4_0` KV — `+11.1%` faster than `q8_0`'s `32.59 tok/s`). | **Ready.** Directly informs hardware sizing on 8–16 GB commodity GPUs. |
| Speculative decoding ([lab02](../labs/results/lab02-speculative.md)) | **Verified** (single runs, 1 prompt/cat) | `0.6B` draft (`461.8 MiB`) + `4B` target: JSON `1.19×` (`n_max=5`) to `1.53×` (`n_max=8`, `90.5 tok/s`), code/prose slow down (`0.78×/0.79×`). `14B Q4_K_M` (`8.38 GiB`) + `0.6B` draft fits 100% on 15 GiB T4 (`9.32 GiB` VRAM): JSON `1.39×` (`15.08 s → 12.85 s`), prose `1.15×`, code `0.92×`. | **Ready for structured JSON / schema outputs** (lossless, exact-output guarantee). Do not enable blindly on free-form code/prose on 4B. |
| QLoRA → GGUF → serve loop ([lab03](../labs/results/lab03-posttrain.md)) | **Verified** | `Qwen3-4B` `r=16` SFT (`60` steps, `256` examples): `1m59s` train (`10.60 GiB` peak VRAM), `17m02s` end-to-end incl. 16-bit merge & `Q4_K_M` export (`2.326 GiB`). Zero serving-speed tax (`56.1–56.9 tok/s` vs `56.8–57.9` stock). | **Ready.** Scales cleanly to 2k–5k client examples (~40–75 min total on T4). |
| LastKV shared-KV retrofit ([lab04](../labs/results/lab04-lastkv.md)) | **R&D only** | `19.56×` real KV compression at 8k on `Qwen3-0.6B` (`896 → 45.82 MiB`), **but** `3.83×` slower decode (`6.65` vs `25.47 tok/s`), unusable quality (Stage 1 `test_ppl 365.3` vs `21.5` stock; Stage 2 `val_ppl 96.8`, test **UNVERIFIED**), `LastKV-Qwen3.5-4B` unpublished, `sm_75` FA & `fp16` paged bugs open (`#8–#12`). | **Not usable in production.** Treat strictly as a forward cost-curve option, never a Day-1 dependency. |
| Paid Colab T4 (`google-colab-cli`, `--auth=adc`) | **Verified** | Headless batch training, evals, and GGUF builds with zero marginal GPU cost (sunk Google AI Pro family subscription). | **Factory only — NOT a production API host.** Colab ToS prohibits commercial multi-tenant API reselling; VMs recycle on idle or max lifetime; no static ingress or SLA. |
| Headless Orca multi-agent stack | **Verified** | Parallel Claude (Opus), Antigravity (Gemini Neon), and Devin workers operating directly on Git repos + headless Colab runs. | **Ready.** Compresses solo-founder engineering, data prep, eval scripting, and QA labor. |
| Public credibility (`saifctl/frontier-roadmap`, `Zefan-Cai/LastKV #8–#12`) | **Live** | Reproducible T4 lab results + upstream kernel/CLI bug reports. | **Ready** as technical proof for CTOs/SIs; irrelevant to non-technical SMEs without localized demos. |

**Key operational rule from this audit:** The sunk Colab T4 is a **zero-marginal-cost model factory** (fine-tuning, distillation, benchmarking, customer PoCs). Production serving must run either on **customer-owned local hardware** (Windows/Linux desktop or on-prem server) or a **rented single-tenant regional GPU VPS** paid by the client or covered by B2B contract margin.

---

## 2. Hard Parts First: Unit Economics, Payments, Trust, and Distribution

Most emerging-markets AI business pitches fail by assuming Western SaaS unit economics and Stripe checkout work unchanged. They do not.

### 2.1 GPU-Hour Economics vs. Hyperscaler APIs (Real Numbers)

A solo founder renting commodity GPUs **cannot beat hyperscaler APIs on raw $/token for generic English traffic**. The arithmetic is unforgiving.

Using measured `Qwen3-4B Q4_K_M` T4 numbers (`56 tok/s` single-stream; `2.33 GiB` weights consuming `~135 GB/s` of the T4's `320 GB/s` GDDR6 bandwidth) and assuming batched continuous serving (`llama-server` parallel slots) reaches an estimated `~180 tok/s` aggregate decode before bandwidth saturation:

| Serving Mode | Fixed Monthly Cost (est.) | Effective Output Capacity @ Realistic Util. | Effective Cost / 1M Output Tokens | Verdict vs. Commodity APIs |
|:---|---:|---:|---:|:---|
| **Mini / Flash-Lite Cloud API** (e.g., Gemini Flash-Lite, 4o-mini, DeepInfra 8B–14B, est.) | `$0` | Elastic | **`$0.20 – $0.60`** (cached input `$0.02–$0.05/1M`) | **Lower cost** for low-volume, non-sensitive, generic English workloads. |
| **Frontier Cloud API** (e.g., Sonnet/GPT-4-class, est., needed when small stock models fail on dialects/domain) | `$0` | Elastic | **`$10.00 – $15.00`** (`$2.50–$5.00/1M` input) | Expensive at scale; `100k` req/mo (1.6k in / 400 out) costs **`~$800–$1,100/mo`**. |
| **Rented 16 GB GPU VPS** (spot T4 / Vast / OVH / Hetzner, est. `$0.17–$0.31/hr`) | `$120 – $220/mo` | `~93M` out tok/mo @ 20% util (`~6M` @ 5% util for 1 SME) | **`$1.94`** (@ 20% util) / **`$30.00`** (@ 5% util) | **Loses to Mini APIs** on raw tokens; **beats Frontier APIs** once volume exceeds `~25k–50k` req/mo or when single-tenant residency is required. |
| **Customer-Owned Local GPU** (existing RTX 3060/4060 12–16 GB, or `$650` box amortized 24 mo + power @ `$0.05–$0.14/kWh`, 12 hr/day) | **`$5 – $12/mo`** power (`$32–$40/mo` w/ hardware amort.) | `~30M–90M` out tok/mo local burst | **`$0.08 – $0.50`** marginal (zero USD FX bill) | **Wins** on recurring cash cost, FX avoidance, offline resilience, and data sovereignty. |

**KV-cache concurrency math on a 15 GiB T4 (`14.56 GiB` usable VRAM):**

- `Qwen3-4B Q4_K_M` (`36L`, `8` KV heads, `head_dim=128`): weights `2.33 GiB` + runtime overhead `~1.0 GiB` → `~11.2 GiB` KV budget.
  - `f16` KV = `36 × 2 × 8 × 128 × 2 B = 144 KiB/tok` → `1.125 GiB` per 8k session → **`~9` concurrent 8k sessions**.
  - `q4_0` KV (Lab 01 verified `36.22 tok/s` at 8k, beating `q8_0`) ≈ `~0.31 GiB` per 8k session → **`~35` concurrent 8k sessions today**.
  - Hypothetical production LastKV (`~20×` effective at 8k) ≈ `~56 MiB` per 8k session → `~200` sessions in VRAM, *only if* future fused kernels remove the `3.83×` decode penalty and distillation closes the perplexity gap.
- `Qwen3-14B Q4_K_M` (`40L`, `8` KV heads, `head_dim=128`): measured `14B + 0.6B draft` at `c=2048` used `9.32 GiB` on T4, leaving `~5.2–6.0 GiB` free (`160 KiB/tok` `f16` = `1.25 GiB` per 8k session → `~4` concurrent `f16` or `~15` `q4_0` 8k sessions). Right-sized for a **single-tenant SME office or branch**, not massive multi-tenant SaaS.

**Where our stack actually has a structural cost/capability edge in emerging markets:**

1. **Dialect & code-switching accuracy + tokenizer tax:** Stock small models underperform on Arabic dialects (Darija, Egyptian, Gulf, Franco-Arab), Roman Urdu, Hinglish, Taglish, Bahasa slang, Swahili/Sheng, and LatAm colloquialisms, forcing buyers onto `$10–$15/1M` frontier APIs while paying `2×–4×` non-English token inflation. A Lab 03 fine-tuned `4B` (`2.33 GiB`) or `14B` (`8.38 GiB`) GGUF replaces a frontier model on a narrow vertical workflow at zero marginal training cost on our sunk T4.
2. **Structured JSON extraction (Lab 02 edge):** JSON schema outputs are our highest measured speculative-decoding gain (`+19%–53%` on 4B, `+39%` on 14B, exact-output guarantee), directly speeding up order/ticket/invoice-to-ERP extraction on cheap cards.
3. **Zero-FX local execution:** In Egypt, Nigeria, Pakistan, Argentina, and parts of Africa/South Asia, recurring USD SaaS billing is operationally painful or blocked by card limits. Shipping a `2.33 GiB` GGUF that runs on a local Windows PC or local-currency VPS eliminates recurring USD token bills.
4. **Data sovereignty & intermittent connectivity:** KSA PDPL / UAE residency expectations, customs/accounting confidentiality, and flaky warehouse/branch internet disqualify US cloud APIs regardless of API price.

### 2.2 Payments, FX, and Billing Reality

| Region | Card / Stripe Reality | Practical Solo-Founder Collection Path | What Breaks |
|:---|:---|:---|:---|
| **GCC (UAE, KSA, Qatar, Kuwait)** | High corporate purchasing power; USD-pegged currencies (`AED`, `SAR`). Stripe available in UAE, bank wires routine. | B2B bank wire / corporate invoice (Wise, Payoneer, UAE/US LLC) at `$2k–$25k` ACV. | Self-serve credit cards for enterprise IT (procurement wants PO + invoice). |
| **North/Sub-Saharan Africa & Pakistan (Egypt, Morocco, Nigeria, Kenya, Pakistan)** | Strict FX controls, low international card limits, Stripe unavailable. Local rails dominate (`Fawry`/`InstaPay`, `M-Pesa`, `Paystack`/`Flutterwave`, `JazzCash`). | B2B milestone invoices via local agency/SI partners, Wise/Payoneer USD accounts (export-earning clients), or annual upfront contracts (`$1.5k+`). | `$15–$49/mo` self-serve SaaS (high involuntary churn + `5%–10%` MoR/FX leakage + card declines). |
| **India & Southeast Asia (India, Indonesia, Philippines, Vietnam)** | High digital-payment adoption (`UPI`, `QRIS`, `GCash`, `VietQR`), very high price sensitivity on pure SaaS tools; Stripe invite-only/restricted in several markets. | B2B annual/quarterly contracts to funded startups, export IT/BPO firms, and regional SIs; Merchant of Record (Paddle/LemonSqueezy) only for `$50+/mo` pro tools. | Low-ARPU consumer/prosumer SaaS competing with free tiers. |
| **LatAm (Brazil, Mexico, Colombia, Argentina)** | `Pix` (Brazil) and local installments dominate; cross-border cards hit `IOF`/FX taxes (Brazil) or currency controls (Argentina). | B2B USD invoicing to agencies/mid-market SaaS (often already hold US LLC/Mercury/Wise) or local SI resale. | Unlocalized USD monthly micro-subscriptions. |

**Design consequence:** Every high-ranking candidate must use **B2B setup fees + quarterly/annual retainers (`$1,500–$5,000+` initial ticket)** rather than `$19/mo` self-serve subscriptions.

### 2.3 Trust and Distribution

- **Cold outbound from an unknown solo founder fails** in emerging-market SMBs. Buyers expect live WhatsApp/call demos, local-language examples, and proof that the system works on *their* messy data.
- **Distribution channels that actually convert:**
  1. **Regional ERP/CRM/WhatsApp System Integrators (SIs):** Odoo, Zoho, Tally, SAP Business One, and WhatsApp Business API agencies already hold trusted billing relationships with 20–200 SMEs each. Offering them a white-label or 25% rev-share AI capability solves both trust and local-currency billing in one step.
  2. **Public open-weight dialect artifacts (GitHub + Hugging Face):** Dropping a genuinely benchmarked Egyptian/Darija/Roman-Urdu/Taglish/Bahasa `Qwen3-4B` JSON-extraction GGUF with a reproducible T4 eval table (exact `frontier-roadmap` style) reaches regional CTOs and SIs organically at `$0` CAC.
  3. **BPO & agency ops leaders:** Direct LinkedIn/WhatsApp outreach backed by a 2-minute screen recording running their own anonymized sample ticket/invoice locally on a single GPU.

### 2.4 Compliance Surface Map (Solo-Founder Filter)

- **Compliance-light (target first):** Single-tenant / on-prem deployments (client retains data custody), WhatsApp commerce/order routing, logistics/freight/wholesale back-office extraction, internal IT/dev QA & code maintenance, regional MSP benchmarking.
- **Compliance traps (avoid on Day 1):** Core banking/credit scoring, clinical diagnosis/EHR custody, multi-tenant PII SaaS storing citizen IDs across borders, government RFPs requiring local entity/ISO-27001/SOC-2 before PoC.

---

## 3. Candidate Businesses (7 Candidates)

### Candidate 1: Dialect & Domain Small-Model Factory (Fine-Tuned Local-Language GGUFs)

- **Wedge (why us, why now):** Lab 03 proved a `17m02s` end-to-end `Qwen3-4B` QLoRA → merge → `Q4_K_M` GGUF (`2.326 GiB`) loop on a single sunk Colab T4 with zero serving-speed penalty (`56–58 tok/s`). Lab 02 proved lossless JSON speculative decoding (`+19%–53%` on 4B, `+39%` on 14B), and Lab 01 proved exact 8k KV sizing (`q4_0` KV = `36.2 tok/s`, `~35` concurrent 8k slots on 15 GiB). Emerging-market WhatsApp commerce, customer support, and BPO workflows run on code-switched dialects (Darija/French, Egyptian/Franco-Arab, Gulf Arabic, Hinglish, Roman Urdu, Taglish, Bahasa slang, LatAm Spanish) where stock small models fail and frontier APIs cost `$800–$2,000+/mo` in USD with data-leakage risk.
- **Target customer:** Regional WhatsApp-commerce agencies, 20–200-seat BPO/support centers, and Odoo/Zoho/CRM system integrators in MENA (UAE, KSA, Egypt, Morocco), South Asia (India, Pakistan), SEA (Indonesia, Philippines), and LatAm (Brazil, Mexico). Pick **one** dialect beachhead first (e.g., Gulf/Egyptian Arabic + Franco-Arab, or Hinglish/Roman Urdu).
- **Monetization model:** Productized B2B package — **`$2,000–$4,000` setup** (dataset curation via Orca agents, QLoRA fine-tune on our sunk T4, eval report, single-tenant `llama-server` Docker/Windows deployment) + **`$400–$800/mo` quarterly retainer** (drift monitoring, monthly re-tune on corrected edge cases, eval regression tests). Client pays own local hardware or `$60–$150/mo` single-tenant regional GPU VPS. Channel partners (SIs/agencies) get 20–25% rev-share and handle local billing.
- **What we already have vs. what must be built:**
  - *Have:* Full Lab 03 Unsloth QLoRA→GGUF→eval pipeline, Lab 01/02 `llama.cpp` serving + JSON spec-decode configs, Orca multi-agent stack for synthetic data cleaning/eval scripting, sunk Colab T4 factory.
  - *Must build:* PII scrubbing & chat-log ingestion pipeline (WhatsApp/Zendesk/Freshdesk JSON exports → SFT/DPO pairs), automated domain eval harness (JSON schema validity + dialect accuracy + hallucination rate), single-command Docker/Windows `llama-server` deployment bundle with OpenAI-compatible endpoint and basic logging. (~2–3 weeks solo.)
- **First-90-days plan:**
  - *Days 1–30:* Pick one beachhead language pair (e.g., Arabic-dialect/Franco-Arab or Hinglish WhatsApp order/ticket extraction). Use Orca agents + Lab 03 on sunk T4 to train and publish 1 open-weight `Qwen3-4B Q4_K_M` benchmark GGUF + public eval report comparing stock 4B, fine-tuned 4B, and frontier API on JSON accuracy & cost. Outreach to 40 regional WhatsApp/CRM agencies and BPO ops heads using the benchmark.
  - *Days 31–60:* Run 3–5 paid or low-cost (`$500–$1,000`) 2-week PoCs on clients' anonymized historical chat logs (500–2,000 tickets). Measure accuracy vs. their current human/API baseline; ship single-tenant `llama-server` container.
  - *Days 61–90:* Convert ≥2 PoCs into full `$2k–$4k` setup + `$400–$800/mo` retainers; sign 2 regional agency/SI resale partners; add Lab 03 DPO pass (already on `TODO.md`) for refusal/tone control.
- **Honest kill criteria:**
  - After 40 targeted agency/BPO conversations + public benchmark release (Day 45): `< 3` buyers willing to share anonymized logs for a PoC → wrong beachhead dialect or workflow.
  - On PoCs: fine-tuned `4B`/`14B` cannot achieve `>= 90%` of frontier-API accuracy on the client's structured task after 2 tuning iterations → task is too open-ended for 4B–14B; narrow to stricter extraction or kill.
  - By Day 90: `< $3,000` collected cash or zero retainer renewals/commitments → kill or pivot into Candidate 2.

---

### Candidate 2: Offline Document-to-ERP Extraction Appliance (Invoices, Waybills, Customs Forms)

- **Wedge (why us, why now):** Freight forwarders, customs brokers, wholesale distributors, and regional accounting firms process thousands of messy bilingual PDFs, WhatsApp invoice photos, and packing lists weekly into Tally, Odoo, Zoho Books, or SAP Business One. Lab 02's strongest verified speedup is structured JSON (`1.53×` on 4B, `1.39×` on 14B, exact-output guarantee); Lab 03 adapts a `4B`/`14B` model to regional tax codes (ZATCA/VAT, GST, NF-e, customs HS descriptions) and vendor quirks; `14B + 0.6B` fits on a single 12–16 GB local Windows GPU (`9.32 GiB` VRAM). Running 100% locally removes financial-data cloud anxiety and USD API billing.
- **Target customer:** Mid-size logistics/customs brokers, import-export wholesalers, and 10–100-person accounting practices in GCC (UAE/KSA), India/Pakistan, Southeast Asia (Indonesia/Vietnam/Malaysia), and LatAm (Mexico/Brazil/Colombia), reached primarily via local Odoo/Tally/SAP-B1 integrators.
- **Monetization model:** **`$2,500–$5,000` one-time appliance + ERP mapping license** + **`$1,500–$2,400/yr` annual maintenance** (new vendor template fine-tunes, tax-format updates). Hardware is customer-supplied (existing Windows RTX 3060/4060 PC or client buys a `$700` local box). SI partner keeps 25–30% margin and bills in local currency.
- **What we already have vs. what must be built:**
  - *Have:* Lab 03 fine-tuning + GGUF export loop, Lab 02 JSON speculative-decoding pipeline, Lab 01 T4/commodity GPU serving benchmarks, Orca agents for ERP schema/connector codegen.
  - *Must build:* **Material gap vs. Candidate 1** — local OCR/VLM ingestion layer that handles skewed phone photos, multi-page tables, and RTL Arabic/bilingual scans (e.g., PaddleOCR / Surya / Qwen2.5-VL 7B GGUF — unverified on our T4 yet), human-in-the-loop review UI (low-confidence field highlighting), and deterministic ERP export connectors (CSV/XML/Odoo API/Tally XML). (~6–8 weeks solo.)
- **First-90-days plan:**
  - *Days 1–30:* Benchmark open-weight local OCR + `Qwen3-4B`/`14B` JSON extraction on 100 real regional invoices/waybills (sourcing samples from 5–10 local freight/accounting contacts). Verify end-to-end accuracy and speed on a single 12–16 GB GPU.
  - *Days 31–60:* Build minimal local Windows/Docker bundle (drop folder / WhatsApp-forward intake → OCR → fine-tuned GGUF with spec-decode → confidence review screen → CSV/Odoo/Tally push). Deploy free/low-fee (`$750`) pilot at 2 logistics or accounting desks.
  - *Days 61–90:* Measure hours saved/week and field-level error rate (`< 2%` human-correction target); convert pilots to `$2.5k+` licenses and pitch 15 Odoo/Tally SIs with recorded ROI proof.
- **Honest kill criteria:**
  - Day 30 benchmark: open-weight local OCR + fine-tuned `4B`/`14B` achieves `< 88%` line-item field accuracy on real scanned/RTL regional invoices (handwriting/stamps break it) → stop before building UI/connectors.
  - Day 60: pilot clerks spend more time fixing extraction errors than typing manually → kill.
  - Day 90: `< 2` paid pilots or zero SI partners willing to demo to their book of business → kill.

---

### Candidate 3: Agent-Powered Engineering & QA Retainer (Orca-Backed Delivery for EM SaaS & Agencies)

- **Wedge (why us, why now):** We already run a working headless multi-agent orchestration stack (Orca workers driving Claude Opus, Gemini Neon, and Devin against real repos) and hold public engineering proof (`saifctl/frontier-roadmap`, upstream bug reports with minimal repros on `Zefan-Cai/LastKV`). Export-oriented dev agencies and growth-stage SaaS teams in UAE/KSA, India, SEA, and LatAm struggle with test-suite debt, flaky CI, legacy upgrades, and slow PR turnaround. Selling *fixed-scope verified engineering deliverables* (automated test backfills, ERP/API integrations, bug triage, inference/AI-feature hardening) converts our orchestration stack into immediate B2B cash with zero GPU hosting risk.
- **Target customer:** Seed–Series B B2B SaaS teams (`10–80` engineers) and export digital agencies in GCC (Dubai/Riyadh), India (Bengaluru), SEA (Singapore/Malaysia/Vietnam), and LatAm (Brazil/Mexico/Colombia) billing in USD/AED/SGD.
- **Monetization model:** **`$2,500–$5,000/mo` monthly engineering/QA retainer** (fixed SLA: e.g., test coverage lift, weekly PR backlog burn-down, CI/eval hardening) or **`$1,500–$3,500` fixed-price 2-week audit/sprint** (repo audit + merged PRs). Collected via Wise/Mercury/wire invoice.
- **What we already have vs. what must be built:**
  - *Have:* Operational Orca multi-agent workflow, proven PR/issue discipline, real AI-infra expertise (differentiates from generic low-cost dev shops).
  - *Must build:* Client repo sandboxing & secrets hygiene checklist, standardized intake/scoping SOP, 2-page offer sheet + 3 concrete deliverable templates (e.g., "AI feature eval + latency audit", "Legacy test-suite backfill", "Local LLM migration"). (~1 week solo.)
- **First-90-days plan:**
  - *Days 1–30:* Offer 2-week fixed-scope `$1,500` sprints (AI-infra/inference hardening or test-suite backfill) to 50 CTOs/agency owners in GCC/India/SEA/LatAm. Close 2 sprints.
  - *Days 31–60:* Deliver merged, verified PRs using Orca workers; log actual founder hours vs. contract revenue (target `>= $150/hr` effective founder rate). Convert 1–2 sprints into `$3k+/mo` retainers.
  - *Days 61–90:* Standardize the most repeated client pain point into a reusable internal product (ideally feeding directly into Candidate 1 or Candidate 4).
- **Honest kill criteria:**
  - Day 30: `< 1` paid sprint closed after 50 targeted CTO/founder outreaches → offer positioning is undifferentiated from cheap offshore agencies.
  - Day 60: effective founder rate falls below `$75/hr` after agent-API costs (`$200–$600/mo`) and QA review time → orchestration leverage is not materializing; stop.
  - Strategic cap: if still 100% bespoke consulting with zero repeatable IP at Day 90, treat strictly as a cashflow bridge, not a scalable company.

---

### Candidate 4: Local-AI Ops & Benchmark Toolkit for Regional MSPs and System Integrators

- **Wedge (why us, why now):** Productizes two `TODO.md` Tier 2 items (**Windows AI workload scheduler** + **Local-inference observability toolkit**) grounded in our measured Lab 01/02 findings (e.g., `q8_0` KV cache actually *degraded* 8k decode speed vs `f16` on Turing; stale CUDA processes silently spilled `Qwen3-14B` to CPU dropping `20.3 → 6.5 tok/s`; sleeping Windows laptops kill long jobs). Regional IT MSPs and local SIs in emerging markets are increasingly asked by SMEs to "install private AI on a Windows workstation or single Linux GPU server" and lack production monitoring, VRAM-spill alerts, power-aware scheduling, and hardware-sizing benchmarks.
- **Target customer:** Regional IT MSPs (`5–50` technicians), local SIs deploying `llama.cpp`/Ollama on client hardware across MENA/India/SEA/LatAm, plus university AI labs running heterogeneous Windows/Linux commodity GPUs.
- **Monetization model:** Open-core CLI (Apache-2.0, drives GitHub adoption and trust) + paid **MSP/Team license (`$149–$299/mo` for multi-node fleet telemetry, Windows Task Scheduler job orchestration, VRAM/thermal alerting, and client SLA reports)** + optional **`$1,000–$2,000` hardware-sizing & tuning engagements**.
- **What we already have vs. what must be built:**
  - *Have:* Lab 01/02 benchmark scripts (`llama-bench`/`llama-cli` matrices), concrete failure-mode knowledge (VRAM spill detection, KV quant regressions, prebuilt binary bootstrap).
  - *Must build:* Cross-platform agent binary (Windows PowerShell/Task Scheduler + Linux systemd), Prometheus/SQLite metrics collector (`nvidia-smi` + `llama-server` `/metrics`), lightweight fleet dashboard, auto-sizing recommender ("given GPU X and N concurrent users, use quant Y + KV Z"), licensing/billing wrapper. (~6–10 weeks solo.)
- **First-90-days plan:**
  - *Days 1–30:* Ship open-source CLI (`bench` + `doctor` command that detects VRAM spills, KV-quant regressions, and predicts max concurrent sessions on any RTX/T4 card). Publish with Lab 01/02 data on GitHub/Reddit/regional dev forums.
  - *Days 31–60:* Interview 20 users who run `doctor` on client/office machines; validate whether Windows job scheduling or fleet health alerting is an actual paid pain point.
  - *Days 61–90:* Pre-sell annual MSP license (`$990/yr`) to 5 SIs before building the full multi-node dashboard.
- **Honest kill criteria:**
  - Day 45: `< 200` real CLI runs / `< 10` engaged MSP/SI user interviews → problem is niche or solved well enough by ad-hoc scripts.
  - Day 90: `< 3` MSPs/SIs willing to prepay `$500+` for fleet/scheduler features → strong open-source resume artifact, weak emerging-market business (pure ops tools suffer severe WTP compression in EM).

---

### Candidate 5: BYO-GPU Fine-Tuning & Eval Pipeline (Productized Lab 03 + Headless Runner)

- **Wedge (why us, why now):** Productizes `TODO.md`'s **Headless GPU job pipeline** + Lab 03 (`Unsloth QLoRA → GGUF → llama.cpp eval`). Thousands of developers, students, and small startups in Africa, South Asia, SEA, and LatAm have Google Colab free/Pro accounts or a single local RTX card, no international corporate credit card for Modal/Anyscale/AWS, and lose days to broken `torch`/`CUDA`/`unsloth`/`llama.cpp` builds. We already solved headless `--auth=adc` Colab execution, preserving preinstalled `torch+cu130`, detached process survival across RPC timeouts, and prebuilt GGUF conversion.
- **Target customer:** Indie AI developers, university labs, hackathon teams, and pre-seed startups in India, Nigeria, Kenya, Egypt, Indonesia, Vietnam, and LatAm.
- **Monetization model:** **Critical constraint:** reselling our *own* Colab Pro GPU hours violates Google Colab ToS and collapses under concurrency. Therefore this MUST be **BYO-GPU** (user brings their own Colab account or local GPU) charging **`$19–$39/mo` SaaS** for managed templates, dataset/eval tracking, and checkpoint recovery — OR **university/bootcamp site licenses (`$500–$1,500/semester`)**.
- **What we already have vs. what must be built:**
  - *Have:* Working headless `google-colab-cli` patterns and Lab 03/04 scripts.
  - *Must build:* Resilient job runner handling Colab VM recycling/checkpoint resume automatically, web/CLI auth & local-payment checkout (Paddle/Paystack/UPI/Pix), multi-recipe library (SFT, DPO, GGUF quant matrix, eval reports), user support for constantly shifting Colab base images. (~6–8 weeks + high ongoing maintenance.)
- **First-90-days plan:**
  - *Days 1–30:* Package Lab 03 into a single pip-installable CLI (`ft-run --colab --dataset data.jsonl --out model.gguf`) with automatic Drive/HF checkpoint sync against VM recycling.
  - *Days 31–60:* Launch to regional AI communities (Deep Learning Indaba, Zindi, Indian/SEA/LatAm HF/Discord groups) with a `$29/mo` Pro tier (eval dashboard + DPO + multi-run sweeps) and `$500` university lab pilot.
  - *Days 61–90:* Track conversion from free CLI to paid tier and support hours per paying user.
- **Honest kill criteria:**
  - Google changes `google-colab-cli` auth/ToS or breaks headless execution → instant platform kill risk (single-vendor dependency).
  - Day 60: free-to-paid conversion `< 2%` or payment failure rate `> 30%` on EM cards → low-ARPU EM developer-tool trap; kill immediately.
  - Day 90: `< $1,500 MRR` or `> 10 hrs/wk` spent debugging upstream Colab/Unsloth breakage → kill.

---

### Candidate 6: Many-Agents-on-One-GPU Multi-Tenant Bot Hosting (Quantized-KV Today, LastKV Tomorrow)

- **Wedge (why us, why now):** Targets the `TODO.md` **Many-agents-on-one-GPU** thesis: hosting 30–150 concurrent long-context WhatsApp/Telegram SMB bots on a single cheap GPU using `q4_0` KV (`~35` 8k sessions on 15 GiB today) and eventually LastKV (`~19.6×` KV compression verified on 0.6B). In Brazil, Indonesia, India, Nigeria, and Egypt, WhatsApp bot agencies run dozens of SMB catalogs with 4k–8k system prompts.
- **Target customer:** Multi-client WhatsApp/Telegram automation agencies and SMB chatbot SaaS platforms in Brazil, Indonesia, India, Egypt, and Nigeria.
- **Monetization model:** Per-bot monthly hosting (`$15–$40/bot/mo`) or dedicated-slice agency plans (`$250–$600/mo` for up to 25 bots with fixed latency SLO).
- **What we already have vs. what must be built:**
  - *Have:* Lab 01 `q4_0` KV measurements (`36.2 tok/s` at 8k), Lab 04 `19.56×` KV-compression proof on `0.6B`.
  - *Must build:* **Large unverified gap** — production multi-tenant `llama-server`/vLLM router with prefix caching, 24/7 HA/failover, WhatsApp Business API webhook glue, per-tenant isolation/billing, AND waiting on (or building) fused LastKV kernels + full distillation so LastKV actually works without `365.3` PPL and `3.83×` decode slowdown. (~4–6+ months, high ops burden.)
- **Why the economics do not work today (honest check):**
  - Hyperscaler **prompt caching** already discounts repeated 4k–8k catalog system prompts by `50%–90%` (`~$0.02–$0.05/1M` cached input tokens on Gemini Flash-Lite / DeepSeek / OpenAI mini). A typical SMB WhatsApp bot doing 3,000 messages/mo costs **`<$1.50/mo`** on a cached mini API!
  - Renting two redundant 16 GB GPUs for 24/7 SLA (`~$350/mo` + DevOps/monitoring) requires `>250` active bots just to break even against cached API COGS, while exposing a solo founder to 24/7 pager duty and Meta WhatsApp compliance.
- **First-90-days plan (only if pursued as R&D validation, not launch):**
  - *Days 1–30:* Run the `TODO.md` **Many-agents-on-one-GPU** concurrency benchmark on a rented T4/L4 (`llama-server` parallel slots, `q4_0` KV, 8k prompts) to measure real p95 TTFT and decode tok/s at 10/20/35 concurrent sessions.
  - *Days 31–60:* Price the measured capacity against cached Gemini Flash-Lite / DeepSeek API bills from 5 real WhatsApp bot agencies.
  - *Days 61–90:* Proceed **only** if agencies have a hard non-price constraint (data residency or fine-tuned dialect model unavailable on APIs) — which collapses straight back into Candidate 1.
- **Honest kill criteria:**
  - If agency API spend per bot is `< $10/mo` with prompt caching → zero economic wedge for generic multi-tenant hosting; kill before writing router code.
  - Until LastKV publishes usable 4B checkpoints AND fused `fp16`/llama.cpp kernels eliminate the `3.83×` decode penalty (`Zefan-Cai/LastKV#11/#12`), do **not** price a business on `20×` KV compression.

---

### Candidate 7: Sovereign "Private AI Box" + Agent Egress Guardrails (GCC & Regulated Mid-Market)

- **Wedge (why us, why now):** Combines Lab 01/02/03 local `14B` serving (`Qwen3-14B Q4_K_M` + `0.6B` draft fits in `9.32 GiB` on a single 15–16 GB GPU; zero external network calls) with `TODO.md`'s **Agent egress firewall** & **LLM-cluster egress observability** (L7 allowlist + immutable audit trail proving zero prompts or documents leave the corporate LAN/VPC). Mid-market enterprises in Saudi Arabia (KSA PDPL / NCA) and UAE (PDPL / DIFC / ADGM), plus regional law/real-estate/industrial groups in Singapore, Malaysia, and Brazil, want internal Arabic/English contract & policy search and controlled agent workflows without sending data to US endpoints.
- **Target customer:** 50–500-employee private enterprises (real-estate developers, construction/EPC groups, family offices, regional law/advisory firms, healthcare admin) in UAE and Saudi Arabia first (USD-pegged currencies, strong B2B wire culture, urgent sovereign-AI mandate).
- **Monetization model:** High-ticket B2B deployment — **`$10,000–$25,000` setup & hardening** (on-prem GPU appliance setup or local-region VPC install, Arabic/English domain fine-tune, L7 egress policy + audit log dashboard) + **`$1,200–$2,500/mo` support & model-update SLA**.
- **What we already have vs. what must be built:**
  - *Have:* Local `4B`/`14B` GGUF serving + fine-tuning stack, `TODO.md` Cilium/Envoy/egress architecture direction, credible GitHub technical portfolio.
  - *Must build:* Production L7 egress proxy/firewall (Envoy or Cilium policy + prompt-redaction/audit log exporter), SSO/RBAC document-access layer (critical so junior staff cannot query HR/board docs via RAG), formal security documentation, and local GCC partner/intro channel. (~3–4 months build + 3–9 month enterprise sales cycle.)
- **First-90-days plan:**
  - *Days 1–30:* Build a reproducible open-source reference repo for the **Agent Egress Firewall** (`TODO.md` Tier 2 #2: L7 allowlist + audit log proving zero outbound prompt leakage with local `Qwen3-14B`).
  - *Days 31–60:* Partner with 3–5 boutique Dubai/Riyadh IT consultancies or cybersecurity integrators who already hold vendor registration with local mid-market firms (skipping solo cold procurement).
  - *Days 61–90:* Scope 1 paid architecture PoC (`$5k–$10k`) delivered through a local partner.
- **Honest kill criteria:**
  - Day 60: zero warm intros or partner LOIs with GCC integrators → solo founder without local presence/wasta will burn 6+ months in procurement limbo; defer to Phase 2.
  - Security/compliance requirements demand ISO-27001, local entity incorporation, or `> $50k` liability insurance before PoC → out of solo-founder scope; kill or remain subcontractor to a local SI.

---

## 4. Comparative Ranking

Scoring each candidate `1` (weak/high friction) to `5` (strong/low friction) for a **solo founder launching within 3–6 months** from this exact asset base:

| Rank | Candidate | Asset Reuse Today | Time to First `$1k` | Econ Edge vs. APIs | EM Payments & Dist. | Compliance Lightness | Solo Ops Load | **Weighted Fit** |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **#1** | **1. Dialect & Domain Small-Model Factory** | **5** | **4** | **5** | **4** | **5** | **4** | **Winner** |
| **#2** | **2. Offline Document-to-ERP Appliance** | **4** | **3** | **5** | **4** | **4** | **3** | **Runner-Up** |
| **#3** | **3. Agent-Powered Eng & QA Retainer** | **3** (Orca only) | **5** | **4** (labor, not tokens) | **5** | **5** | **3** | **Cashflow Bridge** |
| **#4** | **7. Sovereign Private AI Box + Egress Guardrails** | **3** | **1** | **5** | **4** (GCC wire) | **2** | **3** | **Phase 2 Expansion** |
| **#5** | **4. Local-AI Ops & Benchmark Toolkit (MSPs)** | **4** | **2** | **3** | **2** | **5** | **4** | **Open-Source Wedge** |
| **#6** | **5. BYO-GPU Fine-Tuning & Eval Pipeline** | **4** | **3** | **2** | **1** | **5** | **2** | **Reject (ARPU/ToS)** |
| **#7** | **6. Multi-Tenant Cheap-GPU Bot Hosting (LastKV)** | **2** (LastKV unready) | **1** | **1** (cached APIs win) | **2** | **3** | **1** | **Reject Today** |

### Why #1 Wins: Dialect & Domain Small-Model Factory

1. **Maximum leverage on verified Day-1 assets:** It uses Lab 03 (`17 min` QLoRA→GGUF→serve on our sunk Colab T4) as the literal production factory, Lab 02 (lossless JSON spec-decode) for structured CRM/order outputs, Lab 01 (`q4_0` KV sizing) for cheap client-side deployment, and Orca agents for data cleaning and eval harnesses — with **zero dependency on LastKV becoming production-ready**.
2. **Defensible edge where hyperscalers are weak:** Mini APIs crush self-hosted GPUs on generic English chat, but emerging-market dialect/code-switched workflows (Arabic dialects + Franco-Arab, Hinglish, Roman Urdu, Taglish, Bahasa slang) force buyers onto expensive frontier APIs or manual labor. Fine-tuning a `2.33 GiB` `4B` GGUF closes that gap on narrow schemas and eliminates ongoing USD token exposure.
3. **Solves EM payments, trust, and compliance in one move:** Shipping a single-tenant GGUF container to a regional WhatsApp agency, BPO, or Odoo/Zoho SI means B2B setup + quarterly retainer invoicing (`$2k–$4k` + `$400–$800/mo`), zero multi-tenant PII custody, and zero reliance on `$19/mo` consumer credit cards.
4. **Optionality into #2 and #7:** Every 3–5 client engagements in the same vertical expose repeatable templates (turning into Candidate 2's appliance) and earn GCC/regional case studies (unlocking Candidate 7's higher-ACV sovereign deals).

### Why #2 Is Runner-Up: Offline Document-to-ERP Extraction Appliance

1. **Hardest ROI story and best fit for Lab 02:** Invoice/waybill/customs data entry is a measurable headcount cost, and structured JSON extraction is where Lab 02 measured its clearest speedups (`1.39×` on 14B, `1.53×` on 4B). Local Windows GPU execution directly answers accounting/customs privacy objections.
2. **Why it loses #1 to Candidate 1:** Unverified technical dependencies. Real regional documents involve skewed WhatsApp photos, stamps, multi-page tables, and RTL Arabic/bilingual scans. We have **zero** OCR/VLM benchmarks or ERP connectors (Tally/Odoo/SAP-B1) built yet — adding 6–8 weeks of engineering risk before revenue. Candidate 1 ships on clean text/chat exports in 2–3 weeks.

### Note on #3 (Cashflow Bridge) and Rejected Candidates (#5, #6)

- **If cash is needed in `< 30` days:** Run **Candidate 3** (1–2 fixed-scope `$1,500–$3,000` Orca-backed AI-infra/QA sprints for GCC/SEA/LatAm SaaS teams) to fund living costs while executing Candidate 1's Days 1–30 dialect benchmark. Do not let consulting expand past 20 hrs/wk.
- **Why Candidate 5 (Headless Colab Runner) is rejected despite being on [TODO.md](../TODO.md):** Reselling Colab compute violates ToS; BYO-Colab SaaS suffers single-vendor fragility (Google can break CLI auth anytime), high EM `$19/mo` card/payment churn, and constant maintenance against shifting Colab base images. Keep headless Colab as an *internal cost advantage*, not a fragile `$19/mo` SaaS.
- **Why Candidate 6 (Many-Agents-on-One-GPU Hosting) is rejected today:** Prompt-cached mini APIs already price SMB WhatsApp bots below `$1.50/mo` in token COGS, while our own Lab 04 data shows LastKV is `3.83×` slower in eager decode with `365.3` test PPL. Revisit only if upstream ships usable 4B checkpoints + fused `fp16`/`llama.cpp` kernels AND a client segment has a strict non-price residency constraint.

---

## 5. Recommended Solo-Founder Execution Sequence (First 90 Days)

A solo founder cannot pursue multiple businesses in parallel. Execute **Candidate 1** sequentially, using the repo's build-in-public discipline as the acquisition engine:

1. **Weeks 1–2 — Pick one beachhead & build the public proof artifact:**
   - Choose **one** dialect + structured workflow with strong agency density (recommended: **Gulf/Egyptian Arabic + Franco-Arab WhatsApp order/ticket → JSON extraction**, because GCC agencies pay in USD-pegged AED/SAR via wire while Egyptian/Levantine ops teams have high BPO volume; alternative: **Hinglish/Roman Urdu** or **Bahasa Indonesia**).
   - Build a 500-example evaluation set (real public/synthetic code-switched chats with messy prices, addresses, SKUs, cancellations) using Orca agents.
   - Run the Lab 03 T4 loop (`Qwen3-4B Q4_K_M`) + Lab 02 JSON spec-decode benchmark. Publish the model weights + honest lab table (stock 4B vs. fine-tuned 4B vs. frontier API: JSON schema pass rate, field F1, tok/s on 12–16 GB GPU, monthly cost at 50k/200k messages).
2. **Weeks 3–6 — Channel outreach & 3 paid PoCs:**
   - Send the public benchmark + a 90-second local-GPU video demo to 40 WhatsApp-commerce agencies, BPO ops managers, and Odoo/Zoho integrators in the beachhead region.
   - Offer a fixed **`$750–$1,000` 2-week PoC**: client exports 1,000 anonymized tickets/orders → we return a fine-tuned `2.33 GiB` GGUF + eval scorecard + Docker `llama-server` container running on their own machine or a `$70/mo` single-tenant VPS.
3. **Weeks 7–12 — Convert retainers & harden the repeatable kit:**
   - Convert `>= 2` PoCs into **`$2,500–$4,000` deployment + `$500–$800/mo` quarterly re-tune retainers**.
   - Formalize 2 regional SI/agency resale agreements (25% rev-share, partner handles local-currency invoicing).
   - Only after `>= $3,000` collected cash: add DPO (`TODO.md` Lab 03 follow-up) for tone/refusal control, and evaluate whether client demand pulls toward **Candidate 2** (adding OCR/VLM for invoice/waybill attachments sent over WhatsApp) or **Candidate 7** (GCC sovereign egress guardrails).
