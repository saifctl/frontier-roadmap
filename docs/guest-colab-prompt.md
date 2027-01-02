# Guest prompt — Colab access for frontier-roadmap labs

Give this prompt to the guest (or their agent). It assumes zero context.

---

You have read access to the public repo `github.com/saifctl/frontier-roadmap`. It
contains inference labs (`labs/lab01-04`) that were built and measured on a
Google Colab Tesla T4. You can re-run and extend every lab on your own Colab
runtime. Read this fully before running anything.

## Hard rules — do not interfere with our environment

1. **Use your own Google account.** Authenticate with your own credentials. Do
   not use anyone else's ADC file, OAuth token, or `application_default_credentials.json`.
2. **Never touch a session named `train`** (or any session you did not create).
   Do not `colab kill`, `colab delete`, or exec against it. Sessions are
   per-account anyway, but if you are ever given shared credentials this rule is
   absolute: a killed session loses its VM, downloaded weights, and `/content` state.
3. **Your session name: `guest-lab`** (or anything unique that isn't `train`).
   All commands below use it.
4. **Your disk is `/content` inside your session only.** It is wiped when your
   VM recycles — don't rely on it persisting; push artifacts to your own fork.

## Setup

```bash
# install the CLI (needs Python 3.10+; uv recommended)
uv tool install google-colab-cli        # or: pipx install google-colab-cli

# authenticate — interactive OAuth, use YOUR account
colab auth login

# verify
colab list                              # should show no sessions (or only yours)
colab usage                             # compute units + entitlement rate
```

## Start a runtime

```bash
colab new -s guest-lab --gpu T4        # T4 is what every lab was measured on
```

If T4 is refused, your account tier may differ — check `colab usage`; L4/A100
were not entitled on our tier. Do not retry-loop entitlement probes; they cost
real capacity. `--high-mem` has not been verified on our side either.

## Run code

```bash
# quick checks
colab exec -s guest-lab --python 'import torch; print(torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())'

# run a file
colab exec -s guest-lab -f script.py
```

Two behaviors that will bite you (learned the hard way in lab01/lab04):

- **Client-side exec has a ~30s idle timeout.** For anything long, detach:
  `colab exec -s guest-lab --python 'import subprocess; subprocess.Popen(["python","job.py"], stdout=open("/content/job.log","w"), stderr=subprocess.STDOUT)'`
  then poll `/content/job.log` with short `colab exec` calls.
- **Colab recycles VMs after extended 0% GPU utilization.** Two of our runs
  (a source build at 36%, a post-checkpoint eval) were killed this way. Keep
  the GPU busy or checkpoint aggressively.

## What you can do

- Re-run every lab: `labs/lab01-llamacpp` (llama-bench matrix),
  `labs/lab02-speculative` (draft-model decoding), `labs/lab03-posttrain`
  (Unsloth QLoRA → GGUF), `labs/lab04-lastkv` (LastKV retrofit + distillation).
- Extend: new models, new context depths, new quantization settings.
- Compare your numbers against `labs/results/` — divergences are findings.
- Contribute: fork, branch, PR. You cannot push to `saifctl/frontier-roadmap`.
- Report bugs or surprising results as GitHub issues on your fork or on the
  upstream projects (llama.cpp, LastKV, unsloth) — several upstream bugs were
  already found this way and filed as issues on Zefan-Cai/LastKV.

## What you cannot do

- Push to `saifctl/frontier-roadmap` (read-only).
- Access, stop, or inspect our `train` session or its `/content`.
- Use our ADC credentials or the `colab_adc_login.py` flow described in our
  notes — that script exists for the owner's account only.
