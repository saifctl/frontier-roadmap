# frontier-roadmap

Projects aimed at the edge of AI infrastructure — picked to either land a
cutting-edge job or seed a business while the field is still thin.

See [TODO.md](TODO.md) for the ranked project list and follow-ups.

## Infra already in place

- Colab headless env (`colab` CLI + `--auth=adc`, session `train`: T4 15GB,
  torch+cu130) — `colab exec -s train -f script.py` runs local files remotely
- Agent bench on this box: claude (Opus 5.6), devin (SWE-2), agy (Gemini, AI Pro)
- Orca VPS setup in progress for always-on workers
