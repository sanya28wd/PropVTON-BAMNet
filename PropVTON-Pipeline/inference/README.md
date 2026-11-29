# Inference integration

Person 2 CatVTON inference.

- `inference/catvton_masked.py::run_pair` — mask selection (M0/M*/auto) + CatVTON + **paste-back**; returns images + provenance. 
- `inference/catvton_loader.py::load_catvton_pipeline` — explicit, reproducible `CatVTONPipeline` from LOCAL checkpoints; no network. 
- `inference/run_experiment.py` — **reliable Experiment A/B/C runner**: pairing, validation, paste-back, resume, failure log, per-pair metadata, artifacts. 
- `inference/paste_back.py` — `output = mask*generated + (1-mask)*person`; CatVTON geometry; RGB; protected byte-identical. 
- `inference/pgs_factory.py` — build frozen ViTPose + PGSObjective + 7 SIPS + ρ. 
- `inference/config_loader.py` — YAML `defaults` merge + validation. 

```bash
python inference/run_experiment.py --experiment A --config configs/experiment_a.yaml \
  --device cpu --precision fp32 --num-inference-steps 50 --num-pairs 4 --output-dir outputs/A --resume
```
Full commands → `docs/REPRODUCIBILITY.md`. Conventions → `docs/BAMNET_INTEGRATION.md`, `docs/PGS.md`, `docs/CATVTON_SETUP.md`.
