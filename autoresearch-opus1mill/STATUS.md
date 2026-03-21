# Final Status — 163 Experiments Complete

## Best Result
- **val_bpb: 0.5757** (experiment 146)
- Improvement from baseline: **0.6315 → 0.5757 (8.8% reduction)**

## Best Configuration
- depth=3, dim=256, 11.5M params
- MLP=6x width (ReluSquared activation)
- WINDOW_PATTERN=SL (alternating sliding/long window)
- No logit softcap
- MATRIX_LR=0.044 (Muon)
- EMBEDDING_LR=0.7 (Adam)
- UNEMBEDDING_LR=0.008 (Adam)
- SCALAR_LR=0.5 (Adam)
- ADAM_BETAS=(0.5, 0.98)
- Muon beta2=0.98, ns_steps=5, momentum rampup 200 steps
- FINAL_LR_FRAC=0.06
- TOTAL_BATCH_SIZE=32768
- WARMDOWN_RATIO=0.65
- WEIGHT_DECAY=0.2 (decaying)
- ~501 training steps in 300s

## Key Discoveries (in order of impact)
1. **Halving batch size** (65K→32K): 0.6233→0.5967 — biggest single improvement, more optimizer steps
2. **MLP 6x width**: 0.5900→0.5858 — shallow model benefits from wider MLP
3. **Reducing depth** (4→3): 0.5966→0.5951 — faster model = more steps
4. **Removing softcap**: 0.5818→0.5806 — less compute + sharper predictions
5. **Lower beta1** (0.8→0.5): Series of improvements from 0.5833→0.5815
6. **Higher beta2** (0.95→0.98): 0.5806→0.5795
7. **Increased warmdown** (0.5→0.65): Series 0.5798→0.5785
8. **Lowered FINAL_LR_FRAC** (0.12→0.06): 0.5798→0.5763
9. **Fine-tuned MATRIX_LR** (0.045→0.044): 0.5763→0.5757
10. **Faster Muon rampup** (300→200 steps): 0.5784→0.5780

## Experiments completed: 163
