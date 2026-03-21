# Current Status
- Best val_bpb: 0.5802
- Best config: depth=4, dim=256, num_heads=2, aspect_ratio=64, MATRIX_LR=0.04, EMBEDDING_LR=1.5, UNEMBEDDING_LR=0.016, SCALAR_LR=1.0, WEIGHT_DECAY=0.1, TOTAL_BATCH_SIZE=16384, DEVICE_BATCH_SIZE=8, WARMUP_RATIO=0.04, WARMDOWN_RATIO=0.7, ADAM_BETAS=(0.8, 0.99), Muon_momentum=0.85->0.90, ns_steps=5, beta2=0.95, softcap=15, grad_clip_norm=0.3, 11.5M params, 773 steps
- Experiments completed: 161
- Noise floor: seed variance ~0.007 bpb (exp 86)
- Last improvement: exp 160 (Muon momentum endpoint 0.95->0.90)
- Experiments since last improvement: 1
- Top 3 priorities: Try Muon momentum start 0.80 (lower start with 0.90 endpoint), try Muon momentum endpoint 0.925 (between 0.90 and 0.95), try UNEMBEDDING_LR sweep with current config
