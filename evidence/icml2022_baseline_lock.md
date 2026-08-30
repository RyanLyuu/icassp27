# ICML 2022 TTT Baseline Lock

Locked on 2026-08-28 for Stage I engineering validation.

- Paper: Darestani et al., *Test-Time Training Can Close the Natural Distribution Shift Performance Gap in Deep Learning Based Compressed Sensing*, ICML 2022.
- Public code: `https://github.com/MLI-lab/ttt_for_deep_learning_cs`
- Repository commit: `761d82233e38c05645eb97adbd3bfeca8a93889a`
- Checkpoint: `knee_with_self_supervision.pt`
- Checkpoint SHA-256: `0753fa9723e4321fcb99ae961d685929c7fccfe559e9bd450d80901ee366af87`
- Checkpoint payload: `model_state_dict`, 313 entries, 29,452,068 trainable parameters.
- Architecture: 12 cascades, 18 U-Net channels, four pooling levels.
- TTT: all parameters, Adam `1e-4`, maximum 2500 epochs, 5% acquired-pixel self-validation split.
- Early stopping: window 100; after epoch 300, stop when the recent validation-window mean exceeds the preceding-window mean.
- Sensitivity estimation: BART `ecalib -d0 -m1`, followed by the public notebook's norm scaling.
- Local BART: Ubuntu `bart` package `v0.9.00`, executable SHA-256 `0d3f74354d15e869055cfbec0fc3276677271cf6ab2438a8858e43646bfe21a7`.

The ordinary supervised fastMRI VarNet and the former custom 20-step pilot are not valid
formal Stage I baselines. Pilot overrides are accepted only with `--allow-pilot` and must
write to a separate ledger.
