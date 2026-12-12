# Model Weights & Reference Checkpoints

## Zero-Parameter Core vs. Per-Series Neural Branch

- **`TP-POT` (`tppot/calibration.py`)** and **`PrismAD` (`tppot/detectors.py`)** have **0 trainable parameters** and require **no pretrained weights**. All parameters are closed-form quantiles and signal-processing statistics estimated causally on each stream's normal prefix `X[:T_tr]`.
- **`NeuroPrism`** adds a lightweight `ChannelMAEV2` neural branch (`99,986`–`101,970` trainable parameters for `C_eff <= 32` effective channels after optional SVD compression). Unlike foundation-model detectors, `ChannelMAEV2` is **trained from scratch per series** on that stream's own prefix `X[:T_tr]` (zero external pretraining data).

## Included Reference Checkpoints

To let users inspect exact parameter counts, tensor shapes, and deterministic serialization without running a full benchmark first, we include three verified `ChannelMAEV2` checkpoints trained with `seed=2024` on deterministic synthetic streams:

| File | Effective Channels (`C_eff`) | Trainable Params | Size | Purpose |
|---|---:|---:|---:|---|
| `channelmae_c1_univariate_s2024.pt` | 1 | `99,986` | ~404 KB | Univariate (`TSB-AD-U` / single-sensor) reference shape |
| `channelmae_c6_multiphysics_s2024.pt` | 6 | `100,306` | ~406 KB | Medium multivariate coupled-sensor reference shape |
| `channelmae_c32_svd_s2024.pt` | 32 | `101,970` | ~412 KB | Max SVD-capped multivariate (`C_eff = 32`) reference shape |

## Integrity & Reload Verification

```bash
# Verify SHA-256 checksums
shasum -a 256 -c checkpoints/SHA256SUMS.txt

# Load and run a forward pass in Python
python3 -c '
import torch
from tppot._core.methods_v4 import ChannelMAEV2
ckpt = torch.load("checkpoints/channelmae_c6_multiphysics_s2024.pt", map_location="cpu", weights_only=True)
model = ChannelMAEV2(num_channels=ckpt["num_channels"])
model.load_state_dict(ckpt["state_dict"])
model.eval()
print("Loaded:", ckpt["architecture"], "params=", ckpt["trainable_params"])
'
```
