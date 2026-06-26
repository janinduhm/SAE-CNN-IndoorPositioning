# SAE-CNN Indoor Positioning (WiFi RSSI Fingerprinting)

A MATLAB implementation of a Stacked-Autoencoder + CNN pipeline for indoor
positioning from WiFi RSSI fingerprints, replicating the **CNNLoc**
architecture [[Song et al., 2019]](#references) and validating it on two
public benchmark datasets: **UJIIndoorLoc** (multi-building, multi-floor)
and **Tampere** (single-building).

## How it works

```mermaid
flowchart LR
    subgraph Offline
        AP[Access Points] --> RSS[RSS Sampling]
        RSS --> Norm1[Normalize]
        Norm1 --> DB["Radio Map\nFingerprint Database"]
    end
    subgraph Online
        Req["RSS fingerprint at\nunknown location"] --> Norm2[Normalize]
        Norm2 --> SAE[Stacked Autoencoder]
        SAE --> CNN["1D-CNN plus Dropout"]
        CNN --> Out["Building, Floor,\nLocation x and y"]
    end
```

![System architecture](docs/system_architecture.png)

WiFi fingerprinting works by recording the RSSI (signal strength) seen
from every nearby access point at many known reference points, building a
"radio map." A new device's RSSI vector is then matched against that map
to estimate its location:

![Fingerprinting concept](docs/fingerprint_concept.png)

This implementation replaces the classical "match algorithm" with a deep
model: a **Stacked Autoencoder (SAE)** compresses the high-dimensional,
sparse RSSI vector into a compact feature representation, which a **1D
CNN** then classifies (building, floor) and regresses (x/y location)
from.

## Pipeline

1. **`loadData.m`** — reads `trainingData.csv` / `validationData.csv`
   (or `testData.csv` for Tampere), splits off train/validation/test sets.
2. **`uniformSampling.m`** — instead of a random train/validation split,
   overlays a spatial grid over the training coordinates and samples
   uniformly per grid cell. This avoids a validation set that's
   accidentally clustered in one area, which would give a misleadingly
   optimistic (or pessimistic) accuracy estimate. Confirmed to matter
   empirically: see [Sampling strategy](#sampling-strategy-uniform-vs-random)
   below.
3. **`norm_X.m`** — normalizes RSSI inputs. Missing/undetected APs are
   encoded as `100` in the raw datasets; these (and `NaN`) are mapped to
   `0`. Detected RSSI values (range roughly -104 to 0 dBm) are rescaled
   with `((RSSI + 95) / 95) ^ e`.
4. **`NormY.m`** — min-max normalizes the regression targets
   (longitude/latitude or x/y) to `[0, 1]`, storing the scale factors
   needed to denormalize predictions back to meters later.
5. **`EncoderDNN.m`** — the model class:
   - SAE pretraining (unsupervised, MSE loss) on the normalized RSSI
     vectors, producing a compressed bottleneck representation.
   - Three CNN heads trained on top of the frozen SAE bottleneck:
     **building** classification, **floor** classification, and
     **location** regression — each with its own dropout + 1D-convolution
     stack.
6. **`main.m`** — orchestrates load → sample → train (`fit`) → evaluate
   (`error`) → report accuracy/error metrics.

## Results

### UJIIndoorLoc (3 buildings, 5 floors each, 520 RSSI features)

![UJIIndoorLoc results](docs/uji_final_results.png)

### Tampere (1 building, 5 floors, 992 RSSI features)

![Tampere results](docs/tampere_final_results.png)

Both results use the same architecture: **SAE(128-64) + CNN(99-22,
66-22, 33-22) + Dropout(0.7)** — identified as the best configuration via
the hyperparameter sweeps below, and consistent with the original
CNNLoc paper's reported accuracy on UJIIndoorLoc.

### SAE depth sweep

CNN architecture held fixed at Conv(99-22, 66-22, 33-22) while varying
the SAE's hidden-layer sizes:

![SAE depth sweep](docs/sae_depth_sweep.png)

A shallow 2-layer SAE(128-64) beats every deeper variant tested,
including 3- and 4-layer SAEs up to 512 neurons wide — more depth here
just risks overfitting the autoencoder without adding useful
compression.

### CNN architecture sweep

SAE held fixed at SAE(256-128-64) while varying the 1D-CNN's filter
sizes:

![CNN architecture sweep](docs/cnn_architecture_sweep.png)

### Dropout rate

| Dropout rate | 0.4 | 0.5 | 0.6 | **0.7** | 0.8 | 0.9 |
|---|---|---|---|---|---|---|
| Floor accuracy | 92.26% | 93.79% | 94.42% | **95.23%** | 94.60% | 76.78% |

Dropout = 0.7 is a clear sweet spot — push it to 0.9 and the network
loses too much capacity during training and accuracy collapses. The
training curves make the *mechanism* visible directly: without dropout,
training accuracy pulls ahead of validation accuracy (overfitting);
with dropout = 0.7, the two track closely together and validation ends
up *higher*:

| Without dropout | With dropout = 0.7 |
|---|---|
| ![Without dropout](docs/training_curve_without_dropout.png) | ![With dropout](docs/training_curve_with_dropout.png) |

### Sampling strategy: uniform vs. random

| Run | 1 | 2 | 3 | 4 | 5 | Average |
|---|---|---|---|---|---|---|
| Uniform sampling | 94.96% | 95.14% | 95.25% | 95.05% | 94.87% | **95.05%** |
| Random sampling | 93.16% | 91.63% | 94.06% | 95.05% | 93.70% | **93.52%** |

Uniform spatial sampling for the validation set consistently outperforms
a random split, and with lower run-to-run variance — confirming the
intuition that a spatially-balanced validation set gives more reliable
accuracy estimates for fingerprint data.

## Repository structure

```
matlab/
  UJIIndoorLoc/   core pipeline scripts, configured for the best result above
  Tampere/        same scripts, configured for the Tampere dataset
models/
  UJIIndoorLoc/   trained SAE + building/floor/location models (best config)
  Tampere/        trained SAE + floor/location models (best config)
docs/             architecture diagrams and result plots used in this README
```

Only the best-performing configuration's code and trained models are
included here. The hyperparameter sweep itself (~37 experiment variants
across SAE depth, CNN architecture, and dropout rate) was run locally
and is summarized in the Results section above rather than included
file-for-file.

## Running it

1. Download the datasets (not included in this repo — see
   [References](#references)) and place `trainingData.csv` /
   `validationData.csv` (UJIIndoorLoc) or `trainingData.csv` /
   `testData.csv` (Tampere) into the corresponding `matlab/<dataset>/`
   folder.
2. Open MATLAB (requires the Deep Learning Toolbox) with that folder on
   the path.
3. Run `main.m`. This trains the SAE + CNN heads from scratch
   (`encode_dnn_model.Train_* = true`) and reports floor/building
   accuracy and positioning error.
4. To evaluate the already-trained models in `models/` instead of
   retraining, load them via `encode_dnn_model.load(...)` (see
   `EncoderDNN.m`) and set the corresponding `Train_*` flags to `false`.

## References

- Song, X., Fan, X., He, X., Xiang, C., Ye, Q., Huang, X., Fang, G., Chen,
  L.L., Qin, J., Wang, Z. (2019). *CNNLoc: Deep-Learning Based Indoor
  Localization with WiFi Fingerprinting.* IEEE SmartWorld/SCALCOM/UIC/ATC/
  CBDCom/IOP/SCI 2019. — the architecture this project replicates.
- Torres-Sospedra, J., Montoliu, R., Martínez-Usó, A., Avariento, J.P.,
  Arnau, T.J., Benedito-Bordonau, M., Huerta, J. (2014). *UJIIndoorLoc: A
  new multi-building and multi-floor database for WLAN fingerprint-based
  indoor localization problems.* IPIN 2014.
  [doi.org/10.1109/IPIN.2014.7275492](https://doi.org/10.1109/IPIN.2014.7275492)
- Lohan, E.S., Torres-Sospedra, J., Leppäkoski, H., Richter, P., Peng, Z.,
  Huerta, J. (2017). *Wi-Fi Crowdsourced Fingerprinting Dataset for
  Indoor Positioning.* Data, 2(4).
  [doi.org/10.3390/data2040032](https://doi.org/10.3390/data2040032)
