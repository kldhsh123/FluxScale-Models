# FluxScale Models

Official inference weights for FluxScale Frame Generation (FSFG). The models estimate motion between two frames to generate intermediate frames.

## 12 FPS → 48 FPS · FluxScale Base R3

![A train crossing a bridge at 12 FPS on the left and 48 FPS with FluxScale Base R3 on the right](assets/base-r3-12-to-48.gif)

Watch the train windows as they pass the trees. Both panels use the same original 12 FPS animation. The right panel adds three frames per interval using the full Base R3 ONNX model at t = 0.25, 0.50 and 0.75. The GIF averages 48 FPS over a one-second loop. This offline demo illustrates interpolation quality, not real-time throughput.

[View the same scene with FluxScale Lite R3](assets/lite-r3-12-to-48.gif)

## Choose a model

| Model | Intended use | Full ONNX | Motion-only ONNX | FluxScale bundle |
| --- | --- | --- | --- | --- |
| **FluxScale Lite R3** | Lightweight game frame generation | [Lite](FSFG/R3/Lite/ONNX/fsfg_lite.onnx) | [Lite motion](FSFG/R3/Lite/ONNX/fsfg_lite_motion.onnx) | [fsfg-lite](FSFG/R3/Lite/FluxScale/fsfg-lite/) |
| **FluxScale Base R3** | General-purpose frame interpolation | [Base](FSFG/R3/Base/ONNX/fsfg_base.onnx) | [Base motion](FSFG/R3/Base/ONNX/fsfg_base_motion.onnx) | [fsfg-base](FSFG/R3/Base/FluxScale/fsfg-base/) |
| **FluxScale Pro R3** | Quality-oriented frame interpolation | [Pro](FSFG/R3/Pro/ONNX/fsfg_pro.onnx) | [Pro motion](FSFG/R3/Pro/ONNX/fsfg_pro_motion.onnx) | [fsfg-pro](FSFG/R3/Pro/FluxScale/fsfg-pro/) |

This repository contains inference files only.

### FluxScale app

In a compatible [FluxScale](https://github.com/kldhsh123/FluxScale) build, select the FluxScale engine and choose a bundled model. For manual deployment, keep all three files together under `models/fsfg-lite/`, `models/fsfg-base/` or `models/fsfg-pro/`. Pro requires a build that supports the Pro model ID. Use the graph, manifest and binary from the same release.

### ONNX

ONNX (Open Neural Network Exchange) packages the computation graph and weights for use with compatible runtimes such as ONNX Runtime. Use the full model for an interpolated RGB frame. Choose the motion-only model if your renderer handles warping and blending. Both exports use opset 17 and float32 inputs.

| Input | Shape | Values |
| --- | --- | --- |
| `img0`, `img1` | `[N, 3, H, W]` | Consecutive RGB frames in [0, 1], same dimensions |
| `timestep` | `[N]` | Interpolation position between 0 and 1. Use 0.5 for the midpoint. |

For portability, pad both spatial dimensions to multiples of 16 and crop the final image to its original size. The full model returns `pred`. The motion-only model returns `flow_half` and `mask_logit_half` at half resolution.

Install NumPy and ONNX Runtime, then run this example from the repository root to check Lite R3 with synthetic inputs.

```python
import numpy as np
import onnxruntime as ort

model = ort.InferenceSession(
    "FSFG/R3/Lite/ONNX/fsfg_lite.onnx",
    providers=["CPUExecutionProvider"],
)
a = np.random.default_rng(42).random((1, 3, 144, 256), dtype=np.float32)
b = np.roll(a, 8, axis=3)
mid, = model.run(["pred"], {
    "img0": a, "img1": b, "timestep": np.array([0.5], dtype=np.float32)
})
assert mid.shape == a.shape and np.isfinite(mid).all()
```

## Validation

PSNR in dB from the best EMA checkpoints with 360p motion estimation and full-resolution synthesis. Higher values indicate closer pixel agreement with the reference frame. These scores do not measure runtime or frame pacing.

| Model | Training step | Game validation (139 clips) | Adobe240 (200 clips) |
| --- | ---: | ---: | ---: |
| Lite R3 | 20,000 | 24.7784 | 27.0759 |
| Base R3 | 29,988 | 25.0102 | 28.1442 |
| Pro R3 | 45,000 | 25.1347 | 28.4255 |

## Integrity and releases

Run `sha256sum -c SHA256SUMS` from the repository root to verify all inference files. On Windows, compare the output of `Get-FileHash -Algorithm SHA256 <file>` with [SHA256SUMS](SHA256SUMS).

See the [changelog](CHANGELOG.md) for release history.

## License

The FSFG model weights are released by [kldhsh123](https://github.com/kldhsh123) under [Creative Commons Attribution-NonCommercial 4.0 International](LICENSE). You may share and adapt them for noncommercial purposes with attribution. Link to the license and indicate any changes. Commercial use requires separate permission.

### Attribution example

> FluxScale Lite R3 by [kldhsh123](https://github.com/kldhsh123), [FluxScale Models](https://github.com/kldhsh123/FluxScale-Models), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Unmodified.
