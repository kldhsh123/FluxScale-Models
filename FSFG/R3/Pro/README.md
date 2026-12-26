# FluxScale Pro R3

Quality-oriented FSFG model from the best EMA checkpoint at step 45,000 (epoch 36).

- [Full ONNX](ONNX/fsfg_pro.onnx) generates an interpolated RGB frame.
- [Motion-only ONNX](ONNX/fsfg_pro_motion.onnx) predicts flow and mask logits.
- [FluxScale bundle](FluxScale/fsfg-pro/) packages `graph.json`, `manifest.json` and `motion.bin` for the FluxScale app.

[Usage and validation](../../../README.md) · [CC BY-NC 4.0](../../../LICENSE)
