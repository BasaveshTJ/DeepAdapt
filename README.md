# DeepAdapt

DeepAdapt is a selective adaptation method for decoder-only language models. It preserves a frozen pretrained backbone and adds a trainable residual layer at the deep end. Tokens are routed by confidence:

- Exit at the frozen backbone when confidence is at least `0.5`.
- Route low-confidence tokens through the added DeepAdapt layer.

## Repository layout

- `src/model/SmolLM2DeepAdaptForCausalLM.py` — model implementation.
- `src/train/deepadapt.py` — confidence-gated fine-tuning script.
- `src/inference/inference_deepadapt.py` — greedy generation and routing comparison.
- `docs/experiment.md` — experiment design and observations.

## Model behavior

The model freezes the SmolLM2 parameters, copies the final normalization and language-model head into DeepAdapt-specific modules, and adds one residual layer after the frozen hidden state at layer 30.

At inference, the base output is compared with the adapted output using the frozen base confidence. Only low-confidence tokens are routed through the added deep layer.

## Training

The training script uses `HuggingFaceTB/SmolLM2-135M` and the `everyday-conversations` subset of `HuggingFaceTB/smol-smoltalk`. It trains only the DeepAdapt layer, normalization, and head on low-confidence tokens while preserving the pretrained backbone.

```bash
python src/train/deepadapt.py
python src/inference/inference_deepadapt.py
```
