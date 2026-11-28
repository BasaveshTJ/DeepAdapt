# DeepAdapt Experiment

The DeepAdapt experiment tests whether task adaptation can be performed efficiently by preserving pretrained model knowledge and training only a small extension at the deep end.

## Setup

- Base model: `HuggingFaceTB/SmolLM2-135M`
- Dataset: `HuggingFaceTB/smol-smoltalk`
- Subset: `everyday-conversations`
- Frozen base: layers through 30
- Added component: one residual adaptation layer at layer 31
- Confidence threshold: `0.5`
- Learning rate: `2e-4`
- Training epochs: `3`
- Batch size: `8`
- Gradient accumulation: `4`

## Method

The pretrained backbone and language-model head are frozen. DeepAdapt copies the base normalization and language-model head, then adds a residual layer and deep head. Low-confidence tokens are selected for training through the confidence gate.

During greedy inference:

- A confidence of at least `0.5` uses the frozen base prediction at layer 30.
- Lower confidence routes the token through the added layer 31.

## Observations

In the initial tested prompt, the adapted model generally produced more elaborative assistant-like responses than the non-instruct base behavior. The added deep layer changed and specialized response behavior while the frozen backbone retained the core language prior.

This approach is parameter-efficient and provides an interpretable routing signal through confidence-based escalation. Fixed-threshold routing has tradeoffs: it can be sensitive to model calibration and dataset shift, and it should be evaluated across broader prompts and distributions before strong quality or latency claims are made.

## Source scripts

- `src/train/deepadapt.py`
- `src/model/SmolLM2DeepAdaptForCausalLM.py`
- `src/inference/inference_deepadapt.py`
