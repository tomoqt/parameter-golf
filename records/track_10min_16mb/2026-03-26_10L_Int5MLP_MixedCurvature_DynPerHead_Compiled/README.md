# 10L Int5-MLP + BigramHash + Mixed Curvature (Fast Dyn/Per-Head, Pending Run)

This bundle ports the current Flywheel mixed-curvature recommendation onto the Parameter Golf record-fusion stack for a single-file challenge submission.

Mixed-curvature configuration:
- fixed base curvature `c=0.1`
- dynamic curvature predictor enabled
- per-head curvature enabled
- Mobius residual updates around both attention and MLP paths
- logmap/expmap transport around both sublayers
- inline compiled hyperbolic op backend selected with `HYPERBOLIC_OP_BACKEND=compiled`
- no cudagraph fast path; the Flywheel graph marked that path unstable on backward

Integrated speed-oriented changes from the Flywheel graph:
- clamped-curvature fast path wired through all hyperbolic ops
- reduced redundant Mobius recomputation in `expmap` and `logmap`
- reduced repeated per-head reshape/broadcast overhead in the compiled path
- reduced train-loop instrumentation overhead relative to the earlier mixed-curvature ports

Inherited record stack:
- 10 layers, 512 dim, 8 heads, 4 KV heads
- Int5 MLP + Int6 attention mixed quantization target
- BigramHash(10240)
- SmearGate, tied embeddings, U-Net skips
- Muon + AdamW schedule, SWA, warmdown, sliding-window eval

Status:
- code ported into a single self-contained `train_gpt.py`
- awaiting local validation and single-H100 Flywheel run
