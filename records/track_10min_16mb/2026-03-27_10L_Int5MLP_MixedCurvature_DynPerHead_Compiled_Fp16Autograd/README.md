# 10L Int5-MLP + BigramHash + Mixed Curvature (Exact Fast Port, Pending Run)

This bundle ports the current Flywheel mixed-curvature recommendation onto the Parameter Golf record-fusion stack for a single-file challenge submission.

Mixed-curvature configuration:
- fixed base curvature `c=0.1`
- dynamic curvature predictor enabled
- per-head curvature enabled
- Mobius residual updates around both attention and MLP paths
- logmap/expmap transport around both sublayers
- vendored `hyperbolic_ops_compiled.py` + `hyperbolic_ops_autograd.py` from the Flywheel graph
- compiled hyperbolic op backend selected with `HYPERBOLIC_OP_BACKEND=compiled`
- `float16` autocast + GradScaler path selected with `MODEL_DTYPE=float16` while keeping model weights in fp32
- no cudagraph fast path; the Flywheel graph marked that path unstable on backward

Integrated speed-oriented changes from the Flywheel graph:
- exact custom-autograd wrapper path for hyperbolic ops
- compiled forward kernels for Mobius addition, expmap, and logmap
- clamped-curvature fast path wired through all hyperbolic ops
- reduced redundant Mobius recomputation in `expmap` and `logmap`
- reduced repeated per-head reshape/broadcast overhead in the compiled path
- GradScaler-backed `float16` train loop so the graph’s fast dtype is actually usable

Inherited record stack:
- 10 layers, 512 dim, 8 heads, 4 KV heads
- Int5 MLP + Int6 attention mixed quantization target
- BigramHash(10240)
- SmearGate, tied embeddings, U-Net skips
- Muon + AdamW schedule, SWA, warmdown, sliding-window eval

Status:
- code ported into `train_gpt.py` plus vendored hyperbolic helper modules
- `py_compile` passes locally
- local compiled runtime smoke is blocked on the workstation OpenMP toolchain, so the real validation is the Flywheel Linux run
