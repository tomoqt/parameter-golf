# 10L Int5-MLP + BigramHash + Mixed Curvature (Pending Run)

This record bundle is a new attempt built on top of the current Parameter Golf record-fusion lineage, but with the mixed-curvature architecture ported from the Flywheel graph `Mixed-Curvature Transformer Validation`.

Planned architecture changes:
- per-block learnable mixed curvature
- static scalar curvature only, with low-to-high initialization across depth
- hyperbolic residual updates around both attention and MLP paths
- `torch.compile(mode="default", fullgraph=False)` to preserve the record stack while keeping the port speed-oriented

Inherited record stack:
- 10 layers, 512 dim, 8 heads, 4 KV heads
- Int5 MLP + Int6 attention mixed quantization
- BigramHash(10240)
- SmearGate, tied embeddings, U-Net skips
- Muon + AdamW schedule, SWA, warmdown, sliding-window eval

Status:
- code ported
- local syntax + smoke checks passed
- no valid submission JSON yet because the 8x H100 run has not completed
