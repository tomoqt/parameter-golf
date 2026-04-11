# LeakyReLU² + Legal Score-First TTT + Parallel Scheduled Muon

Pending 8xH100 leaderboard-track run on top of the current live record base from `origin/main` (`2026-03-23_LeakyReLU_LegalTTT_ParallelMuon`).

## Change Relative To Current Record

The base stack is unchanged:

- 11 layers, LeakyReLU(0.5)^2 MLP
- BigramHash(1536)
- legal score-first TTT
- Parameter Banking + Parallel Muon

The only optimizer change is replacing fixed Muon orthogonalization with the best scheduled-Muon controller we validated in the scheduled-muon graph:

- entropy-law schedule with power-law mapping (`gamma=2.0`)
- entropy window `[0.66, 0.74]`
- `p_low=0.0`, `p_high=0.2`
- sinusoidal modulation `amp=0.45`, `period=8`
- low-rank SVD entropy proxy every 4 steps
- rank-16, `niter=0`, max 8 sampled bank slices

Implementation details in `train_gpt.py`:

- per-step entropy measurement over Muon bank gradients
- scheduled `power_p` injected into Parallel Muon param groups
- interpolated Newton-Schulz update replacing fixed NS when scheduling is enabled

## Run Status

- Status: pending
- Track: `10min_16mb`
- Hardware target: 8x H100 80GB
- Repo branch: `codex/pg-scheduled-muon-parallel`
- Record dir: `records/track_10min_16mb/2026-04-11_11L_LeakyReLU_LegalTTT_ParallelScheduledMuon`

## Run Command

```bash
NUM_LAYERS=11 BIGRAM_VOCAB_SIZE=1536 XSA_LAST_N=4 \
EMA_ENABLED=1 EMA_DECAY=0.997 SWA_ENABLED=1 SWA_EVERY=50 \
ROPE_DIMS=16 LN_SCALE=1 LATE_QAT=1 LATE_QAT_THRESHOLD=0.15 \
VE_ENABLED=1 VE_DIM=128 VE_LAYERS=9,10 \
TTT_ENABLED=1 TTT_LR=0.002 TTT_EPOCHS=3 TTT_CHUNK_TOKENS=32768 \
TTT_FREEZE_BLOCKS=0 TTT_MOMENTUM=0.9 TTT_BATCH_SEQS=32 TTT_GRAD_CLIP=1.0 \
MUON_WD=0.04 ADAM_WD=0.04 \
MATRIX_LR=0.025 SCALAR_LR=0.025 TIED_EMBED_LR=0.035 \
MUON_MOMENTUM=0.99 MUON_MOMENTUM_WARMUP_START=0.92 \
MUON_MOMENTUM_WARMUP_STEPS=1500 WARMDOWN_ITERS=3500 \
ENABLE_POWER_SCHEDULES=1 \
POWER_P_LOW=0.0 POWER_P_HIGH=0.2 \
POWER_ENTROPY_LOW=0.66 POWER_ENTROPY_HIGH=0.74 \
POWER_ENTROPY_GAMMA=2.0 POWER_ENTROPY_LINEAR_COEFF=1.0 \
POWER_ENTROPY_OSC_AMP=0.45 POWER_ENTROPY_OSC_PERIOD=8 \
POWER_ENTROPY_INTERVAL=4 POWER_ENTROPY_MAX_SLICES=8 \
POWER_ENTROPY_SVD_RANK=16 POWER_ENTROPY_SVD_NITER=0 \
ITERATIONS=9000 MAX_WALLCLOCK_SECONDS=600 EVAL_STRIDE=64 \
SEED=1337 \
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

## Notes

- This bundle is intentionally a pending candidate until the 8xH100 run completes.
- `submission.json` will be updated with measured `val_bpb`, artifact bytes, and timing after the run.
