# LeakUnroll

Unrolled group-sparse recovery on a prolate leakage basis for doubly fractional OTFS channel estimation.

| File | Content |
|---|---|
| `otfs.py` | Exact OTFS chain (512 x 64), fractional LTV channel, 3GPP EPA/EVA/ETU profiles (Jakes and specular), training prior |
| `leakage.py` | Per-path delay/Doppler atoms and their prolate basis (Proposition 1) |
| `model.py` | LeakUnroll, all ablation variants, ConvLISTA, ResCNN |
| `baselines.py` | LMMSE, OMP, OG-SBL, NOMP, joint Gauss-Newton refinement, CRB, genie LMMSE, path read-out |
| `estim.py` | Common estimator interface, FISTA, SURE-based selection (LeakUnroll-P) |
| `data.py`, `train.py`, `tune.py` | Data generation, training, FISTA weight |
| `eval.py`, `ber.py`, `theory.py` | Experiments; raw per-channel results go to `results/*.json` |
| `check_props.py` | One-minute numerical check of Propositions 1-4 |
| `tables.py`, `figures.py` | All tables, in-text macros, and figures of the paper |

Trained checkpoints and raw results are included, so `python3 tables.py paper` works without retraining
(`figures.py` needs `python3 data.py` first, for the example maps). Full run: `bash run_all.sh`.
Seeds: training 42 (43 and 44 for the repetitions). Final test draws use the offset `FINAL` in `data.py`; evaluation noise and BER use 2027.
LeakUnroll-S is the variant `plain`. `extra.py` computes the frame PAPR and the in-window basis residual.
