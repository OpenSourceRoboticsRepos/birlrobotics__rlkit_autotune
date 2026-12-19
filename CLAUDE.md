# CLAUDE.md

## What this is

Code for "Hyperparameter Auto-tuning in Self-Supervised Robotic Learning" (Huang, Rojas, Zimmer,
Wu, Guan, Weng; RA-L 2021, arXiv 2010.08252). It is a fork of vitchyr/rlkit (RIG / Skew-Fit:
beta-VAE + SAC + HER on 48x48 image observations, multiworld MuJoCo Sawyer envs) that adds an
online auto-tuning rule: every epoch the VAE's test loss (-beta-ELBO, read back from the run's own
`progress.csv`) times a scale `xi` sets the number of exploration steps `Ne`, gradient updates
`Ntheta` (both clipped to [100, 6000]) and the replay buffer size `Nb = max_path_length * xi * -ELBO`
(clipped to [100, 300000]).

## Layout

- `rlkit/core/batch_rl_algorithm.py`: training loop; auto-tuning of `Ne` and `Ntheta` (`use_autotune`,
  `autotune_nogu`, `autotune_expl`, `autotune_xi` in `automatic_policy_schedule` = `other_variant`).
- `rlkit/data_management/obs_dict_replay_buffer.py`: auto-tuning of the replay buffer size (`autotune_r_size`).
- `rlkit/launchers/auto_experiments.py`: `auto_full_experiment` (generate VAE dataset, pre-train VAE,
  then RIG with online VAE fine-tuning).
- `examples/optuna_params/rig_sac_push_opted.py`: Visual Push with the paper's Optuna values
  (Ne=2852, Nb=154375, Ntheta=2799, xi=1.142); launches on EC2 as written.
- The README's `examples/autotune_all/*.py` are not in the repository (neither `master` nor `ros`).
  The `ros` branch has the hardware (Elfin) scripts.
- `rlkit/launchers/config.py` is tracked (doodad template); no private config is needed for local runs.

## Build / run (Docker)

```
docker build --progress=plain -f docker/Dockerfile.demo -t osrr/birlrobotics__rlkit_autotune:demo .
docker run --rm --gpus all osrr/birlrobotics__rlkit_autotune:demo          # ~5 min plumbing demo
docker run -d --gpus all --name osrr_rlkat_auto -v <out>:/out osrr/birlrobotics__rlkit_autotune:demo \
  python /opt/rlkit/docker/rig_push_compare.py --variant autotune --epochs 50 --seed 0 --out /out
docker run --rm -v <out>:/out osrr/birlrobotics__rlkit_autotune:demo python /opt/rlkit/docker/summarize.py /out
```

- `docker/Dockerfile.demo`: Ubuntu 18.04, Python 3.6, MuJoCo 1.50 (public Roboti key), mujoco-py
  1.50.1.68 (OSMesa off-screen rendering), gym 0.10.5, multiworld 12a05bf, torch 1.10.2+cu113.
- `docker/patch_sac.py`: build-time patch of the image copy of `sac.py` (policy update before the
  Q updates) needed with torch >= 1.5.
- `docker/rig_push_compare.py`: local launcher for Visual Push, variants `optuna`, `autotune`,
  `limited_nogu`; `--small` for a quick test; `--vae-epochs` for the VAE pre-training length.
- `docker/summarize.py`: final image/puck/hand distance and chosen hyperparameters per run.
- `docker/run_demo.sh`: default command (both variants, `--small`, 4 epochs, prints `[demo] RESULT`).

The upstream `environment/docker/Dockerfile` is kept untouched; its base image
`nvidia/cuda:9.0-cudnn7-devel-ubuntu16.04` no longer exists and it expects a private `mjkey.txt`.
