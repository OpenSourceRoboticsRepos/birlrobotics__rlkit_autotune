---
venue: RAL
year: 2021
repo: birlrobotics__rlkit_autotune
url: https://github.com/birlrobotics/rlkit_autotune
commit: bbae34c
paper: Hyperparameter Auto-tuning in Self-Supervised Robotic Learning
languages: Python
ros: none
upstream_docker: "environment/docker/Dockerfile broken (base image nvidia/cuda:9.0-cudnn7-devel-ubuntu16.04 removed from Docker Hub; needs a private mjkey.txt; torch 0.4.1 cp35)"
replication_files: CLAUDE.md, docker/Dockerfile.demo, docker/run_demo.sh, docker/rig_push_compare.py, docker/summarize.py, docker/patch_sac.py
base_image: ubuntu:18.04
gpu_required: optional
data: none (simulation; MuJoCo 1.50 + public Roboti key and vitchyr/multiworld 12a05bf fetched at build)
demo: "RIG (beta-VAE + SAC + HER) on multiworld Visual Push with fixed Optuna hyperparameters and with ELBO auto-tuning, shrunk sizes, 4 epochs each; checks metrics and that auto-tuning changes Ne/Ntheta online"
run_command: "docker build -f docker/Dockerfile.demo -t osrr/birlrobotics__rlkit_autotune:demo . && docker run --rm --gpus all osrr/birlrobotics__rlkit_autotune:demo  (training: ... python /opt/rlkit/docker/rig_push_compare.py --variant optuna|autotune --epochs 50 --out /out)"
result: partial
result_detail: "Visual Push, 50 epochs, 1 seed per variant: auto-tune (xi=1.142) final image distance 9.24 (mean of epochs 45-49) vs fixed Optuna values 9.95, using 10.4k vs 140k gradient updates and 10.5k vs 142.6k exploration steps (13x fewer); but neither learned much (initial ~10.1; paper ~6.8 for both), the released VAE collapses in pre-training (KL 7.7e-6, -ELBO 0.0066) so auto-tuning sat at its floor Ne=Ntheta=100 (paper ~1000); pre-set criterion FAIL"
fixes: "README's examples/autotune_all scripts are missing (wrote docker/rig_push_compare.py from examples/optuna_params/rig_sac_push_opted.py with the autotune flags); torch 1.10.2+cu113 instead of 1.1 (sm_86); SAC policy update moved before Q updates for torch>=1.5 (build-time patch); boto3 missing; git safe.directory for non-root user; OSMesa off-screen rendering"
image_size: 5.6 GB
build_minutes: 15
work_minutes: 190
date: "2026-12-19"
---

## Summary

The paper proposes auto-tuning three RIG hyperparameters (exploration steps Ne, gradient updates Ntheta,
replay-buffer size Nb) every epoch from the VAE's negative beta-ELBO times one scale factor xi, and claims
(Sec. IV-B, Fig. 4) that on Visual Push it reaches the same image distance as RIG with Optuna-tuned fixed
values (Ne=2852, Nb=154375, Ntheta=2799) while using about a third of the steps (paper: 50.5k vs 140k
gradient updates, 45.6k vs 142.6k exploration steps over 50 epochs; final image distance about 6.7-6.8 for both).

The environment, the RIG pipeline and the auto-tuning code run in Docker on the RTX 3080 Laptop. The
README's simulated-experiment scripts (`examples/autotune_all/...`) are not in the repository, so the
paper's Visual Push variant was rebuilt from `examples/optuna_params/rig_sac_push_opted.py` with the
`use_autotune`/`autotune_nogu`/`autotune_expl`/`autotune_r_size` flags of `rlkit/core/batch_rl_algorithm.py`.

Outcome: with the released VAE settings the VAE collapses in pre-training (KL ~1e-5), so -ELBO is ~0.006 and
xi*(-ELBO) is clipped to the floor of 100 for Ne and Ntheta from epoch 2, whereas the paper's Fig. 4 shows
~1000 per epoch (i.e. -ELBO ~875). Over 50 epochs (1 seed per variant; the paper used 10) the auto-tuned run
ended at image distance 9.24 against 9.95 for the fixed Optuna values, with 13x fewer gradient updates and
exploration steps, which agrees in direction with the paper's claim (no loss from auto-tuning, much lower
cost). But neither run learned much: both stayed near the initial ~10 (paper: ~6.8 for both), so the
comparison is between two weak agents and says little about the method. The result stays `partial`.

## Repository

- rlkit fork (vitchyr/rlkit, RIG/Skew-Fit), Python, originally torch 1.1 / Python 3.5, multiworld Sawyer envs on MuJoCo 1.50.
- Auto-tuning: `rlkit/core/batch_rl_algorithm.py:94-134` (Ne, Ntheta = xi*(-ELBO), clipped to [100, 6000])
  and `rlkit/data_management/obs_dict_replay_buffer.py:126-200` (Nb = max_path_length*xi*(-ELBO), clipped to [100, 300000]);
  -ELBO is `vae_trainer/test/loss` read back from the run's own `progress.csv`.
- VAE loss: `rlkit/torch/vae/conv_vae.py:238-243` (gaussian log-likelihood = minus per-pixel mean MSE) and
  `vae_trainer.py` `loss = -log_prob + beta*KL`.
- `ros` branch: hardware (Elfin) scripts; its first commit `d15bfbb` had `examples/rig_sac_automatic/rig_sac_push_auto.py`
  (an earlier auto-tune variant, same gaussian decoder and beta=20).

## Steps

1. Paper (arXiv 2010.08252v4) downloaded; target: Fig. 4 Visual Push column. Pass criterion written before
   training: over 50 epochs, auto-tune final image distance (mean of last 5 epochs) within 0.5 of Optuna's, while
   using fewer total gradient updates and exploration steps; both well below the initial ~10.
2. Upstream Dockerfile: `docker manifest inspect nvidia/cuda:9.0-cudnn7-devel-ubuntu16.04` -> "no such manifest"; not usable.
3. `docker/Dockerfile.demo`: Ubuntu 18.04, Python 3.6, mjpro150 + public key, mujoco-py 1.50.1.68 (OSMesa),
   gym 0.10.5, multiworld 12a05bf, torch 1.10.2+cu113.
4. Errors and fixes: `ModuleNotFoundError: boto3` (added); SAC `RuntimeError: one of the variables needed for gradient
   computation has been modified by an inplace operation` (torch >= 1.5; `docker/patch_sac.py` moves the policy
   update before the Q updates in the image copy, as upstream rlkit did); `git diff` exit 129 as non-root user
   (`safe.directory`).
5. Demo (`--small`, 4 epochs each): PASS; auto-tune N_theta per epoch [279, 279, 100, 100].
6. Speed test, full size, Optuna variant: dataset generation 10k images ~8 min, VAE pre-training ~0.5 s/epoch,
   RL epoch ~90 s alone (~113 s with two runs in parallel), RSS ~13 GB per run.
7. First full run pair stopped after epoch 0: VAE pre-training ended at test KL 7.7e-6, -ELBO 0.0066 (collapsed).
   Tried `--logprob sum` (per-image sum of the Gaussian log-likelihood, a deviation) on a small test: still
   collapsed (KL ~1e-5, -ELBO ~45), so it would not give the paper's scale either; not used.
8. Released configuration relaunched for 50 epochs, both variants in parallel (containers `osrr_rlkat_optuna`,
   `osrr_rlkat_autotune`, output `~/osrr_scratch/birlrobotics__rlkit_autotune/runs`).

## Result

Demo:
```
[demo] autotune N_theta per epoch: [279, 279, 100, 100] N_e: [285, 285, 100, 100]
[demo] RESULT: PASS
```

Both 50-epoch runs ended with `EXIT 0` (Optuna 6596 s, auto-tune 2750 s of RL time after pre-training;
the two ran in parallel on one GPU). `summarize.py /out 5` (metrics = mean of the last 5 epochs):

```
autotune_s0 epochs=50 image_dist=9.242 puck_dist=0.1216 hand_dist=0.06775 N_theta=100 N_e=100 N_theta_sum=1.04e+04 N_e_sum=1.05e+04
optuna_s0   epochs=50 image_dist=9.945 puck_dist=0.1249 hand_dist=0.07933 N_theta=2799 N_e=2852 N_theta_sum=1.4e+05 N_e_sum=1.426e+05
```

Evaluation image distance (final step of each evaluation path), 5-epoch means from `progress.csv`:

| variant | epochs 0-4 | 10-14 | 20-24 | 45-49 | best epoch | total Ntheta | total Ne |
|---|---|---|---|---|---|---|---|
| Optuna fixed (Ne=2852, Nb=154375, Ntheta=2799) | 10.13 | 9.91 | 10.18 | 9.95 | 8.53 | 140.0k | 142.6k |
| Auto-tune (xi=1.142) | 9.91 | 9.55 | 9.94 | 9.24 | 8.63 | 10.4k | 10.5k |
| Paper Fig. 4, Visual Push (10 seeds) | ~10 -> 7 | ~6.8 | ~6.8 | ~6.7-6.8 both | - | 140.0k vs 50.5k (auto) | 142.6k vs 45.6k (auto) |

Online VAE at epoch 49: Optuna run test KL 9.7, -ELBO 0.0031; auto-tune run test KL 1.19, -ELBO 0.0054
(online fine-tuning uses a beta schedule, so KL recovers but the loss stays tiny). The replay buffer
size stayed at 154375 in both runs (`The Size of Replay Buffer`), so the Nb auto-tuning did not shrink it.

Pre-set criterion (written before the long runs): (1) auto-tune final image distance within 0.5 of Optuna's:
|9.24 - 9.95| = 0.70, outside the band but in auto-tune's favour; (2) fewer total gradient updates and
exploration steps: yes, 13x fewer (paper: ~3x fewer); (3) both well below the initial ~10: no (9.24 and 9.95
vs ~6.8 in the paper). Overall: FAIL.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/birlrobotics__rlkit_autotune.git
cd birlrobotics__rlkit_autotune
docker build --progress=plain -f docker/Dockerfile.demo -t osrr/birlrobotics__rlkit_autotune:demo .
docker run --rm --gpus all osrr/birlrobotics__rlkit_autotune:demo
mkdir -p <out> && chmod 777 <out>
for v in optuna autotune; do docker run -d --gpus all --name rlkat_$v -v <out>:/out osrr/birlrobotics__rlkit_autotune:demo \
  python /opt/rlkit/docker/rig_push_compare.py --variant $v --epochs 50 --seed 0 --out /out; done
docker run --rm -v <out>:/out osrr/birlrobotics__rlkit_autotune:demo python /opt/rlkit/docker/summarize.py /out 5
```

## Limitations / notes

- One seed per variant (paper: 10), so the 0.7 difference between the variants is within what seed noise could give (per-epoch values swing between ~8.5 and ~10.5); the limited baselines (Ne=100 / Nb=3000 / Ntheta=100) were not run
  (limited_nogu needs Nb=300000 and Ne=6000: ~25 GB RAM, too much next to the other runs).
- torch 1.10.2 instead of 1.1, plus the SAC update-order patch; these could change learning dynamics.
- Is the paper's -ELBO scale (~875) produced by a different VAE likelihood or beta in the authors' unreleased
  scripts? Not confirmed; the released configs (master opted script, ros d15bfbb push_auto) all use the
  gaussian decoder with per-pixel mean MSE and beta=20, which collapses here.
- Why the agents barely learned is not confirmed: the collapsed pre-trained VAE (latent carries almost no
  information about puck/hand position at the start of RL) is the likely cause, together with one seed and
  the torch/patch changes.
- Why `partial` and not `success`/`failed`: the paper's method and the paper's benchmark ran end to end with
  the paper's Optuna values, and the direction of the claim (auto-tuning costs far fewer steps for no loss) was
  observed, but the key metric is far from the paper's, the auto-tuned values differ by 10x from the paper's,
  and only 1 seed ran.
- Compute: about 1.8 h of wall time for the two parallel runs (pre-training ~27 min each, then ~113 s/epoch
  Optuna, ~20 s/epoch auto-tune); RSS 13-16 GB per run.
- The earlier OSRR pass did not have a log for this repo; this is the first log.
