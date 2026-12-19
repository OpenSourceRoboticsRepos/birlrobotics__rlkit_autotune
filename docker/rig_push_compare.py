"""Run RIG (beta-VAE + SAC + HER) on Visual Push with fixed or auto-tuned hyperparameters.

The variant is the one in examples/optuna_params/rig_sac_push_opted.py (the paper's Optuna
values for Visual Push: Ne=2852, Nb=154375, Ntheta=2799, xi=1.142), run locally instead of
on EC2. Variants (paper Sec. IV-B, Fig. 4):
  optuna        fixed Ne, Nb, Ntheta (RIG + Optuna)
  autotune      Ne, Nb, Ntheta set every epoch from the VAE's -ELBO times xi (RIG + Optuna + Auto-tuning)
  limited_nogu  baseline with Ne=6000, Nb=300000, Ntheta=100 (RIG Limited Gradient Updates)
--small shrinks every size for a quick plumbing test.
--logprob sum multiplies the Gaussian decoder log-likelihood (per-pixel mean MSE in
rlkit/torch/vae/conv_vae.py) by the number of pixel values (3*48*48), i.e. a per-image sum.
With the released per-pixel mean and beta=20 the VAE collapses (KL ~1e-5, -ELBO ~0.007), so
xi*(-ELBO) sits at the clip floor; the paper's -ELBO values are in the hundreds/thousands.
"""
import argparse
import os

from multiworld.envs.mujoco.cameras import sawyer_init_camera_zoomed_in
from multiworld.envs.mujoco.sawyer_xyz.sawyer_push_nips import SawyerPushAndReachXYEasyEnv

import rlkit.torch.vae.vae_schedules as vae_schedules
from rlkit.launchers.auto_experiments import auto_full_experiment
from rlkit.launchers.launcher_util import run_experiment_here
from rlkit.torch.vae.conv_vae import ConvVAE, imsize48_default_architecture


def use_summed_logprob():
    mean_logprob = ConvVAE.logprob

    def summed_logprob(self, inputs, obs_distribution_params):
        log_prob = mean_logprob(self, inputs, obs_distribution_params)
        if self.decoder_distribution == 'gaussian_identity_variance':
            log_prob = log_prob * self.imlength
        return log_prob

    ConvVAE.logprob = summed_logprob


def make_variant(args):
    ne, nb, nth = 2852, 154375, 2799
    if args.variant == 'limited_nogu':
        ne, nb, nth = 6000, 300000, 100
    min_steps, vae_n = 10000, 10000
    if args.small:
        ne, nb, nth = max(ne // 10, 100), nb // 10, max(nth // 10, 100)
        min_steps, vae_n = 1000, 1000
    autotune = args.variant == 'autotune'
    return dict(
        algorithm='RIG-SAC-Automatic',
        double_algo=False,
        online_vae_exploration=False,
        imsize=48,
        init_camera=sawyer_init_camera_zoomed_in,
        env_class=SawyerPushAndReachXYEasyEnv,
        env_kwargs=dict(
            force_puck_in_goal_space=False,
            mocap_low=(-0.1, 0.55, 0.05),
            mocap_high=(0.0, 0.65, 0.13),
            hand_goal_low=(-0.1, 0.55),
            hand_goal_high=(0.0, 0.65),
            hide_goal=True,
            reward_info=dict(type="state_distance"),
        ),
        skewfit_variant=dict(
            save_video=False,
            custom_goal_sampler='replay_buffer',
            online_vae_trainer_kwargs=dict(beta=20, lr=1e-3),
            save_video_period=100,
            qf_kwargs=dict(hidden_sizes=[400, 300]),
            policy_kwargs=dict(hidden_sizes=[400, 300]),
            vf_kwargs=dict(hidden_sizes=[400, 300]),
            max_path_length=50,
            algo_kwargs=dict(
                batch_size=1024,
                num_epochs=args.epochs,
                num_eval_steps_per_epoch=500,
                num_expl_steps_per_train_loop=ne,
                num_trains_per_train_loop=nth,
                min_num_steps_before_training=min_steps,
                vae_training_schedule=vae_schedules.always_train,
                oracle_data=False,
                vae_save_period=25,
                parallel_vae_train=False,
            ),
            twin_sac_trainer_kwargs=dict(
                discount=0.99,
                reward_scale=1,
                soft_target_tau=1e-3,
                target_update_period=1,
                use_automatic_entropy_tuning=True,
            ),
            replay_buffer_kwargs=dict(
                start_skew_epoch=10,
                max_size=int(nb),
                fraction_goals_rollout_goals=0.2,
                fraction_goals_env_goals=0.5,
                exploration_rewards_type='None',
                vae_priority_type='vae_prob',
                priority_function_kwargs=dict(
                    sampling_method='importance_sampling',
                    decoder_distribution='gaussian_identity_variance',
                    num_latents_to_sample=10,
                ),
                power=0,
                relabeling_goal_sampling_mode='vae_prior',
                max_path_length=50,
            ),
            exploration_goal_sampling_mode='vae_prior',
            evaluation_goal_sampling_mode='reset_of_env',
            normalize=False,
            render=False,
            exploration_noise=0.0,
            exploration_type='ou',
            training_mode='train',
            testing_mode='test',
            reward_params=dict(type='latent_distance'),
            observation_key='latent_observation',
            desired_goal_key='latent_desired_goal',
            vae_wrapped_env_kwargs=dict(sample_from_true_prior=True),
        ),
        other_variant=dict(
            vae_pkl_path=None,
            use_autotune=autotune,
            auto_start_threshold=10,
            autotune_nogu=autotune,
            autotune_nogu_mode='elbo',
            autotune_expl=autotune,
            autotune_expl_mode='elbo',
            autotune_r_size=autotune,
            autotune_r_size_mode='max_path_lenth_times_elbo',
            use_intrinsic_bonus=False,
            intrinsic_reward='minus_log',
            autotune_alpha=False,
            autotune_xi=1.142,
        ),
        train_vae_variant=dict(
            representation_size=4,
            beta=20,
            num_epochs=args.vae_epochs,
            dump_skew_debug_plots=False,
            decoder_activation='gaussian',
            generate_vae_dataset_kwargs=dict(
                N=vae_n,
                test_p=.9,
                use_cached=False,
                show=False,
                oracle_dataset=True,
                oracle_dataset_using_set_to_goal=True,
                n_random_steps=100,
                non_presampled_goal_img_is_garbage=True,
            ),
            vae_kwargs=dict(
                input_channels=3,
                architecture=imsize48_default_architecture,
                decoder_distribution='gaussian_identity_variance',
            ),
            algo_kwargs=dict(
                start_skew_epoch=5000,
                is_auto_encoder=False,
                batch_size=64,
                lr=1e-3,
                skew_dataset=False,
                priority_function_kwargs=dict(
                    decoder_distribution='gaussian_identity_variance',
                    sampling_method='importance_sampling',
                    num_latents_to_sample=10,
                ),
                use_parallel_dataloading=False,
            ),
            save_period=25,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=['optuna', 'autotune', 'limited_nogu'], required=True)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--vae-epochs', type=int, default=1500)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', default=os.environ.get('RLKIT_OUT', 'data'))
    parser.add_argument('--small', action='store_true')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--logprob', choices=['mean', 'sum'], default='mean')
    args = parser.parse_args()
    if args.logprob == 'sum':
        use_summed_logprob()
    log_dir = os.path.join(args.out, '{}_s{}'.format(args.variant, args.seed))
    run_experiment_here(
        auto_full_experiment,
        variant=make_variant(args),
        seed=args.seed,
        use_gpu=not args.cpu,
        exp_prefix='rig-sac-push-' + args.variant,
        snapshot_mode='last',
        log_dir=log_dir,
        script_name=__file__,
    )


if __name__ == '__main__':
    main()
