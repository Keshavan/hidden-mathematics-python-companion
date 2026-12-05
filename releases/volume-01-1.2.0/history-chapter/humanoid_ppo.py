import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

if __name__ == "__main__":
    # 1. Run 8 parallel 3D Humanoids with a higher
    #    control penalty for smoother walking
    vec_env = make_vec_env(
        "Humanoid-v5",
        n_envs=8,
        env_kwargs={"ctrl_cost_weight": 0.25},
        vec_env_cls=SubprocVecEnv
    )

    # 2. Larger neural network (256x256) to handle
    #    348 observations & 17 joint actions
    model = PPO(
        "MlpPolicy",
        vec_env,
        policy_kwargs=dict(net_arch=[256, 256]),
        learning_rate=3e-4,
        batch_size=256,
        verbose=1
    )

    # 3. Train for 2 million steps across the
    #    8 parallel workers
    model.learn(total_timesteps=2_000_000)
    model.save("ppo_humanoid3d")
