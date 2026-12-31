"""CPU PPO policy construction and checkpoint loading."""


def make_ppo(env, config, seed):
    import torch
    from stable_baselines3 import PPO

    steps, batch = int(config["rollout_steps"]), int(config["batch_size"])
    if steps < 2 or batch < 2 or batch > steps:
        raise ValueError("PPO requires rollout_steps >= batch_size >= 2")
    if config["torch_threads"] < 1 or config["epochs"] < 1:
        raise ValueError("PPO threads and epochs must be positive")
    torch.set_num_threads(int(config["torch_threads"]))
    return PPO("MlpPolicy", env, device="cpu", seed=seed, verbose=0,
               learning_rate=config["learning_rate"], n_steps=steps, batch_size=batch,
               n_epochs=config["epochs"], gamma=config["gamma"], gae_lambda=config["gae_lambda"],
               clip_range=config["clip_range"], ent_coef=config["entropy_coefficient"],
               vf_coef=config["value_coefficient"], max_grad_norm=config["max_grad_norm"],
               policy_kwargs={"net_arch": {"pi": list(config["policy_layers"]),
                                            "vf": list(config["value_layers"])},
                              "activation_fn": torch.nn.Tanh})


def load_policy(path, env=None):
    from stable_baselines3 import PPO
    return PPO.load(str(path), env=env, device="cpu")
