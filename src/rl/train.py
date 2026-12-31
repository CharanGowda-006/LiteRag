"""Single-process PPO training with reproducible logs and checkpoints."""
from collections import Counter
import csv
import json
from pathlib import Path
import platform
from time import time

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.logger import configure

from .environment import GraphRetrievalEnv
from .policy import make_ppo
from .reward import EvidenceReward
from .evaluate_policy import evaluate_policy, write_traces


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class TrainingLog(BaseCallback):
    def __init__(self, step_stream, episode_stream, checkpoint_dir, frequency):
        super().__init__(verbose=0)
        self.step_stream, self.episode_stream = step_stream, episode_stream
        self.checkpoint_dir, self.frequency = Path(checkpoint_dir), frequency
        self.actions = Counter()
        self.components = Counter()
        self.component_steps = 0
        self.episodes = []
        self.episode_return = 0.
        self.episode_length = 0

    def _on_step(self):
        # This runner intentionally uses one environment for CPU reproducibility.
        info = self.locals["infos"][0]
        action = int(np.asarray(self.locals["actions"]).reshape(-1)[0])
        reward = float(self.locals["rewards"][0])
        done = bool(self.locals["dones"][0])
        components = info.get("reward_components", {})
        self.actions["expand" if action == 1 else "stop"] += 1
        self.components.update({k: float(v) for k, v in components.items()})
        self.component_steps += 1
        self.episode_return += reward
        self.episode_length += 1
        if self.step_stream:
            record = {"step": self.num_timesteps, "question_id": info["question_id"],
                      "action": action, "reward": reward, "components": components,
                      "initial_ids": info["initial_ids"], "evidence_ids": info["evidence_ids"],
                      "expansions": info["expansions"], "done": done,
                      "termination_reason": info["termination_reason"]}
            self.step_stream.write(json.dumps(record, allow_nan=False) + "\n")
        if done:
            episode = {"episode": len(self.episodes) + 1, "step": self.num_timesteps,
                       "question_id": info["question_id"], "return": self.episode_return,
                       "length": self.episode_length, "expansions": info["expansions"],
                       "termination_reason": info["termination_reason"]}
            self.episodes.append(episode)
            self.episode_stream.write(json.dumps(episode, allow_nan=False) + "\n")
            self.episode_return, self.episode_length = 0., 0
        if self.frequency and self.num_timesteps % self.frequency == 0:
            self.model.save(str(self.checkpoint_dir / f"step-{self.num_timesteps}"))
        return True

    def summary(self):
        total = sum(self.actions.values())
        n = len(self.episodes)
        return {"steps": total, "completed_episodes": n,
                "mean_episode_return": sum(e["return"] for e in self.episodes) / n if n else None,
                "mean_episode_length": sum(e["length"] for e in self.episodes) / n if n else None,
                "mean_expansions": sum(e["expansions"] for e in self.episodes) / n if n else None,
                "action_frequency": {k: self.actions[k] / total if total else 0
                                     for k in ("stop", "expand")},
                "mean_reward_components": {k: v / max(1, self.component_steps)
                                           for k, v in self.components.items()},
                "termination_reasons": dict(Counter(e["termination_reason"] for e in self.episodes))}


class ValidationLog(BaseCallback):
    def __init__(self, validation, output, checkpoint_dir):
        super().__init__(verbose=0)
        self.validation = validation
        self.output, self.checkpoint_dir = Path(output), Path(checkpoint_dir)
        self.frequency = int(validation["config"]["frequency"])
        if self.frequency < 0:
            raise ValueError("Validation frequency must be nonnegative")
        self.best = self.final = None

    def evaluate(self, phase):
        report, records = evaluate_policy(self.model, self.validation["env"], self.validation["labels"],
                                          self.validation["config"], return_records=True)
        result = {"step": self.num_timesteps, "updates": int(self.model._n_updates),
                  "phase": phase, **report}
        with (self.output / "validation.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, allow_nan=False) + "\n")
        if self.best is None or report["overall"]["objective"] > self.best["overall"]["objective"]:
            self.best = result
            self.model.save(str(self.checkpoint_dir / "best_policy"))
            write_traces(self.output / "best-validation-traces.jsonl", records)
            write_json(self.output / "best-validation.json", result)
        if phase == "final":
            self.final = result
            write_traces(self.output / "final-validation-traces.jsonl", records)
            write_json(self.output / "final-validation.json", result)

    def _on_step(self):
        # Rollout callbacks run before the next PPO update. The final check
        # runs after the last update in _on_training_end.
        if self.frequency and self.num_timesteps % self.frequency == 0 and self.model._n_updates:
            self.evaluate("rollout")
        return True

    def _on_training_end(self):
        self.evaluate("final")


def train_ppo(rows, embeddings, graph, retrieval, graph_config, config, labels, seed,
              output, checkpoint_dir, provenance=None, validation=None):
    if hasattr(embeddings, "cached_scores") and embeddings.cached_scores is None:
        raise ValueError("PPO requires an FAISS score cache; use ensure_score_cache first")
    import torch
    import gymnasium
    import stable_baselines3

    output, checkpoint_dir = Path(output), Path(checkpoint_dir)
    for directory in (output, checkpoint_dir):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Run directory is not empty: {directory}")
    ppo = config["ppo"]
    timesteps, frequency = int(ppo["total_timesteps"]), int(ppo["checkpoint_frequency"])
    if timesteps < 1 or frequency < 0:
        raise ValueError("Timesteps must be positive and checkpoint frequency nonnegative")
    reward = EvidenceReward(labels, config["reward"], ppo["gamma"])
    env = GraphRetrievalEnv(rows, embeddings, graph, retrieval, graph_config, config, reward)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version": 1, "created_unix": time(), "status": "running",
                "seed": seed, "device": "cpu", "rl_config": config, "retrieval": retrieval,
                "graph": graph_config, "provenance": provenance or {},
                "versions": {"python": platform.python_version(), "torch": torch.__version__,
                             "gymnasium": gymnasium.__version__,
                             "stable_baselines3": stable_baselines3.__version__},
                "checkpoint_directory": str(checkpoint_dir)}
    if validation is not None:
        manifest["validation_config"] = validation["config"]
    write_json(output / "manifest.json", manifest)
    try:
        model = make_ppo(env, ppo, seed)
        model.set_logger(configure(str(output / "sb3"), ["csv"]))
        with (output / "episodes.jsonl").open("w", encoding="utf-8") as episodes, \
             (output / "steps.jsonl").open("w", encoding="utf-8") as steps:
            logger = TrainingLog(steps, episodes, checkpoint_dir, frequency)
            validator = ValidationLog(validation, output, checkpoint_dir) if validation else None
            callbacks = CallbackList([logger, validator]) if validator else logger
            model.learn(total_timesteps=timesteps, callback=callbacks, log_interval=1)
            model.logger.dump(step=model.num_timesteps)
        model.save(str(checkpoint_dir / "policy"))
        summary = logger.summary()
        summary.update({"requested_timesteps": timesteps, "actual_timesteps": int(model.num_timesteps),
                        "policy": str(checkpoint_dir / "policy.zip")})
        if validator:
            summary["validation"] = {"best": validator.best, "final": validator.final,
                                     "best_policy": str(checkpoint_dir / "best_policy.zip")}
        write_json(output / "training_summary.json", summary)
        manifest["status"] = "completed"
        write_json(output / "manifest.json", manifest)
        return summary
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        write_json(output / "manifest.json", manifest)
        raise
    finally:
        env.close()
        if validation:
            validation["env"].close()
