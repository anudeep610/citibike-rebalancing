"""Double DQN with action masking, written by hand in Keras."""
from __future__ import annotations

import time
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
import yaml

from cbr.rl.evaluate import evaluate_policy
from cbr.rl.replay import ReplayBuffer
from cbr.sim.env import RebalancingEnv

NEG = -1e9


def build_q_network(obs_dim: int, n_actions: int, hidden: list[int]) -> keras.Model:
    """Input(125) -> Dense(256, relu) -> Dense(256, relu) -> Dense(41, linear)."""
    x = inp = keras.Input((obs_dim,))
    for h in hidden:
        x = keras.layers.Dense(h, activation="relu")(x)
    return keras.Model(inp, keras.layers.Dense(n_actions)(x))


class DQNPolicy:
    """Greedy policy from a Q network: argmax of Q over valid actions. Uses a tf.function for fast single-obs inference."""

    def __init__(self, model: keras.Model):
        self.model = model

        @tf.function(reduce_retracing=True)
        def q(o):
            return model(o, training=False)
        self._q = q

    def act(self, obs, mask) -> int:
        q = self._q(tf.constant(obs[None], tf.float32))[0].numpy()
        return int(np.argmax(np.where(mask, q, NEG)))


def train(cfg: dict, source: str, seed: int, out_dir: Path, quick: bool = False) -> pd.DataFrame:
    """Train one Double-DQN agent; keep the best checkpoint (by rl_val return) as ``best.keras``.

    Writes curve.csv and config_snapshot.yaml to ``out_dir`` and a resumable ``state.weights.h5`` at each
    evaluation (the replay buffer is not saved, so a resumed run re-fills it during warm-up).
    """
    c = cfg["rl"]["dqn"]
    total = 3000 if quick else c["total_steps"]
    warm = 300 if quick else c["warmup_steps"]
    eval_every = 1000 if quick else c["eval_every_steps"]
    decay = 2000 if quick else c["eps_decay_steps"]
    target_every = 200 if quick else c["target_update_every"]
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    env = RebalancingEnv("rl_train", source, cfg, random_start=True)
    val_env = RebalancingEnv("rl_val", source, cfg, random_start=False)
    n_act, obs_dim = env.action_space.n, 125
    online = build_q_network(obs_dim, n_act, c["hidden"])
    target = build_q_network(obs_dim, n_act, c["hidden"])
    target.set_weights(online.get_weights())
    opt = keras.optimizers.Adam(c["learning_rate"], clipnorm=c["grad_clip_norm"])
    huber = keras.losses.Huber(delta=c["huber_delta"])
    gamma = cfg["rl"]["gamma"]
    out_dir.mkdir(parents=True, exist_ok=True)

    @tf.function
    def select(o):
        return online(o, training=False)

    @tf.function
    def train_step(obs, act, rew, nobs, term, nmask):
        # Double DQN: the online net chooses the next action (among valid ones), the target net evaluates it
        a_star = tf.argmax(tf.where(nmask, online(nobs, training=False), NEG), axis=1, output_type=tf.int32)
        q_next = tf.gather(target(nobs, training=False), a_star, batch_dims=1)
        y = rew + gamma * (1.0 - term) * q_next
        with tf.GradientTape() as tape:
            q = tf.gather(online(obs, training=True), act, batch_dims=1)
            loss = huber(y[:, None], q[:, None])
        grads = tape.gradient(loss, online.trainable_variables)
        opt.apply_gradients(zip(grads, online.trainable_variables))
        return loss

    buf = ReplayBuffer(5000 if quick else c["buffer_size"], obs_dim, n_act, seed)
    rows, best, step0, grad_steps = [], -np.inf, 0, 0
    state_path = out_dir / "state.weights.h5"
    if state_path.exists() and (out_dir / "curve.csv").exists() and not quick:  # resume after an interruption
        online.load_weights(state_path)
        target.set_weights(online.get_weights())
        rows = pd.read_csv(out_dir / "curve.csv").to_dict("records")
        step0, best = int(rows[-1]["step"]), max(r["val_return"] for r in rows)
        print("resumed from step", step0, flush=True)
    obs, _ = env.reset(seed=int(rng.integers(2 ** 31)))
    t0, ep_ret, losses = time.time(), 0.0, []
    for step in range(step0 + 1, total + 1):
        eps = max(c["eps_end"], c["eps_start"] - (c["eps_start"] - c["eps_end"]) * step / decay)
        mask = env.action_masks()
        if rng.random() < eps:
            a = int(rng.choice(np.flatnonzero(mask)))
        else:
            a = int(np.argmax(np.where(mask, select(tf.constant(obs[None], tf.float32))[0].numpy(), NEG)))
        nobs, r, term, _, _ = env.step(a)
        nmask = np.ones(n_act, bool) if term else env.action_masks()  # all-True at terminal: never bootstrapped anyway
        buf.add(obs, a, r, nobs, term, nmask)
        obs = env.reset(seed=int(rng.integers(2 ** 31)))[0] if term else nobs
        if step > warm and step % c["train_every"] == 0:
            b = buf.sample(c["batch_size"])
            losses.append(float(train_step(b["obs"], b["action"], b["reward"], b["next_obs"], b["terminated"], b["next_mask"])))
            grad_steps += 1
            if grad_steps % target_every == 0:
                target.set_weights(online.get_weights())
        if step % eval_every == 0:
            df = evaluate_policy(DQNPolicy(online), "rl_val", source, cfg=cfg, env=val_env)
            ret = df["episode_return"].mean()
            rows.append({"step": step, "eps": eps, "val_return": ret, "val_trips_saved": df["trips_saved_vs_noop"].mean(),
                         "loss": float(np.mean(losses[-1000:])) if losses else np.nan, "seconds": time.time() - t0})
            print(rows[-1], flush=True)
            if ret > best:
                best = ret
                online.save(out_dir / "best.keras")
            online.save_weights(state_path)
            pd.DataFrame(rows).to_csv(out_dir / "curve.csv", index=False)
    (out_dir / "config_snapshot.yaml").write_text(yaml.safe_dump({"rl": cfg["rl"], "sim": cfg["sim"], "reward": cfg["reward"], "source": source, "seed": seed}))
    return pd.DataFrame(rows)
