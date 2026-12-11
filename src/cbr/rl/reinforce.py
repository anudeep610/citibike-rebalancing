"""REINFORCE with a learned baseline (value network), written by hand in Keras."""
from __future__ import annotations

import time
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
import yaml

from cbr.rl.evaluate import evaluate_policy
from cbr.sim.env import RebalancingEnv

NEG = -1e9


def mlp(out_dim: int, hidden: list[int]) -> keras.Model:
    x = inp = keras.Input((125,))
    for h in hidden:
        x = keras.layers.Dense(h, activation="relu")(x)
    return keras.Model(inp, keras.layers.Dense(out_dim)(x))


class PolicyNet:
    """Masked softmax policy. ``act`` is greedy (argmax) for evaluation."""

    def __init__(self, model: keras.Model):
        self.model = model

        @tf.function(reduce_retracing=True)
        def logits(o):
            return model(o, training=False)
        self._logits = logits

    def act(self, obs, mask) -> int:
        lg = self._logits(tf.constant(obs[None], tf.float32))[0].numpy()
        return int(np.argmax(np.where(mask, lg, NEG)))

    def sample(self, obs, mask, rng) -> int:
        lg = np.where(mask, self._logits(tf.constant(obs[None], tf.float32))[0].numpy(), NEG)
        p = np.exp(lg - lg.max())
        p /= p.sum()
        return int(rng.choice(len(p), p=p))


def train(cfg: dict, source: str, seed: int, out_dir: Path, quick: bool = False) -> pd.DataFrame:
    """Train for ``rl.reinforce.episodes`` episodes, 8 episodes per update; keep the best policy on rl_val."""
    c = cfg["rl"]["reinforce"]
    episodes = 48 if quick else c["episodes"]
    eval_every = 16 if quick else c["eval_every_episodes"]
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    env = RebalancingEnv("rl_train", source, cfg, random_start=True)
    val_env = RebalancingEnv("rl_val", source, cfg, random_start=False)
    n_act = env.action_space.n
    pi, vf = mlp(n_act, c["hidden"]), mlp(1, c["hidden"])
    opt_pi, opt_v = keras.optimizers.Adam(c["learning_rate"]), keras.optimizers.Adam(c["value_learning_rate"])
    policy = PolicyNet(pi)

    @tf.function
    def update(obs, act, mask, adv, ret):
        with tf.GradientTape() as tp:
            lg = tf.where(mask, pi(obs, training=True), NEG)
            logp_all = tf.nn.log_softmax(lg)
            logp = tf.gather(logp_all, act, batch_dims=1)
            probs = tf.exp(logp_all)
            entropy = -tf.reduce_sum(tf.where(mask, probs * logp_all, 0.0), axis=1)
            loss_pi = -tf.reduce_mean(logp * adv) - c["entropy_coef"] * tf.reduce_mean(entropy)
        opt_pi.apply_gradients(zip(tp.gradient(loss_pi, pi.trainable_variables), pi.trainable_variables))
        with tf.GradientTape() as tv:
            loss_v = tf.reduce_mean(tf.square(vf(obs, training=True)[:, 0] - ret))
        opt_v.apply_gradients(zip(tv.gradient(loss_v, vf.trainable_variables), vf.trainable_variables))
        return loss_pi, loss_v, tf.reduce_mean(entropy)

    out_dir.mkdir(parents=True, exist_ok=True)
    rows, best, t0, ep, train_returns = [], -np.inf, time.time(), 0, []
    while ep < episodes:
        O, A, M, G = [], [], [], []
        for _ in range(c["episodes_per_update"]):
            obs, _ = env.reset(seed=int(rng.integers(2 ** 31)))
            done, rs = False, []
            while not done:
                mask = env.action_masks()
                a = policy.sample(obs, mask, rng)
                O.append(obs); A.append(a); M.append(mask)
                obs, r, done, _, _ = env.step(a)
                rs.append(r)
            g, run = np.zeros(len(rs), np.float32), 0.0
            for i in range(len(rs) - 1, -1, -1):  # returns-to-go with gamma = 1
                run = rs[i] + c["gamma"] * run
                g[i] = run
            G.append(g)
            train_returns.append(sum(rs))
            ep += 1
        O, A, M, G = np.array(O, np.float32), np.array(A, np.int32), np.array(M), np.concatenate(G)
        v = vf(O, training=False)[:, 0].numpy()
        adv = G - v
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        lp, lv, ent = update(O, A, M, adv.astype(np.float32), G)
        if ep % eval_every == 0:
            df = evaluate_policy(policy, "rl_val", source, cfg=cfg, env=val_env)
            ret = df["episode_return"].mean()
            rows.append({"episode": ep, "val_return": ret, "val_trips_saved": df["trips_saved_vs_noop"].mean(),
                         "train_return": float(np.mean(train_returns[-eval_every:])), "entropy": float(ent),
                         "value_loss": float(lv), "seconds": time.time() - t0})
            print(rows[-1], flush=True)
            if ret > best:
                best = ret
                pi.save(out_dir / "best.keras")
            pd.DataFrame(rows).to_csv(out_dir / "curve.csv", index=False)
    (out_dir / "config_snapshot.yaml").write_text(yaml.safe_dump({"rl": cfg["rl"], "sim": cfg["sim"], "reward": cfg["reward"], "source": source, "seed": seed}))
    return pd.DataFrame(rows)
