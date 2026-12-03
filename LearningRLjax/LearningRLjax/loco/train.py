"""Train an RPO locomotion task with PPO on MuJoCo Warp.

    python -m LearningRLjax.loco.train --task walk|soft|sls --run_name <name> [--iterations 3000]
        [--set env.actuator=pace w.loading_rate=-4 ppo.entropy_coef=0.005]

PPO hyperparameters are LearningRL-G1-Walk-v0's rsl_rl cfg (no mirror augmentation). Runs go to
logs/rsl_rl/learningrl_jax_<task>[_pace]/<date>_<run_name>/ (model_<it>.pkl, metrics.jsonl, config.json).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import os
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np

from .. import ppo

LOG_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "logs", "rsl_rl")
WALK_PPO = dict(hidden=(512, 256, 128), init_std=1.0, entropy_coef=0.01, lr=1e-3, lr_bounds=(1e-5, 1e-2))


def make_env(task: str, ecfg_over: dict, weights_over: dict, num_envs: int, seed: int):
    if task in ("walk", "soft"):
        from . import walk as mod

        ecfg = mod.EnvCfg(num_envs=num_envs, seed=seed, soft=task == "soft")
    elif task == "sls":
        from . import sls as mod

        ecfg = mod.EnvCfg(num_envs=num_envs, seed=seed)
    else:
        raise ValueError(task)
    for k, v in ecfg_over.items():
        cur = getattr(ecfg, k)
        setattr(ecfg, k, v if isinstance(cur, str) else type(cur)(json.loads(v)))
    env = mod.Env(ecfg)
    for k, v in weights_over.items():
        if k not in env.weights:
            raise KeyError(f"no reward term {k!r}; terms: {list(env.weights)}")
        env.weights[k] = float(v)
    return env, ecfg


def save(path, params, opt, lr, it):
    with open(path, "wb") as f:
        pickle.dump(
            {
                "params": jax.tree.map(np.asarray, params),
                "opt": jax.tree.map(np.asarray, opt),
                "lr": float(lr),
                "it": it,
            },
            f,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=("walk", "soft", "sls"))
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--num_envs", type=int, default=4096)
    ap.add_argument("--iterations", type=int, default=3000)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_mirror", action="store_true", help="disable left/right mirror augmentation")
    ap.add_argument("--set", nargs="*", default=[], help="env.<field>=v w.<term>=v ppo.<field>=v")
    args = ap.parse_args()

    over = {"env": {}, "w": {}, "ppo": {}}
    for kv in args.set:
        k, v = kv.split("=", 1)
        scope, name = k.split(".", 1)
        over[scope][name] = v
    env, ecfg = make_env(args.task, over["env"], over["w"], args.num_envs, args.seed)
    pcfg = ppo.PPOCfg(**WALK_PPO)
    for k, v in over["ppo"].items():
        cur = getattr(pcfg, k)
        setattr(pcfg, k, type(cur)(json.loads(v)))

    exp = f"learningrl_jax_{args.task}" + ("_boxes" if ecfg.terrain == "boxes" else "")
    exp += "_pace" if ecfg.actuator == "pace" else ""
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.abspath(os.path.join(LOG_ROOT, exp, f"{stamp}_{args.run_name}"))
    os.makedirs(run_dir, exist_ok=True)
    print(f"[loco] run dir {run_dir}", flush=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        cfg = {"task": args.task, "env": dataclasses.asdict(ecfg), "ppo": dataclasses.asdict(pcfg)}
        json.dump({**cfg, "weights": env.weights, "args": vars(args)}, f, indent=1, default=str)

    key = jax.random.PRNGKey(args.seed)
    key, k_init, k_env = jax.random.split(key, 3)
    params = ppo.init_params(k_init, pcfg, env.obs_dim, env.critic_dim, env.act_dim)
    if env.act_dim > 23:  # gain head: mean at the nominal gains, its own exploration std
        params["actor"][-1]["b"] = params["actor"][-1]["b"].at[23:].set(env.raw0)
        params["log_std"] = params["log_std"].at[23:].set(np.log(ecfg.gain_init_std))
        # sigmoid-saturated gain dims pay nothing for noise, so the entropy bonus grows their std without bound
        cap = [np.inf] * 23 + [float(np.log(ecfg.gain_init_std))] * (env.act_dim - 23)
        pcfg = dataclasses.replace(pcfg, log_std_max=tuple(cap))
    opt, lr = ppo.adam_init(params), jnp.asarray(pcfg.lr, jnp.float32)
    s = env.init(k_env)
    T, N = pcfg.steps_per_env, ecfg.num_envs
    mnames = list(env.METRICS)

    @jax.jit
    def rollout(params, s, key):
        def body(carry, _):
            s, key = carry
            key, k = jax.random.split(key)
            mean = ppo.act_mean(params, s.obs)
            a = mean + jnp.exp(params["log_std"]) * jax.random.normal(k, mean.shape)
            logp = ppo.log_prob(mean, params["log_std"], a)
            v = ppo.value(params, s.critic)
            s1, info = env.step(s, a)
            r = info.reward + pcfg.gamma * v * info.truncated
            done = (info.terminated | info.truncated).astype(jnp.float32)
            stats = jnp.stack(
                [info.reward.mean(), info.terminated.sum(), info.truncated.sum(), (done * info.m["steps"]).sum()]
                + [env.metric(info.m, n) for n in mnames]
            )
            ep = (done[:, None] * info.m["ep_sums"]).sum(0)
            return (s1, key), (s.obs, s.critic, a, logp, mean, v, r, done, stats, ep)

        (s, _), out = jax.lax.scan(body, (s, key), None, length=T)
        obs, critic, a, logp, mean, v, r, done, stats, ep = out
        adv, ret = ppo.gae(r, v, done, ppo.value(params, s.critic), pcfg.gamma, pcfg.lam)
        flat = lambda x: x.reshape((T * N,) + x.shape[2:])  # noqa: E731
        batch = ppo.Batch(flat(obs), flat(critic), flat(a), flat(logp), flat(mean), flat(v), flat(ret), flat(adv))
        return s, batch, stats, ep.sum(0)

    mirror = None if args.no_mirror else env.mirror_fn()
    update = jax.jit(lambda p, o, lr, b, k: ppo.update(p, o, lr, b, k, pcfg, mirror))
    mlog = os.path.join(run_dir, "metrics.jsonl")
    t_start = time.time()
    for it in range(args.iterations):
        t0 = time.time()
        key, k_r, k_u = jax.random.split(key, 3)
        s, batch, stats, ep = rollout(params, s, k_r)
        params, opt, lr, ls = update(params, opt, lr, batch, k_u)
        st, ep, ls = np.asarray(stats), np.asarray(ep), np.asarray(ls)
        dt = time.time() - t0
        sums, means = st.sum(0), st.mean(0)
        n_done = sums[1] + sums[2]
        rec = {
            "it": it,
            "s": round(dt, 3),
            "fps": int(T * N / dt),
            "lr": float(lr),
            "std": float(np.exp(np.asarray(params["log_std"])).mean()),
            "kl": float(ls[3]),
            "reward": float(means[0]),
            "terminated": float(sums[1]),
            "ep_len_s": float(sums[3] / max(n_done, 1) * 0.02),
        }
        rec.update({n: float(means[4 + i]) for i, n in enumerate(mnames)})
        if n_done:
            rec.update({f"r_{k}": float(v / n_done) for k, v in zip(env.TERMS, ep)})
        with open(mlog, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if it % 25 == 0 or it == args.iterations - 1:
            extra = " ".join(f"{n} {rec[n]:.3f}" for n in mnames)
            print(f"[loco] it {it} {dt:.2f}s {rec['fps']}/s rew {rec['reward']:.4f} ep {rec['ep_len_s']:.1f}s "
                  f"term {int(sums[1])} std {rec['std']:.3f} lr {rec['lr']:.1e} {extra}", flush=True)  # fmt: skip
        if not np.isfinite(ls).all():
            raise FloatingPointError(f"non-finite update at it {it}: {ls}")
        if (it + 1) % args.save_every == 0 or it == args.iterations - 1:
            save(os.path.join(run_dir, f"model_{it + 1}.pkl"), params, opt, lr, it + 1)
    print(f"[loco] done: {args.iterations} it in {(time.time() - t_start) / 60:.1f} min; {run_dir}", flush=True)


if __name__ == "__main__":
    main()
