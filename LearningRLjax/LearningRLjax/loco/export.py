"""Export a JAX locomotion checkpoint as a LearningRLsim run directory: policy.onnx (+ .data) and config.yaml.

config.yaml is the Isaac export of the same task (`templates/<walk|sls>.yaml`: identical observation layout, action
map, PD gains and joint order) with the run's actuator variant written into `actuators` (armature, friction).

    python -m LearningRLjax.loco.export <run_dir> [--checkpoint model_3000.pkl] [--out <dir>]
"""

from __future__ import annotations

import argparse
import json
import os
import pickle

import numpy as np
import yaml

from . import robot

TEMPLATES = os.path.join(os.path.dirname(__file__), "templates")
TEMPLATE_OF = {"walk": "walk", "soft": "walk", "sls": "sls"}


def mlp(layers, x):
    for i, layer in enumerate(layers):
        x = x @ np.asarray(layer["W"]) + np.asarray(layer["b"])
        if i < len(layers) - 1:
            x = np.where(x > 0, x, np.expm1(x))
    return x


def write_onnx(layers, out_dir):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from onnx.reference import ReferenceEvaluator

    nodes, inits, x = [], [], "obs"
    for i, layer in enumerate(layers):
        W, b = np.asarray(layer["W"], np.float32).T, np.asarray(layer["b"], np.float32)
        inits += [numpy_helper.from_array(W, f"mlp.{2 * i}.weight"), numpy_helper.from_array(b, f"mlp.{2 * i}.bias")]
        y = "actions" if i == len(layers) - 1 else f"h{i}"
        nodes.append(helper.make_node("Gemm", [x, f"mlp.{2 * i}.weight", f"mlp.{2 * i}.bias"], [y], transB=1))
        if i < len(layers) - 1:
            nodes.append(helper.make_node("Elu", [y], [f"e{i}"], alpha=1.0))
            y = f"e{i}"
        x = y
    n_in, n_out = np.asarray(layers[0]["W"]).shape[0], np.asarray(layers[-1]["W"]).shape[1]
    graph = helper.make_graph(
        nodes,
        "rpo_policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, n_in])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, n_out])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    onnx.checker.check_model(model)
    path = os.path.join(out_dir, "policy.onnx")
    onnx.save_model(model, path, save_as_external_data=True, all_tensors_to_one_file=True,
                    location="policy.onnx.data", size_threshold=0)  # fmt: skip
    obs = np.random.default_rng(0).normal(size=(1, n_in)).astype(np.float32)
    got = ReferenceEvaluator(onnx.load(path)).run(None, {"obs": obs})[0]
    assert np.allclose(got, mlp(layers, obs), atol=1e-4), "ONNX export does not match the policy"


def add_gain_term(c, env_cfg):
    """The learned-gain action (LearningRLsim `JointImpedanceAction`) and its clipped last-action observation."""
    from .walk import GAIN_IDS, G

    lo, hi = env_cfg["gain_range"]
    u0 = float(np.log(1.0 / lo) / np.log(hi / lo))
    names = [robot.JOINTS[i] for i in GAIN_IDS]
    J = robot.J
    c["actions"]["terms"].append(
        {
            "name": "JointImpedanceAction",
            "type": "JointImpedanceAction",
            "dim": 2 * G,
            "slice": [J, J + 2 * G],
            "joint_names": names,
            "kp_range": [[lo * float(robot.KP[i]), hi * float(robot.KP[i])] for i in GAIN_IDS],
            "kd_range": [[lo * float(robot.KD[i]), hi * float(robot.KD[i])] for i in GAIN_IDS],
            "gain_map": "log",
            "squash": "sigmoid",
            "command_filter": float(env_cfg["gain_alpha"]),
            "reset_command": u0,
        }
    )
    c["actions"]["total_dim"] = J + 2 * G
    obs = c["observations"]
    last = next(t for t in obs["terms"] if t["func"] == "last_action")
    last["params"] = {"action_name": "JointPositionAction"}
    end = obs["total_dim"]
    assert last["slice"][1] == end, "last_action must be the final observation term"
    obs["terms"].append(
        {"name": "last_gain_action", "func": "last_action", "dim": 2 * G, "slice": [end, end + 2 * G], "scale": 1.0,
         "clip": [-3.0, 3.0], "params": {"action_name": "JointImpedanceAction"}}
    )  # fmt: skip
    obs["total_dim"] = end + 2 * G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run_dir = os.path.abspath(a.run_dir)
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    if a.checkpoint is None:
        its = [int(f[6:-4]) for f in os.listdir(run_dir) if f.startswith("model_") and f.endswith(".pkl")]
        a.checkpoint = f"model_{max(its)}.pkl"
    with open(os.path.join(run_dir, a.checkpoint), "rb") as f:
        ck = pickle.load(f)
    out = a.out or os.path.join(run_dir, "eval", a.checkpoint[:-4])
    os.makedirs(out, exist_ok=True)
    write_onnx(ck["params"]["actor"], out)

    with open(os.path.join(TEMPLATES, f"{TEMPLATE_OF[cfg['task']]}.yaml")) as f:
        c = yaml.safe_load(f)
    assert c["actuators"]["joint_order"] == list(robot.JOINTS), "template joint order differs from robot.JOINTS"
    dq = c["default_joint_pos"]
    assert np.allclose([dq["values"][dq["joint_order"].index(n)] for n in robot.JOINTS] if "values" in dq
                       else robot.DEFAULT_Q, robot.DEFAULT_Q), "template default pose differs"  # fmt: skip
    act = robot.actuator_params(cfg["env"]["actuator"])
    c["actuators"]["armature"] = [float(x) for x in act["armature"]]
    c["actuators"]["friction"] = [float(x) for x in act["friction"]]
    if cfg["env"].get("gains"):
        add_gain_term(c, cfg["env"])
    c["task"] = f"LearningRLjax/{cfg['task']} ({cfg['env']['actuator']})"
    c["run"] = {"name": os.path.basename(run_dir), "wandb_id": None, "checkpoint": a.checkpoint}
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(c, f, sort_keys=False)
    print(out)


if __name__ == "__main__":
    main()
