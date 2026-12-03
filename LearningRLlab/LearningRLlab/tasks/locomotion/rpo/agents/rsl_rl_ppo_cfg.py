"""PPO runner configuration for LearningRL-RPO-Walk-v0.

LearningRL-G1-Walk-v0's, under its own experiment name and wandb project.
"""

from isaaclab.utils.configclass import configclass

from isaaclab_tasks.utils import preset

from LearningRLlab.tasks.locomotion.g1.agents.rsl_rl_ppo_cfg import LearningRLG1WalkPPORunnerCfg


@configclass
class LearningRLRPOWalkPPORunnerCfg(LearningRLG1WalkPPORunnerCfg):
    # `presets=pace` (the env actuator switch) also logs under its own experiment
    experiment_name = preset(default="learningrl_rpo_walk", pace="learningrl_rpo_walk_pace")
    wandb_project = "RPO-locomotion"
