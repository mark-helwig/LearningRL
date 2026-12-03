"""PPO runner configurations for the RPO sim2real tasks: LearningRL-G1-Walk-v0's PPO, own experiments."""

from isaaclab.utils.configclass import configclass

from LearningRLlab.actuator_presets import rpo_experiment_name
from LearningRLlab.tasks.locomotion.g1.agents.rsl_rl_ppo_cfg import LearningRLG1WalkPPORunnerCfg


@configclass
class LearningRLRPOWalkV1PPORunnerCfg(LearningRLG1WalkPPORunnerCfg):
    max_iterations = 3000
    save_interval = 500
    experiment_name = rpo_experiment_name("learningrl_rpo_walk_v1")
    run_name = "walk_v1"
    wandb_project = "RPO-sim2real"


@configclass
class LearningRLRPOSoftWalkPPORunnerCfg(LearningRLRPOWalkV1PPORunnerCfg):
    experiment_name = rpo_experiment_name("learningrl_rpo_soft_walk")
    run_name = "soft_walk"


@configclass
class LearningRLRPOSingleLegStandPPORunnerCfg(LearningRLRPOWalkV1PPORunnerCfg):
    max_iterations = 6000
    experiment_name = rpo_experiment_name("learningrl_rpo_sls")
    run_name = "sls"
