"""LearningRL-RPO-SoftWalk-v0: LearningRL-RPO-Walk-v1 with gentle ground contact. History: changelogs/sim2real.md."""

from robot_description.robots.roboparty_rpo import RPO_FEET_CONTACT

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass

from . import mdp
from .walk_env_cfg import FEET, FOOT_OFFSET, LearningRLRPOWalkV1EnvCfg, RewardsCfg

LOADING_SENSOR = "rpo_feet_lr"


@configclass
class SoftRewardsCfg(RewardsCfg):
    """Walk-v1's rewards plus foot loading rate and landing speed."""

    loading_rate = RewTerm(
        func=mdp.EagerContactLoadingRate,
        weight=-2.0,
        params={"sensor_cfg": RPO_FEET_CONTACT.entity_cfg(LOADING_SENSOR), "budget": 0.0, "cap": 4.0},
    )
    landing_velocity = RewTerm(
        func=mdp.foot_landing_velocity,
        weight=-10.0,
        params={
            "sensor_cfg": RPO_FEET_CONTACT.entity_cfg(),
            "asset_cfg": SceneEntityCfg("robot", body_names=FEET),
            "height": 0.05,
            "foot_offset": FOOT_OFFSET,
        },
    )


@configclass
class LearningRLRPOSoftWalkEnvCfg(LearningRLRPOWalkV1EnvCfg):
    rewards: SoftRewardsCfg = SoftRewardsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        # the sine swing target lands at height * pi / swing_time (~1.5 m/s); sin^2 lands at 0
        self.rewards.gait_clearance.params["profile"] = "sin2"
        # per-substep foot forces; Newton keys sensors by prim expression, so this one must differ from rpo_feet's
        self.scene.rpo_feet_lr = self.scene.rpo_feet.replace(
            prim_path=self.scene.rpo_feet.prim_path + ".*", history_length=self.decimation + 1, track_air_time=False
        )


@configclass
class LearningRLRPOSoftWalkEnvCfg_PLAY(LearningRLRPOSoftWalkEnvCfg):
    """Playback variant of ``LearningRLRPOSoftWalkEnvCfg``, per the ``-PLAY`` rule in ``CLAUDE.md``."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 100
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
        self.viewer.env_index = 0

        self.observations.policy.enable_corruption = False
