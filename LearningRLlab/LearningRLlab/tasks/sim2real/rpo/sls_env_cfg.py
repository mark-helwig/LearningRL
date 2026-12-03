"""LearningRL-RPO-SingleLegStand-v0: the RPO stands on the leg a weight-share command picks.

HCRLlab's single-leg stand (``mh/rpo_single_leg_stand`` 7faf025, its v12) trained in one run with no curriculum:
the free-leg and arm velocity penalties are on from the start, gated by the load-share kernel.
History: changelogs/sim2real.md.
"""

from robot_description.robots.roboparty_rpo import RPO_FEET_CONTACT, RPO_TERMINATION_CONTACT

from isaaclab.assets import ArticulationCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from LearningRLlab.actuator_presets import rpo_robot_cfg
from LearningRLlab.scenes import FlatSceneCfg

from . import mdp
from .walk_env_cfg import FOOT_OFFSET, PhysicsCfg, below_ankle_free_contact

FEET = ["left_ankle_roll_link", "right_ankle_roll_link"]
CMD = "weight_share"
# sole centre in the ankle-roll frame: the flat sole spans x -0.054..0.104 m (vendor STL)
SOLE_OFFSET = (0.025, 0.0, -FOOT_OFFSET)


def feet_sensor() -> SceneEntityCfg:
    return SceneEntityCfg(RPO_FEET_CONTACT.name, body_names=list(FEET), preserve_order=True)


def feet_bodies() -> SceneEntityCfg:
    return SceneEntityCfg("robot", body_names=list(FEET), preserve_order=True)


@configclass
class SceneCfg(FlatSceneCfg):
    robot: ArticulationCfg = rpo_robot_cfg()
    # sensors: attached from robot_description in __post_init__


@configclass
class CommandsCfg:
    weight_share = mdp.WeightShareCommandCfg()


@configclass
class ActionsCfg:
    JointPositionAction = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True, clip={".*": (-10.0, 10.0)}
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        weight_share = ObsTerm(func=mdp.generated_commands, params={"command_name": CMD})
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5))
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 1

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        weight_share = ObsTerm(func=mdp.generated_commands, params={"command_name": CMD})
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05)
        last_action = ObsTerm(func=mdp.last_action)
        share_state = ObsTerm(func=mdp.share_command_state, params={"command_name": CMD})
        feet_force = ObsTerm(func=mdp.contact_normal_force, scale=1.0 / 330.0, params={"sensor_cfg": feet_sensor()})
        feet_height = ObsTerm(func=mdp.body_height_w, params={"asset_cfg": feet_bodies()})

        def __post_init__(self) -> None:
            self.history_length = 1

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.0),
            "dynamic_friction_range": (0.3, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
        },
    )
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    view_middle_env = EventTerm(func=mdp.view_middle_env, mode="startup")

    # reset
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.05, 0.05), "yaw": (-3.14, 3.14)},
            "velocity_range": {},
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (-1.0, 1.0)},
    )

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 8.0),
        params={"velocity_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05)}},
    )


@configclass
class RewardsCfg:
    # -- task
    load_share = RewTerm(
        func=mdp.load_share_exp,
        weight=2.0,
        params={"std": 0.1, "command_name": CMD, "sensor_cfg": feet_sensor()},
    )
    foot_height = RewTerm(
        func=mdp.foot_height_exp,
        weight=2.0,
        params={"std": 0.05, "command_name": CMD, "asset_cfg": feet_bodies(), "foot_offset": FOOT_OFFSET},
    )
    support_contact = RewTerm(
        func=mdp.support_contact_missing, weight=-1.0, params={"command_name": CMD, "sensor_cfg": feet_sensor()}
    )
    free_foot_contact = RewTerm(
        func=mdp.free_foot_contact, weight=-2.0, params={"command_name": CMD, "sensor_cfg": feet_sensor()}
    )
    base_still = RewTerm(func=mdp.base_lin_vel_xy_exp, weight=0.5, params={"std": 0.1})
    com_over_support = RewTerm(
        func=mdp.com_over_support_exp,
        weight=1.0,
        params={"std": 0.02, "command_name": CMD, "asset_cfg": feet_bodies(), "sole_offset": SOLE_OFFSET},
    )
    body_orientation = RewTerm(
        func=mdp.body_orientation_exp,
        weight=0.5,
        params={"std": 0.15, "asset_cfg": SceneEntityCfg("robot", body_names="torso_link")},
    )

    # -- smoothness
    foot_impact = RewTerm(
        func=mdp.foot_impact_force,
        weight=-1.0,
        params={"sensor_cfg": feet_sensor(), "asset_cfg": SceneEntityCfg("robot")},
    )
    feet_speed = RewTerm(func=mdp.feet_speed_l2, weight=-1.0, params={"asset_cfg": feet_bodies()})
    free_leg_vel = RewTerm(
        func=mdp.free_leg_vel_gated,
        weight=-0.5,
        params={
            "command_name": CMD,
            "left_cfg": SceneEntityCfg("robot", joint_names="left_(thigh|knee|ankle)_.*"),
            "right_cfg": SceneEntityCfg("robot", joint_names="right_(thigh|knee|ankle)_.*"),
            "sensor_cfg": feet_sensor(),
        },
    )
    arm_vel = RewTerm(
        func=mdp.joint_vel_gated,
        weight=-0.1,
        params={
            "command_name": CMD,
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_arm_.*_joint", ".*_elbow_.*_joint"]),
            "sensor_cfg": feet_sensor(),
        },
    )
    foot_slip = RewTerm(
        func=mdp.foot_slip_exp,
        weight=-0.5,
        params={"std": 0.1, "sensor_cfg": feet_sensor(), "asset_cfg": feet_bodies()},
    )
    ang_vel_xy = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1.0e-3)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    joint_torques = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-5)

    # -- safety
    self_collision = RewTerm(
        func=mdp.self_collision_fraction,
        weight=-0.1,
        params={"threshold": 1.0, "sensor_cfg": SceneEntityCfg(RPO_TERMINATION_CONTACT.name, body_names=".*")},
    )
    joint_limits = RewTerm(
        func=mdp.joint_pos_limits_normalized, weight=-1.0, params={"asset_cfg": SceneEntityCfg("robot")}
    )

    # -- relaxed posture
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_arm_.*_joint", ".*_elbow_.*_joint"])},
    )
    joint_deviation_waist = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["torso_joint"])},
    )
    joint_deviation_legs = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_thigh_roll_joint", ".*_thigh_yaw_joint"])},
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_external_contact,
        params={"threshold": 1.0, "sensor_cfg": below_ankle_free_contact(RPO_TERMINATION_CONTACT)},
    )
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})


@configclass
class LearningRLRPOSingleLegStandEnvCfg(ManagerBasedRLEnvCfg):
    sim: SimulationCfg = SimulationCfg(physics=PhysicsCfg())
    viewer = ViewerCfg(eye=(2.8, -0.5, 0.7), origin_type="asset_root", env_index=0, asset_name="robot")
    scene: SceneCfg = SceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self) -> None:
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material

        RPO_FEET_CONTACT.attach(self.scene)
        RPO_TERMINATION_CONTACT.attach(self.scene)
        for sensor in (self.scene.rpo_feet, self.scene.rpo_termination):
            sensor.history_length = 1
            sensor.update_period = self.sim.dt
        self.scene.rpo_feet.force_threshold = 1.0


@configclass
class LearningRLRPOSingleLegStandEnvCfg_PLAY(LearningRLRPOSingleLegStandEnvCfg):
    """Playback variant of ``LearningRLRPOSingleLegStandEnvCfg``, per the ``-PLAY`` rule in ``CLAUDE.md``."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 100
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
        self.viewer.env_index = 0

        self.observations.policy.enable_corruption = False
