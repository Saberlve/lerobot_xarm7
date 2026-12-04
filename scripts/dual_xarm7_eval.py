"""Blocking joint-space deployment of one policy controlling two xArm7s."""
from contextlib import ExitStack
import logging
import time

import numpy as np

from dual_xarm7 import ARM_NAMES, JOINT_KEYS, decode_arms, connected_arms, enable_arms

STATE_KEYS = tuple(f"{name}.{key}" for name in ARM_NAMES for key in JOINT_KEYS)


def check_config(cfg):
    config = decode_arms(cfg.robot, "joint")
    if cfg.temporal_ensemble or cfg.rtc_mode not in (None, "", "none"):
        raise ValueError("Dual joint deployment supports blocking chunks")
    if any(arm.gripper_type == 0 for arm in config.robots.values()):
        raise ValueError("The 16D joint profile requires one gripper per arm")
    if not np.isfinite(cfg.fps) or cfg.fps <= 0:
        raise ValueError("fps must be positive")
    if not np.isfinite(cfg.max_joint_step_deg) or not 0 < cfg.max_joint_step_deg <= 15:
        raise ValueError("Set max_joint_step_deg in (0, 15] for dual joint deployment")
    if min(cfg.n_episodes, cfg.max_episode_steps, cfg.steps_per_inference) < 1:
        raise ValueError("Episode and inference limits must be positive")
    if cfg.record_video or cfg.enable_logs:
        raise ValueError("Dual joint deployment does not support video or joint action logs")
    return config


def observation(obs, cfg, group):
    state = np.array([obs[key] for key in STATE_KEYS], dtype=np.float32)
    if not np.isfinite(state).all():
        raise ValueError("Invalid dual-arm feedback")
    policy_state = state.copy()
    for index, name in enumerate(ARM_NAMES):
        sent = group.robots[name]._last_gripper_command
        if sent is not None:
            policy_state[(index + 1) * len(JOINT_KEYS) - 1] = sent
    request = dict(state=policy_state, lang=cfg.single_task,
                   image=[np.asarray(obs[key]).copy() for key in cfg.camera_keys])
    if cfg.tactile_keys:
        request["tactile"] = [np.asarray(obs[key]).copy() for key in cfg.tactile_keys]
    return request, state


def validated_targets(chunk, state, limit_rad):
    targets = np.asarray(chunk, dtype=np.float64)
    if targets.ndim != 2 or targets.shape[0] == 0 or targets.shape[1] != len(STATE_KEYS):
        raise ValueError("Expected a nonempty (T, 16) joint action chunk")
    rows = targets.reshape(-1, len(ARM_NAMES), len(JOINT_KEYS))
    if not np.isfinite(rows).all() or np.any((rows[..., -1] < 0) | (rows[..., -1] > 1)):
        raise ValueError("Actions must be finite and both grippers must be in [0, 1]")
    joints = np.concatenate([state.reshape(1, len(ARM_NAMES), -1)[..., :-1], rows[..., :-1]])
    if np.any(np.abs(np.diff(joints, axis=0)) > limit_rad):
        raise ValueError("Predicted step exceeds max_joint_step_deg")
    return [dict(zip(STATE_KEYS, map(float, row))) for row in targets]


def run(cfg):
    from eef_executor import make_policy

    config = check_config(cfg)
    if not cfg.dry_run and any(arm.no_action for arm in config.robots.values()):
        raise ValueError("Both arms must allow commands for live deployment")
    with ExitStack() as stack:
        client = make_policy(cfg)
        stack.callback(client.close)
        if client.state_dim != len(STATE_KEYS) or client.action_dim != len(STATE_KEYS):
            raise ValueError("Expected a dual joint checkpoint with 16D state and action")
        group = stack.enter_context(connected_arms(config))
        armed = False
        for episode in range(cfg.n_episodes):
            client.reset()
            step = 0
            while step < cfg.max_episode_steps:
                request, state = observation(group.get_observation(), cfg, group)
                chunk = client.predict_action(request)["actions"]
                count = min(cfg.steps_per_inference, cfg.max_episode_steps - step)
                targets = validated_targets(chunk[:count], state, np.deg2rad(cfg.max_joint_step_deg))
                if not cfg.dry_run and not armed:
                    enable_arms(group)
                    armed = True
                for action in targets:
                    start = time.monotonic()
                    if not cfg.dry_run:
                        group.send_action(action)
                    step += 1
                    time.sleep(max(1 / cfg.fps - (time.monotonic() - start), 0))
            logging.info("Episode %d: validated %d dual-arm steps (dry_run=%s)",
                         episode + 1, step, cfg.dry_run)
