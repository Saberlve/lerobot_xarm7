import socket
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import sys
from threading import Thread
from types import SimpleNamespace

import numpy as np
import pytest
from websockets.sync.server import serve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import dual_xarm7_eval as evaluation
import uf_dual_spacemouse as teleop
from starvla_client import msgpack_numpy
from uf_starvla_eval import eval_loop, load_config


def test_spacemouse_separate_inputs():
    arm = SimpleNamespace(gripper_type=2, min_tcp_z_mm=100,
                          gripper_command_interval_s=0.1, manual_gripper_speed=0.5)
    obs = {f"{name}.{key}": value
           for name in ("left", "right")
           for key, value in zip(teleop.POSE_KEYS, (300, 0, 200, 0, 0, 0))}
    obs.update({"left.gripper.pos": 0.5, "right.gripper.pos": 0.5})
    for name, index, sign in (("left", 0, 1), ("right", 1, -1)):
        client, server = socket.socketpair()
        with client, server:
            client.settimeout(1)
            axes = np.zeros(6)
            axes[index] = sign

            def reply():
                assert client.recv(1) == b"S"
                packet = teleop.SAMPLE.pack(*axes, 0, teleop.CLOSE_GRIPPER)
                client.sendall(packet[:5])
                client.sendall(packet[5:])

            thread = Thread(target=reply)
            thread.start()
            inputs = teleop.sample(server)
            thread.join()
            action = teleop.target(name, inputs, obs, arm, 20)
            assert action[f"{name}.pose.x"] == (304.0 if name == "left" else 300.0)
            assert action[f"{name}.pose.y"] == (-4.0 if name == "right" else 0.0)
            assert action[f"{name}.gripper.pos"] == pytest.approx(0.55)
            assert all(k.startswith(name + ".") for k in action if not k.startswith("_"))
            stationary = np.zeros(6)
            opened = teleop.target(name, (stationary, teleop.OPEN_GRIPPER, 0), obs, arm, 20)
            assert opened[f"{name}.gripper.pos"] == pytest.approx(0.45)
            continued = teleop.target(name, (stationary, teleop.OPEN_GRIPPER, 0), {**obs, **opened}, arm, 20)
            assert continued[f"{name}.gripper.pos"] == pytest.approx(0.40)
            both = teleop.target(name, (stationary, teleop.OPEN_GRIPPER | teleop.CLOSE_GRIPPER, 0), obs, arm, 20)
            assert both is None
            assert teleop.target(name, (stationary, 0, 0), obs, arm, 20) is None
            client.close()
            with pytest.raises(ConnectionError):
                teleop.sample(server)


def test_spacemouse_translation_lead_preserves_planar_motion_at_the_floor():
    arm = SimpleNamespace(gripper_type=0, min_tcp_z_mm=100)
    pose = np.array([300.0, 0.0, 100.5, 0.0, 0.0, 0.0])
    obs = {f"left.{key}": value for key, value in zip(teleop.POSE_KEYS, pose)}
    command = teleop.target("left", (np.array([1, 1, -1, 0, 0, 0]), 0, 0), obs, arm, 20)
    goal = np.array([command[f"left.{key}"] for key in teleop.POSE_KEYS])

    assert goal[0] > pose[0] and goal[1] > pose[1]
    assert goal[2] == arm.min_tcp_z_mm
    assert np.linalg.norm(goal[:3] - pose[:3]) <= 4.0
    np.testing.assert_array_equal(goal[3:], pose[3:])


def test_spacemouse_chord_suppresses_gripper_until_both_buttons_release():
    from lerobot_robot_ufactory.teleoperators.space_mouse.dual_input import SpaceMouseButtonChord

    buttons = SpaceMouseButtonChord()
    close, open_ = teleop.CLOSE_GRIPPER, teleop.OPEN_GRIPPER
    assert buttons.update(close, close, 1.00) == (0, 0, False)
    assert buttons.update(close | open_, open_, 1.03) == (0, 0, True)
    assert buttons.update(close, 0, 1.20) == (0, 0, True)
    assert buttons.update(0, 0, 1.21) == (0, 0, True)
    assert buttons.mode_version == 1
    assert buttons.update(open_, open_, 1.30) == (0, 0, False)
    assert buttons.update(open_, 0, 1.40) == (open_, open_, False)
    assert buttons.update(0, 0, 1.41) == (0, 0, False)
    assert buttons.update(close | open_, close | open_, 1.50) == (0, 0, True)
    assert buttons.mode_version == 2


def test_dual_policy_websocket_dispatch_and_dry_run(monkeypatch):
    cfg = load_config(ROOT / "config/eval/dual_xarm7_joint.yaml")
    cfg = replace(cfg, camera_keys=["left.wrist", "right.wrist"], max_episode_steps=2)
    state = np.r_[np.arange(7) / 100, 0.1, -np.arange(7) / 100, 0.7].astype(np.float32)
    obs = dict(zip(evaluation.STATE_KEYS, state))
    obs.update({"left.wrist": np.zeros((2, 2, 3), np.uint8),
                "right.wrist": np.ones((2, 2, 3), np.uint8)})
    action = state.copy()
    action[[0, 8]] += [0.02, -0.02]
    dispatched = []
    enabled = []
    robots = {name: SimpleNamespace(_last_gripper_command=None) for name in ("left", "right")}
    group = SimpleNamespace(robots=robots, send_action=dispatched.append, get_observation=lambda: obs)

    @contextmanager
    def mock_arms(config):
        yield group

    def handle(connection):
        packer = msgpack_numpy.Packer()
        profile = dict(state_dim=16, action_dim=16, action_horizon=2, action_space="joint")
        connection.send(packer.pack(dict(action_chunk_size=2, policy_profiles={"dual": profile})))
        for message in connection:
            query = msgpack_numpy.unpackb(message)
            if query.get("type") == "reset":
                connection.send(packer.pack({"ok": True}))
                continue
            request = query["examples"][0]
            np.testing.assert_array_equal(request["state"], state)
            assert [int(image[0, 0, 0]) for image in request["image"]] == [0, 1]
            connection.send(packer.pack({"ok": True, "data": {"actions": np.tile(action, (1, 2, 1))}}))

    monkeypatch.setattr(evaluation, "connected_arms", mock_arms)
    monkeypatch.setattr(evaluation, "enable_arms", enabled.append)
    with serve(handle, "127.0.0.1", 0) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            cfg = replace(cfg, server_port=server.socket.getsockname()[1])
            eval_loop(cfg)
            assert dispatched == enabled == []
            eval_loop(replace(cfg, dry_run=False))
        finally:
            server.shutdown()
            thread.join()
    assert enabled == [group]
    assert len(dispatched) == 2
    assert dispatched[0]["left.J1.pos"] == pytest.approx(0.02)
    assert dispatched[0]["right.J1.pos"] == pytest.approx(-0.02)


def test_bad_right_arm_blocks_whole_chunk():
    state = np.zeros(16)
    actions = np.zeros((2, 16))
    actions[1, 8] = 1
    with pytest.raises(ValueError, match="max_joint_step_deg"):
        evaluation.validated_targets(actions, state, 0.1)



def test_lerobot_discovers_dual_spacemouse_driver(tmp_path):
    from lerobot.utils.import_utils import make_device_from_device_class
    from lerobot_robot_ufactory.teleoperators.space_mouse import DualSpaceMouseConfig, DualSpaceMouseTeleop

    config = DualSpaceMouseConfig(calibration_dir=tmp_path)
    driver = make_device_from_device_class(config)

    assert isinstance(driver, DualSpaceMouseTeleop)
    assert driver.config is config


def test_web_driver_arms_after_both_inputs_and_faults_on_disconnect(monkeypatch):
    from threading import Event
    import time

    from lerobot_robot_ufactory.teleoperators.space_mouse import dual_teleop
    from lerobot_robot_ufactory.teleoperators.space_mouse.dual_input import listen

    monkeypatch.setattr(dual_teleop, "listen", lambda port, stack: listen(0, stack))
    driver = dual_teleop.DualSpaceMouseTeleop(dual_teleop.DualSpaceMouseConfig(
        translation_speed_mm_s=30, rotation_speed_deg_s=20,
    ))
    measured_pose = [300, 0, 200, 0, 0, 0]
    arm = SimpleNamespace(
        config=SimpleNamespace(gripper_type=0, min_tcp_z_mm=100, max_linear_velocity=40),
        real_arm=SimpleNamespace(get_position=lambda **kw: (0, measured_pose.copy())),
        _check_motion_code=lambda *args: None,
    )
    driver.robot = SimpleNamespace(robots={"left": arm, "right": arm}, action_features={})
    driver.fps = 20
    moving = Event()
    chord = Event()
    rotating = Event()

    def send_samples(client, left):
        try:
            with client:
                while client.recv(1) == b"S":
                    active = left and moving.is_set()
                    held = (teleop.CLOSE_GRIPPER | teleop.OPEN_GRIPPER) if left and chord.is_set() else 0
                    rotation = left and rotating.is_set()
                    client.sendall(teleop.SAMPLE.pack(float(active), 0, 0, float(rotation), 0, 0, held, 0))
        except OSError:
            pass

    def eventually(predicate):
        expires = time.monotonic() + 2
        while not predicate():
            assert time.monotonic() < expires
            time.sleep(0.01)

    driver.connect()
    threads = []
    try:
        with pytest.raises(dual_teleop.DualSpaceMouseLinkError):
            driver.set_teleop_enabled(True)
        clients = {}
        for name, listener in driver.listeners.items():
            client = socket.create_connection(listener.getsockname(), timeout=2)
            clients[name] = client
            thread = Thread(target=send_samples, args=(client, name == "left"))
            thread.start()
            threads.append(thread)
        eventually(lambda: all(driver.idle_inputs().values()))
        driver.set_teleop_enabled(True)
        moving.set()
        eventually(lambda: driver.action_from_observation({})["_spacemouse_active_arms"] == ("left",))
        measured_pose[3] = np.deg2rad(1)
        rotating.set()
        action = driver.action_from_observation({})
        assert action["left.pose.x"] == 306
        assert action["_cartesian_speed_mm_s"] == 30
        assert action["left.pose.rx"] == 0
        assert action["right.pose.x"] == 300
        chord.set()
        eventually(lambda: driver.rotation_modes() == {"left": True, "right": False})
        assert driver.action_from_observation({})["_spacemouse_active_arms"] == ()
        measured_pose[0] = 302
        chord.clear()
        eventually(lambda: driver.action_from_observation({})["_spacemouse_active_arms"] == ("left",))
        action = driver.action_from_observation({})
        assert action["left.pose.x"] == 300
        assert action["left.pose.rx"] == pytest.approx(np.deg2rad(5))
        assert action["right.pose.rx"] == pytest.approx(np.deg2rad(1))
        clients["right"].shutdown(socket.SHUT_RDWR)
        eventually(lambda: not driver.idle_inputs()["right"])
        with pytest.raises(dual_teleop.DualSpaceMouseLinkError):
            driver.action_from_observation({})
    finally:
        driver.disconnect()
        for thread in threads:
            thread.join(timeout=3)
