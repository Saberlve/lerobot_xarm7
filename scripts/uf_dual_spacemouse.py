"""Control two xArm7s from two RoboStage SpaceMouse USB clients."""
import argparse
from contextlib import ExitStack
import time

import yaml

from dual_xarm7 import ARM_NAMES, POSE_KEYS, connected_arms, decode_arms, enable_arms

from lerobot_robot_ufactory.teleoperators.space_mouse.dual_input import (
    CLOSE_GRIPPER, OPEN_GRIPPER, SAMPLE, close_clients, listen, sample, target, wait_ready,
)


def run(args, config):
    with ExitStack() as stack:
        listeners = {name: listen(port, stack)
                     for name, port in zip(ARM_NAMES, (args.left_port, args.right_port))}
        clients = {}
        stack.callback(close_clients, clients)
        for name, listener in listeners.items():
            print(f"Waiting for {name} SpaceMouse on {listener.getsockname()[1]}", flush=True)
        wait_ready(listeners, clients, args.fps)
        group = None
        if args.execute:
            group = stack.enter_context(connected_arms(config))
            # Robot initialization can outlast the USB clients' request timeout.
            wait_ready(listeners, clients, args.fps)
            enable_arms(group)
        last_display = None
        previous_gripper = {}
        while True:
            started = time.monotonic()
            inputs = {name: sample(clients[name]) for name in ARM_NAMES}
            if group is None:
                display = tuple((name, tuple(axes.round(2)), held) for name, (axes, held, _) in inputs.items())
                if display != last_display:
                    print(display, flush=True)
                    last_display = display
            else:
                obs = group.get_observation()
                for name in ARM_NAMES:
                    arm = group.robots[name]
                    code, sdk_pose = arm.real_arm.get_position(is_radian=True)
                    arm._check_motion_code("get_position", code)
                    obs.update(zip((f"{name}.{key}" for key in POSE_KEYS), sdk_pose))
                for name, gripper in previous_gripper.items():
                    obs[f"{name}.gripper.pos"] = gripper
                commands = {name: target(name, inputs[name], obs, config.robots[name], args.fps)
                            for name in ARM_NAMES}
                for name, command in commands.items():
                    if command is not None:
                        arm = group.robots[name]
                        arm.send_action(command)
                        if arm._last_gripper_command is not None:
                            previous_gripper[name] = arm._last_gripper_command
            time.sleep(max(1 / args.fps - (time.monotonic() - started), 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="YAML containing the robot configuration")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument("--left-port", type=int, default=18765)
    parser.add_argument("--right-port", type=int, default=18867)
    parser.add_argument("--fps", type=int, default=20)
    args = parser.parse_args()
    if args.left_port == args.right_port or not all(1024 <= port <= 65535 for port in (args.left_port, args.right_port)):
        parser.error("select distinct unprivileged TCP ports")
    if not 10 <= args.fps <= 30:
        parser.error("fps must be in [10, 30]")
    config = None
    if args.config:
        with open(args.config) as stream:
            config = decode_arms(yaml.safe_load(stream)["robot"], "cartesian")
        for arm in config.robots.values():
            if arm.min_tcp_z_mm is None:
                parser.error("set min_tcp_z_mm on both arms")
            if args.execute and arm.no_action:
                parser.error("both arms must allow commands for live teleoperation")
    elif args.execute or args.check_config:
        parser.error("--config is required")
    if args.check_config:
        print("Dual SpaceMouse config valid")
        return
    try:
        run(args, config)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
