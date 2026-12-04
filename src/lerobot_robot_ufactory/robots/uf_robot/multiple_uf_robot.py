#!/usr/bin/env python

from contextlib import ExitStack
import queue
import threading
from typing import Any
from lerobot.robots import Robot
from .multiple_uf_robot_config import MultipleUFRobotConfig
from .uf_robot import UFRobot


class MultipleUFRobot(Robot):

    config_class = MultipleUFRobotConfig
    name = "UFACTORY Multiple Robot"

    def __init__(self, config: MultipleUFRobotConfig):
        super().__init__(config)
        self.config = config
        self._is_async_connect = config.async_connect
        self._is_async_configure = config.async_configure
        self._is_async_action = config.async_action
        self.robots = {}
        self.action_queues = {}
        self.action_threads = {}
        for key, robot_config in self.config.robots.items():
            robot_config.cameras_args = self.config.cameras_args
            robot = UFRobot(robot_config, prefix=key, prefix_camera_names=config.prefix_camera_names)
            self.robots[key] = robot
            if self._is_async_action:
                action_queue = queue.Queue()
                self.action_queues[key] = action_queue
                action_thread = threading.Thread(target=self.run_action_loop, args=(action_queue, robot), daemon=True)
                self.action_threads[key] = action_thread
                # action_thread.start()
        self.cameras = {}
        for robot in self.robots.values():
            self.cameras.update({f'{robot.camera_prefix}{name}': camera for name, camera in robot.cameras.items()})

    def run_action_loop(self, action_queue: queue.Queue, robot: Robot):
        while robot.is_connected:
            try:
                action = action_queue.get(timeout=0.5)
                if action is None:
                    break
                robot.send_action(action)
            except queue.Empty:
                continue

    @property
    def observation_features(self) -> dict:
        observation_features = {}
        for robot in self.robots.values():
            observation_features.update(robot.observation_features)
        return observation_features

    @property
    def action_features(self) -> dict:
        action_features = {}
        for robot in self.robots.values():
            action_features.update(robot.action_features)
        return action_features

    @property
    def is_connected(self) -> bool:
        return all(robot.is_connected for robot in self.robots.values())

    @property
    def is_calibrated(self) -> bool:
        return all(robot.is_calibrated for robot in self.robots.values())

    def connect(self, calibrate: bool = True, *, defer_motion: bool = False) -> None:
        if defer_motion:
            if self._is_async_action:
                raise ValueError("Deferred connections require synchronous actions")
            with ExitStack() as cleanup:
                for robot in self.robots.values():
                    cleanup.callback(robot.disconnect)
                    robot.connect(calibrate=calibrate, defer_motion=True)
                cleanup.pop_all()
            return
        if self._is_async_connect:
            threads = []
            for robot in self.robots.values():
                thread = threading.Thread(target=robot.connect, kwargs={"calibrate": calibrate}, daemon=True)
                threads.append(thread)
                thread.start()
            for thread in threads:
                thread.join()
        else:
            for robot in self.robots.values():
                robot.connect(calibrate=calibrate)
        if self._is_async_action:
            for thread in self.action_threads.values():
                thread.start()

    def calibrate(self) -> None:
        for robot in self.robots.values():
            robot.calibrate()

    def configure(self) -> None:
        if self._is_async_configure:
            threads = []
            for robot in self.robots.values():
                thread = threading.Thread(target=robot.configure, daemon=True)
                threads.append(thread)
                thread.start()
            for thread in threads:
                thread.join()
        else:
            for robot in self.robots.values():
                robot.configure()

    def pause_motion(self) -> None:
        with ExitStack() as cleanup:
            for robot in reversed(tuple(self.robots.values())):
                cleanup.callback(robot.pause_motion)

    def reset_to_initial(self, cancel_check=None) -> None:
        if cancel_check is not None:
            try:
                for robot in self.robots.values():
                    robot.reset_to_initial(cancel_check=cancel_check)
            except BaseException:
                self.pause_motion()
                raise
            return
        """Reset every arm to its SDK-configured initial point."""
        if self._is_async_configure:
            errors = []

            def reset_robot(robot):
                try:
                    robot.reset_to_initial()
                except BaseException as exc:
                    errors.append(exc)

            threads = []
            for robot in self.robots.values():
                thread = threading.Thread(target=reset_robot, args=(robot,), daemon=True)
                threads.append(thread)
                thread.start()
            for thread in threads:
                thread.join()
            if errors:
                raise errors[0]
        else:
            for robot in self.robots.values():
                robot.reset_to_initial()

    def disconnect(self) -> None:
        with ExitStack() as cleanup:
            for robot in reversed(tuple(self.robots.values())):
                cleanup.callback(robot.disconnect)

    @property
    def tactile_observation_features(self) -> dict:
        return {key: value for robot in self.robots.values()
                for key, value in robot.tactile_observation_features.items()}

    def get_observation(self) -> dict[str, Any]:
        observations = {}
        timings = {}
        for robot in self.robots.values():
            observations.update(robot.get_observation())
            timings.update({f"{robot.camera_prefix}{name}": timing for name, timing in
                            getattr(robot, "_last_observation_sync_timing", {}).get("camera", {}).items()})
        self._last_observation_sync_timing = {"camera": timings}
        return observations

    def tactile_stream_names(self) -> tuple[str, ...]:
        return tuple(
            name
            for robot in self.robots.values()
            for name in robot.tactile_stream_names()
        )

    def get_tactile_samples_between(
        self, start_monotonic_s: float, end_monotonic_s: float
    ) -> dict[str, tuple]:
        samples = {}
        for robot in self.robots.values():
            samples.update(
                robot.get_tactile_samples_between(
                    start_monotonic_s, end_monotonic_s
                )
            )
        return samples

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        active = action.get("_spacemouse_active_arms")
        if active is not None:
            sent = {key: value for key, value in action.items() if not key.startswith("_")}
            cartesian_options = {"_pose_is_rpy": True}
            if "_cartesian_speed_mm_s" in action:
                cartesian_options["_cartesian_speed_mm_s"] = action["_cartesian_speed_mm_s"]
            try:
                for name in active:
                    robot = self.robots[name]
                    subset = {key: value for key, value in sent.items() if key.startswith(f"{name}.")}
                    actual = robot.send_action({**subset, **cartesian_options})
                    if isinstance(actual, dict):
                        sent.update({key: value for key, value in actual.items() if key in sent})
            except BaseException:
                self.pause_motion()
                raise
            return sent
        if self._is_async_action:
            for key, robot in self.robots.items():
                action_subset = {k: v for k, v in action.items() if k.startswith(f"{key}.")}
                self.action_queues[key].put(action_subset)
        else:
            for key, robot in self.robots.items():
                action_subset = {k: v for k, v in action.items() if k.startswith(f"{key}.")}
                robot.send_action(action_subset)
        return action
