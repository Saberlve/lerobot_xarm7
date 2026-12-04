"""Web recorder adapter for the two independent SpaceMouse links."""
from contextlib import ExitStack
from dataclasses import dataclass
import math
from threading import Event, Lock, Thread
import time

from lerobot.teleoperators import TeleoperatorConfig

from ..base_teleop import UFBaseTeleop
from .dual_input import (
    ARM_NAMES, POSE_KEYS, SpaceMouseButtonChord, centered, close_clients, listen, poll_inputs, target,
)

@TeleoperatorConfig.register_subclass("uf::dual_spacemouse_teleop")
@dataclass
class DualSpaceMouseConfig(TeleoperatorConfig):
    left_port: int = 18765
    right_port: int = 18867
    translation_speed_mm_s: float = 40.0
    rotation_speed_deg_s: float = 15.0

    def __post_init__(self):
        ports = (self.left_port, self.right_port)
        if len(set(ports)) != len(ports) or any(not 1024 <= port <= 65535 for port in ports):
            raise ValueError("Select distinct unprivileged SpaceMouse ports")
        for field in ("translation_speed_mm_s", "rotation_speed_deg_s"):
            value = getattr(self, field)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{field} must be finite and positive")


class DualSpaceMouseLinkError(RuntimeError):
    pass


class DualSpaceMouseTeleop(UFBaseTeleop):
    config_class = DualSpaceMouseConfig
    name = "Dual SpaceMouse"

    def __init__(self, config):
        super().__init__(config)
        self.stack = None
        self.listeners = {}
        self.clients = {}
        self.enabled = False
        self.robot = None
        self.fps = 0
        self.lock = Lock()
        self.stop = Event()
        self.inputs = {}
        self.commands = {}
        self.buttons = {name: SpaceMouseButtonChord() for name in ARM_NAMES}
        self.motion_references = {}
        self.pressed = {}
        self.updated_at = 0.0
        self.fault = False

    @property
    def is_connected(self):
        return self.stack is not None

    @property
    def is_calibrated(self):
        return self.is_connected

    @property
    def action_features(self):
        return {} if self.robot is None else self.robot.action_features

    @property
    def feedback_features(self):
        return {}

    def calibrate(self):
        pass

    def configure(self):
        pass

    def send_feedback(self, feedback):
        pass

    def connect(self, calibrate=False):
        with ExitStack() as stack:
            self.listeners = {
                name: listen(port, stack) for name, port in
                zip(ARM_NAMES, (self.config.left_port, self.config.right_port))
            }
            stack.callback(close_clients, self.clients)
            super().connect(calibrate)
            stack.callback(super().disconnect)
            self.stop.clear()
            thread = Thread(target=self._read_inputs, name="dual-spacemouse", daemon=True)
            thread.start()
            stack.callback(self._stop_reader, thread)
            self.stack = stack.pop_all()

    def _stop_reader(self, thread):
        self.stop.set()
        thread.join()

    def _read_inputs(self):
        while not self.stop.is_set():
            inputs = poll_inputs(self.listeners, self.clients, tolerate_disconnect=True)
            with self.lock:
                self.inputs = inputs
                self.updated_at = time.monotonic()
                self.commands.clear()
                for name, (axes, held, pressed) in inputs.items():
                    buttons = self.buttons[name]
                    held, pressed, chord = buttons.update(held, pressed, self.updated_at)
                    if chord:
                        self.pressed.pop(name, None)
                        axes = axes * 0
                    self.commands[name] = (axes, held, buttons.mode_version)
                    if self.enabled:
                        self.pressed[name] = self.pressed.get(name, 0) | pressed
                if self.enabled:
                    self.fault |= set(inputs) != set(ARM_NAMES)
            self.stop.wait(0.01)

    def disconnect(self):
        if self.stack is not None:
            self.stack.close()
            self.stack = None
        self.clients.clear()

    def set_teleop_enabled(self, enabled, obs=None):
        with self.lock:
            if enabled:
                self._require_centered()
            self.enabled = enabled
            self.fault = False
            self.pressed.clear()
            self.motion_references.clear()

    def rotation_modes(self):
        with self.lock:
            return {name: bool(buttons.mode_version % 2) for name, buttons in self.buttons.items()}

    def idle_inputs(self):
        with self.lock:
            fresh = time.monotonic() - self.updated_at <= 0.2
            return {name: fresh and name in self.inputs for name in ARM_NAMES}

    def _require_centered(self):
        if time.monotonic() - self.updated_at > 0.2 or not centered(self.inputs):
            raise DualSpaceMouseLinkError("Connect both SpaceMouse clients, center them and release both buttons")

    def check_health(self, require_fresh=False):
        if require_fresh:
            with self.lock:
                self._require_centered()

    def get_action(self):
        raise RuntimeError("Dual SpaceMouse requires a current robot observation")

    def action_from_observation(self, obs):
        with self.lock:
            if not self.enabled or self.fault or time.monotonic() - self.updated_at > 0.2:
                raise DualSpaceMouseLinkError("SpaceMouse input lost or stale; reconnect both clients")
            inputs = {name: (axes, held, self.pressed.get(name, 0))
                      for name, (axes, held, _) in self.commands.items()}
            mode_versions = {name: version for name, (_, _, version) in self.commands.items()}
            self.pressed.clear()

        action = {"_pose_is_rpy": True, "_cartesian_speed_mm_s": self.config.translation_speed_mm_s}
        active = []
        for name in ARM_NAMES:
            arm = self.robot.robots[name]
            arm_config = arm.config
            code, sdk_pose = arm.real_arm.get_position(is_radian=True)
            arm._check_motion_code("get_position", code)
            feedback = dict(zip((f"{name}.{key}" for key in POSE_KEYS), sdk_pose, strict=True))
            gripper = f"{name}.gripper.pos"
            if gripper in self.action_features:
                feedback[gripper] = arm._last_gripper_command
                if feedback[gripper] is None:
                    feedback[gripper] = obs[gripper]
            with self.lock:
                mode_version = mode_versions[name]
                if mode_version != self.buttons[name].mode_version:
                    action.update(feedback)
                    continue
                version, reference = self.motion_references.get(name, (None, None))
                if version != mode_version:
                    reference = tuple(sdk_pose)
                    self.motion_references[name] = (mode_version, reference)
            rotation_only = bool(mode_version % 2)
            command = target(
                name, inputs[name], feedback, arm_config, self.fps,
                position_lock=reference[:3] if rotation_only else None,
                orientation_lock=None if rotation_only else reference[3:],
                linear_speed_mm_s=min(arm_config.max_linear_velocity, self.config.translation_speed_mm_s),
                rotation_speed_deg_s=self.config.rotation_speed_deg_s,
            )
            if command is not None:
                active.append(name)
            action.update(command or feedback)
        action["_spacemouse_active_arms"] = tuple(active)
        return action
