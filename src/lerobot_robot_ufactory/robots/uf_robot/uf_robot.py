#!/usr/bin/env python

import time
import math
import logging
import struct
import numpy as np
from collections import deque
from datetime import datetime
from enum import IntEnum
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Thread, Event, Lock
from lerobot.robots import Robot
from lerobot_robot_ufactory.cameras.utils import connect_cameras, make_cameras_from_configs
from lerobot_robot_ufactory.cameras.synchronization import (
    TimestampedCameraBuffer,
    select_synchronized_samples,
)
from lerobot_robot_ufactory.devices.pika import PikaDevice
from .uf_robot_config import UFRobotConfig
from xarm.wrapper import XArmAPI
from xarm.core.utils import convert

from .local_kinematics import (
    XArm7Kinematics,
    read_xarm7_kinematics,
    rotation_to_6d,
    xarm_rpy_transform,
)


logger = logging.getLogger(__name__)

## Configurations:
INIT_SYNC_JOINT_VELOCITY_RAD = 0.2
ROBOT_RESET_SPEED_DEG = 20
TCP_Z_CLAMP_TOLERANCE_MM = 1e-3
TCP_Z_LOG_INTERVAL_S = 1.0
TCP_Z_MAX_JOINT_STEP_RAD = math.radians(10.0)
LOCAL_GUARD_MAX_ITERATIONS = 8
LOCAL_GUARD_JACOBIAN_DAMPING = 1e-6
XARM7_JOINT_LOWER_RAD = np.asarray(
    [-2 * math.pi, -2.059, -2 * math.pi, -0.19198, -2 * math.pi, -1.69297, -2 * math.pi]
)
XARM7_JOINT_UPPER_RAD = np.asarray(
    [2 * math.pi, 2.0944, 2 * math.pi, 3.927, 2 * math.pi, math.pi, 2 * math.pi]
)
TCP_30000_MIN_REPORT_SIZE = 520
# UFACTORY's TCP 30000 external-device block uses one-based bytes 737-744.
# The official Python example decodes the same complete frame at zero-based
# offset 736 as two U8 values followed by three big-endian INT16 values.
G2_EXTERNAL_REPORT_OFFSET = 736
G2_EXTERNAL_REPORT_FORMAT = ">BBhhh"
G2_EXTERNAL_REPORT_SIZE = struct.calcsize(G2_EXTERNAL_REPORT_FORMAT)
G2_EXTERNAL_REPORT_END = G2_EXTERNAL_REPORT_OFFSET + G2_EXTERNAL_REPORT_SIZE
G2_MONITOR_STARTUP_DELAY_S = 1.0
GRIPPER_POSITION_POLL_INTERVAL_S = 1 / 30


def _perf_counter_ns() -> int:
    """Use the integer clock, with a fallback for deterministic test clocks."""
    clock = getattr(time, "perf_counter_ns", None)
    if callable(clock):
        return clock()
    return round(time.perf_counter() * 1_000_000_000)

CARTESIAN_OBS_KEYS = [
    "pose.x", "pose.y", "pose.z", "pose.rx", "pose.ry", "pose.rz",
    # un-comment if you need more features below:
    # "velo.x", "velo.y", "velo.z", "velo.rx", "velo.ry", "velo.rz",
]

CARTESIAN_ACTION_KEYS = [
    "pose.x", "pose.y", "pose.z", "pose.rx", "pose.ry", "pose.rz",
]

# TCP recording for joint-controlled GELLO (record_space="tcp"/"both"). The
# rotation uses the continuous 6D representation from Zhou et al., "On the
# Continuity of Rotation Representations in Neural Networks" (CVPR 2019):
# the first two columns of the TCP rotation matrix. Unlike axis-angle it has
# no pi-flip discontinuity, so no per-frame continuity fixing is needed.
TCP_RECORD_POSE_KEYS = [
    "pose.x", "pose.y", "pose.z",
    "pose.r11", "pose.r21", "pose.r31", "pose.r12", "pose.r22", "pose.r32",
]

class GripperType(IntEnum):
    NoGripper = 0
    xArmGripper = 1
    xArmGripperG2 = 2
    BioGripperG2 = 3
    PikaGripper = 10
    RobotiqGripper = 11


@dataclass(frozen=True)
class G2ExternalDeviceReport:
    gripper_state: int
    position_mm: int
    speed_mm_s: int
    current_ma: int


@dataclass(frozen=True)
class G2CurrentSample:
    """Non-blocking snapshot of the cached Gripper G2 actual current."""

    current_ma: int | None
    sample_monotonic_s: float | None
    gripper_state: int | None
    age_s: float | None
    available: bool
    stale: bool
    reason: str | None
    error: str | None


@dataclass(frozen=True)
class TimestampedStateSample:
    """One decoded xArm RT report in the host ``perf_counter`` domain."""

    capture_monotonic_s: float
    joint_positions: tuple[float, ...]
    joint_velocities: tuple[float, ...]
    tcp_pose: tuple[float, ...]
    tcp_velocity: tuple[float, ...]
    gripper_position: float | None
    capture_monotonic_ns: int | None = None
    gripper_sample_monotonic_s: float | None = None


def _decode_g2_external_device_report(data: bytes) -> G2ExternalDeviceReport | None:
    """Decode the official TCP 30000 external-device block for Gripper G2."""
    if len(data) < G2_EXTERNAL_REPORT_END:
        return None
    gripper_type, state, position, speed, current = struct.unpack_from(
        G2_EXTERNAL_REPORT_FORMAT,
        data,
        G2_EXTERNAL_REPORT_OFFSET,
    )
    if gripper_type != GripperType.xArmGripperG2:
        return None
    return G2ExternalDeviceReport(
        gripper_state=state,
        position_mm=position,
        speed_mm_s=speed,
        current_ma=current,
    )


@dataclass
class GripperParam:
    name: str
    open_pos: int
    close_pos: int
    speed: int = 0
    force: int = 0
    gripper_norm: float = 0

    def get_grippos(self, gripper_norm):
        pos = self.open_pos + gripper_norm * (self.close_pos - self.open_pos)
        min_pos, max_pos = min(self.open_pos, self.close_pos), max(self.open_pos, self.close_pos)
        return int(min(max(min_pos, pos), max_pos))

    def get_gripper_norm(self, grippos):
        if grippos is None or not math.isfinite(float(grippos)):
            raise ValueError("Actual gripper position is unavailable or nonfinite")
        normalized = (self.open_pos - float(grippos)) / (self.open_pos - self.close_pos)
        self.gripper_norm = min(max(normalized, 0.0), 1.0)
        return self.gripper_norm


class UFRobot(Robot, Thread):

    config_class = UFRobotConfig
    name = "UFACTORY Robot"

    def __init__(self, config: UFRobotConfig, prefix='', *, prefix_camera_names=True):
        super().__init__(config)
        Thread.__init__(self)
        self.prefix = '' if not prefix else f"{prefix}."
        self.camera_prefix = self.prefix if prefix_camera_names else ""
        self.config = config
        self._dof = config.robot_dof 
        if self._dof == None or (not self._dof in (5,6,7)):
            raise ValueError(f"Please specify the correct DOF uf_robot!, got {self._dof}")
        # LeRobot uses this value in dataset metadata and policy processors.
        # The vendor name is not specific enough to distinguish xArm variants.
        self.robot_type = f"xarm{self._dof}"
        
        self._control_space = self.config.control_space
        self._record_space = self.config.record_space

        self.real_arm = None
        self._initial_point = None
        cameras_args = self.config.cameras_args or {}
        self.camera_width = cameras_args.get('w', 0)
        self.camera_height = cameras_args.get('h', 0)
        self.cameras = make_cameras_from_configs(config.cameras)
        # Photon owns its timestamped SDK queue. Every other RGB backend gets
        # a host-receipt timestamp queue after connect.
        self._rgb_sync_buffers = {}

        self._is_connected = False
        self._is_calibrated =True

        self.enable_logs = bool(getattr(config, "enable_logs", False))
        self.logs = {}

        self._cmd_cnt = 0
        self._last_gripper_command = None
        self._gripper_position_history = deque(maxlen=self.config.sync_history_size)
        self._gripper_position_stop_event = Event()
        self._gripper_position_thread = None
        self._last_gripper_command_attempt_s = float("-inf")
        self._last_logged_controller_error = 0

        self._max_joint_velocity = math.radians(self.config.max_joint_velocity)
        self._max_linear_velocity = self.config.max_linear_velocity

        self._min_tcp_z_mm = self.config.min_tcp_z_mm
        self._tcp_z_soft_floor_mm = (
            None
            if self._min_tcp_z_mm is None
            else self._min_tcp_z_mm + self.config.tcp_z_soft_margin_mm
        )
        self._local_kinematics = None
        self._local_joint_origins = None
        self._local_model_fault_count = 0
        self._last_safe_joint_target = None
        self._last_guard_path = "not_run"
        self._tcp_z_is_clamped = False
        self._tcp_z_last_log_time = 0.0
        self._tcp_z_last_error_log_time = 0.0

        self.report_stop_event = Event()
        self._rt_report_normal = False
        self._update_lock = Lock()
        self._last_rt_report_monotonic_s = None
        self._last_rt_report_monotonic_ns = None
        self._rt_state_history = deque(maxlen=self.config.sync_history_size)
        self._last_realtime_sync_timing = {}
        self._realtime_camera_frame_index = {key: 0 for key in self.cameras}
        self._gripper_current_monitor_requested = bool(config.gripper_current_monitor)
        # Actual G2 position is required even when current diagnostics are off.
        self._gripper_external_report_requested = (
            config.gripper_type == GripperType.xArmGripperG2
        )
        self._gripper_current_monitor_active = False
        self._gripper_current_monitor_error = None
        self._gripper_current_ma = None
        self._gripper_current_sample_monotonic_s = None
        self._gripper_current_state = None
        self._gripper_actual_pos_mm = None
        self._camera_cond = Condition()
        self._camera_stop_event = Event()
        self._camera_thread = None
        self._latest_camera_obs = {}
        self._latest_camera_timing = {}
        self._latest_camera_anchor_s = None
        self._camera_updated = False
        # Cartesian observations and the joint-mode TCP z guard use the
        # asynchronous RT report. TCP recording needs the RT actual joints.
        self._rt_report_required_for_control = (
            self._control_space == "cartesian"
            or self._min_tcp_z_mm is not None
            or self._record_space in ("tcp", "both")
            # A timestamped RT state is the common anchor for strict software
            # pairing during realtime recording, even in joint mode.
            or bool(self.cameras)
        )
        self._use_rt_report = (
            self._rt_report_required_for_control or self._gripper_external_report_requested
        )
        self._cart_obs_has_vel = any('velo.' in key for key in CARTESIAN_OBS_KEYS)
        self._jnt_obs_has_vel = self.config.observe_joint_vel

        self._gripper_type = self.config.gripper_type
        if self._gripper_type == GripperType.xArmGripper:
            gripper_speed = 5000 if self.config.gripper_speed < 0 else min(max(50, self.config.gripper_speed), 5000)
            gripper_force = 50 if self.config.gripper_force < 0 else self.config.gripper_force # # not support
            self._gripper_param = GripperParam('xArmGripper', open_pos=800, close_pos=0, speed=gripper_speed, force=gripper_force)
        elif self._gripper_type == GripperType.xArmGripperG2:
            speed = 50 if self.config.gripper_speed < 0 else min(max(15, self.config.gripper_speed), 225)
            gripper_speed = int(((speed * 60) / 9.88235 + 140) / 0.4)
            # Keep the SDK-facing speed in mm/s. GripperParam.speed retains
            # the original low-level register conversion used by this repo.
            self._gripper_g2_speed = speed
            gripper_force = 50 if self.config.gripper_force < 0 else min(max(1, self.config.gripper_force), 100)
            self._gripper_param = GripperParam('xArmGripperG2', open_pos=84, close_pos=0, speed=gripper_speed, force=gripper_force)
        elif self._gripper_type == GripperType.BioGripperG2:
            gripper_speed = 2000 if self.config.gripper_speed < 0 else min(max(500, self.config.gripper_speed), 4500)
            gripper_force = 100 if self.config.gripper_force < 0 else min(max(1, self.config.gripper_force), 100)
            self._gripper_param = GripperParam('BioGripperG2', open_pos=150, close_pos=71, speed=gripper_speed, force=gripper_force)
        elif self._gripper_type == GripperType.PikaGripper:
            self.pika_device = PikaDevice(2, pika_gripper_port=self.config.gripper_port)
            self.pika_gripper = self.pika_device.pika_gripper
            logger = logging.getLogger('pika.gripper')
            logger.setLevel(logging.WARNING)
            gripper_speed = 0 if self.config.gripper_speed < 0 else self.config.gripper_speed # not support
            gripper_force = 0 if self.config.gripper_force < 0 else self.config.gripper_force # not support
            self._gripper_param = GripperParam('PikaGripper', open_pos=100, close_pos=0, speed=gripper_speed, force=gripper_force)
        elif self._gripper_type == GripperType.RobotiqGripper:
            gripper_speed = 255 if self.config.gripper_speed < 0 else min(max(1, self.config.gripper_speed), 255)
            gripper_force = 255 if self.config.gripper_force < 0 else min(max(1, self.config.gripper_force), 255)
            self._gripper_param = GripperParam('RobotiqGripper', open_pos=0, close_pos=0xFF, speed=gripper_speed, force=gripper_force)
        else: # no gripper or not support
            self._gripper_type = 0
            self._gripper_param = GripperParam('NoGripper', open_pos=0, close_pos=0, speed=0, force=0)

    @property
    def _robot_state_features(self)-> dict:
        if self._record_space in ("tcp", "both"):
            # Joint-controlled GELLO recording saved (also) as FK-converted TCP poses.
            state_features = {}
            if self._record_space == "both":
                state_features.update({f"{self.prefix}J{motor}.pos": float for motor in range(1, self._dof+1)})
                if self._jnt_obs_has_vel:
                    state_features.update({f"{self.prefix}J{motor}.vel": float for motor in range(1, self._dof+1)})
            state_features.update({f"{self.prefix}{key}": float for key in TCP_RECORD_POSE_KEYS})
            if self._gripper_type > GripperType.NoGripper:
                state_features.update({f"{self.prefix}gripper.pos": float})
        elif self._control_space == "joint":
            state_features = {f"{self.prefix}J{motor}.pos": float for motor in range(1, self._dof+1)}
            if self._jnt_obs_has_vel:
                state_features.update({f"{self.prefix}J{motor}.vel": float for motor in range(1, self._dof+1)})
            if self._gripper_type > GripperType.NoGripper:
                state_features.update({f"{self.prefix}gripper.pos": float})
        elif self._control_space == "cartesian":
            state_features = {f"{self.prefix}{key}": float for key in CARTESIAN_OBS_KEYS}
            if self._gripper_type > GripperType.NoGripper:
                state_features.update({f"{self.prefix}gripper.pos": float})
        else:
            raise ValueError(f"Please check the given control space of uf_robot! got {self._control_space}")
        return state_features

    @property
    # CHECK!! channel first or last?
    def _cam_features(self) -> dict:
        cam_ft = {}
        for cam_key, cam in self.cameras.items():
            camera_width = self.camera_width if self.camera_width != 0 else cam.width
            camera_height = self.camera_height if self.camera_height != 0 else cam.height
            cam_ft[f"{self.camera_prefix}{cam_key}"] = (camera_height, camera_width, 3)
        return cam_ft

    @property
    def tactile_observation_features(self) -> dict[str, dict]:
        """Non-image Photon features written alongside each RGB observation.

        These are already in LeRobot dataset-feature form. Keeping them out of
        ``observation_features`` prevents the generic feature builder from
        mistaking a ``(rows, cols, 3)`` displacement field for an image.
        """
        features = {}
        for camera_key, camera in self.cameras.items():
            if not getattr(camera, "saves_marker_motion_3d", False):
                continue
            base_key = f"observation.{self.camera_prefix}{camera_key}"
            features[f"{base_key}.{camera.motion_3d_feature_key}"] = {
                "dtype": "float32",
                "shape": (
                    camera.config.marker_rows,
                    camera.config.marker_cols,
                    3,
                ),
                "names": None,
            }
            features[f"{base_key}.sensor_timestamp"] = {
                # SDK 2.1 returns Unix seconds (~1e9); float32 loses seconds
                # of precision and cannot represent per-frame timestamps.
                "dtype": "float64",
                "shape": (1,),
                "names": None,
            }
        return features

    @property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._robot_state_features, **self._cam_features}

    @property
    def action_features(self)-> dict:
        if self._record_space in ("tcp", "both"):
            # Joint-controlled GELLO recording saved (also) as FK-converted TCP poses.
            action_ft = {}
            if self._record_space == "both":
                action_ft.update({f"{self.prefix}J{motor}.pos": float for motor in range(1, self._dof+1)})
            action_ft.update({f"{self.prefix}{key}": float for key in TCP_RECORD_POSE_KEYS})
        elif self._control_space == "joint":
            action_ft = {f"{self.prefix}J{motor}.pos": float for motor in range(1, self._dof+1)}
        elif self._control_space == "cartesian":
            action_ft = {f"{self.prefix}{key}": float for key in CARTESIAN_ACTION_KEYS}
        else:
            raise ValueError(f"Please check the given control space of uf_robot! got {self._control_space}")
        # Consider adding velocity configuration ??
        if self._gripper_type > GripperType.NoGripper:
            action_ft.update({f"{self.prefix}gripper.pos": float})
        return action_ft

    def _needs_local_kinematics(self) -> bool:
        return self._min_tcp_z_mm is not None or self._record_space in ("tcp", "both")

    def connect(self, calibrate: bool = True, *, defer_motion: bool = False,
                from_current_pose: bool = False, motion_prepare=None) -> None:
        if self._needs_local_kinematics():
            self._local_joint_origins = read_xarm7_kinematics(self.config.robot_ip)
        self.real_arm = XArmAPI(self.config.robot_ip)
        time.sleep(0.2)
        self._is_connected = self.real_arm.connected
        if not self._is_connected:
            print(f"UF Robot connection Failed, please check the hardware availability at ip: {self.config.robot_ip}")
            raise ConnectionError()

        if not self._dof == self.real_arm.axis:
            print(f"[ERROR: ] Real Robot DOF({self.real_arm.axis}) does not match configuration ({self._dof})!")
            self._is_connected = False
            raise ConnectionError()

        code, initial_point = self.real_arm.get_initial_point()
        if code != 0:
            raise RuntimeError(f"get_initial_point failed, code={code}")
        if initial_point is None or len(initial_point) < self._dof:
            raise RuntimeError(f"Invalid initial point returned by xArm: {initial_point}")
        self._initial_point = list(initial_point[:self._dof])

        if self._needs_local_kinematics():
            self._initialize_local_kinematics()

        connect_cameras(self.cameras)

        self._start_camera_streams()

        # if self._gripper_type == GripperType.PikaGripper:
        #     if not self.pika_gripper.connect():
        #         print('Could not connect to pika gripper.')
        #         raise ConnectionError()

        if from_current_pose:
            # Cancel queued arm targets before enabling the gripper. Never run
            # normal configure/reset, which changes the arm streaming mode.
            # Retained sessions supply a cancellation-locked preparation call,
            # so a stop during camera connection cannot later re-enable the arm.
            (motion_prepare or self.prepare_current_pose)()
            self._configure_gripper(move_to_open=False)
            self._configure_g2_current_monitor()
            self._start_gripper_position_reader_if_needed()
            self._start_rt_report_thread_if_needed()
        elif self.config.manual_mode:
            self.configure()
        elif defer_motion:
            self.configure(move_gripper_to_open=False)
        else:
            self.reset_to_initial()
        # reset_to_initial clears any pre-existing controller error before
        # configuring APIs that may otherwise be rejected with code 1.
        if self.config.controller_safety_boundary:
            self._configure_controller_safety_boundary()
        if self._min_tcp_z_mm is not None and (self.config.manual_mode or defer_motion):
            self._initialize_tcp_z_guard()
        if calibrate:  
            self.calibrate()

        self.real_arm.set_linear_spd_limit_factor(2.0)
        if defer_motion:
            self._check_motion_code('web standby set_state(3)', self.real_arm.set_state(3))

        self._is_connected = True

    def _start_camera_streams(self) -> None:
        self._start_rgb_sync_buffers()
        if self.cameras:
            self._camera_stop_event.clear()
            self._camera_thread = Thread(
                target=self._camera_read_worker, daemon=True, name="uf-camera-worker",
            )
            self._camera_thread.start()

    def suspend_cameras(self, keys) -> None:
        """Release layout RGB devices while keeping the arm and Photon alive."""
        self._camera_stop_event.set()
        with self._camera_cond:
            self._camera_cond.notify_all()
        thread = self._camera_thread
        if thread is not None:
            thread.join(timeout=3)
            if thread.is_alive():
                raise RuntimeError("Camera reader did not stop; RGB devices were not released")
        self._camera_thread = None
        self._stop_rgb_sync_buffers()
        for key in keys:
            camera = self.cameras[key]
            if camera.is_connected:
                camera.disconnect()
        with self._camera_cond:
            self._latest_camera_obs = {}
            self._latest_camera_timing = {}
            self._latest_camera_anchor_s = None
            self._camera_updated = False

    def resume_cameras(self, keys) -> None:
        """Reconnect released RGB devices without reconnecting the arm/Photon."""
        connect_cameras({key: self.cameras[key] for key in keys
                         if not self.cameras[key].is_connected})
        if not all(camera.is_connected for camera in self.cameras.values()):
            raise ConnectionError("A retained camera disconnected; exit the evaluation session and reconnect")
        self._start_camera_streams()

    def _start_rgb_sync_buffers(self) -> None:
        """Timestamp every non-Photon RGB stream in a dedicated reader.

        Once started, these buffers are the only callers of ``async_read`` for
        regular RGB backends. This preserves their new-frame semantics and
        timestamps each fresh frame when ``async_read`` returns it to the host.
        """
        self._stop_rgb_sync_buffers()
        try:
            for camera_key, camera in self.cameras.items():
                if hasattr(camera, "sync_samples"):
                    continue
                buffer = TimestampedCameraBuffer(
                    camera,
                    history_size=self.config.sync_history_size,
                )
                buffer.start()
                self._rgb_sync_buffers[camera_key] = buffer
        except BaseException:
            self._stop_rgb_sync_buffers()
            raise

    def _stop_rgb_sync_buffers(self) -> None:
        buffers = tuple(self._rgb_sync_buffers.values())
        self._rgb_sync_buffers.clear()
        errors = []
        for buffer in buffers:
            try:
                buffer.stop()
            except BaseException as exc:
                errors.append(exc)
        if errors:
            raise errors[0]

    def _read_synchronized_cameras(self, target_monotonic_s: float) -> dict:
        sources = {
            key: camera if hasattr(camera, "sync_samples") else self._rgb_sync_buffers[key]
            for key, camera in self.cameras.items()
        }
        # Photon has an independent action-interval API and is not fed through
        # the ordinary RGB joint selector. Its single dataset image remains a
        # causal compatibility view; the full interval is saved separately.
        rgb_sources = {
            key: source for key, source in sources.items()
            if not hasattr(self.cameras[key], "samples_between")
        }
        selected = select_synchronized_samples(
            rgb_sources,
            target_monotonic_s,
            self.config.sync_max_skew_ms,
            self.config.sync_pair_max_skew_ms,
            self.config.sync_wait_ms,
        )
        for key, source in sources.items():
            if not hasattr(self.cameras[key], "samples_between"):
                continue
            sample, _age_ms = source.latest_before_sample(
                target_monotonic_s,
                self.config.sync_max_skew_ms,
                self.config.sync_wait_ms,
            )
            selected[key] = sample
        result = {}
        for key, sample in selected.items():
            if sample.capture_monotonic_s > target_monotonic_s:
                raise AssertionError(
                    f"Future camera sample selected for {key}: "
                    f"{sample.capture_monotonic_s:.9f} > {target_monotonic_s:.9f}"
                )
            frame, timing = sources[key].export_sync_sample(sample)
            signed_offset_ms = (sample.capture_monotonic_s - target_monotonic_s) * 1_000
            timing.update(
                sync_target_monotonic_s=target_monotonic_s,
                sync_offset_ms=abs(signed_offset_ms),
                sync_signed_offset_ms=signed_offset_ms,
            )
            timing["camera_stream_name"] = f"{self.camera_prefix}{key}"
            if hasattr(self.cameras[key], "samples_between"):
                timing["tactile_stream_name"] = f"{self.camera_prefix}{key}"
            result[key] = frame, timing
        return result

    def tactile_stream_names(self) -> tuple[str, ...]:
        """Return raw tactile sidecar names, including a multi-arm prefix."""
        return tuple(
            f"{self.camera_prefix}{key}"
            for key, camera in self.cameras.items()
            if hasattr(camera, "samples_between")
        )

    def get_tactile_samples_between(
        self,
        start_monotonic_s: float,
        end_monotonic_s: float,
    ) -> dict[str, tuple]:
        """Return each tactile sensor's independent ``(start, end]`` window."""
        result = {}
        for key, camera in self.cameras.items():
            if hasattr(camera, "samples_between"):
                result[f"{self.camera_prefix}{key}"] = camera.samples_between(
                    start_monotonic_s,
                    end_monotonic_s,
                    self.config.sync_wait_ms,
                )
        return result

    def latest_state_before(
        self,
        target_monotonic_s: float,
        max_age_ms: float | None = None,
    ) -> TimestampedStateSample:
        """Return the latest xArm RT state at/before a host-clock anchor."""
        limit_ms = self.config.sync_max_skew_ms if max_age_ms is None else max_age_ms
        if not math.isfinite(target_monotonic_s) or target_monotonic_s < 0:
            raise ValueError("state target timestamp must be finite and non-negative")
        if not math.isfinite(limit_ms) or limit_ms < 0:
            raise ValueError("state max age must be finite and non-negative")
        with self._update_lock:
            sample = next(
                (
                    item
                    for item in reversed(self._rt_state_history)
                    if item.capture_monotonic_s <= target_monotonic_s
                ),
                None,
            )
        if sample is None:
            raise TimeoutError("No causal xArm RT state at or before the action anchor")
        age_ms = (target_monotonic_s - sample.capture_monotonic_s) * 1_000
        if age_ms > limit_ms:
            raise TimeoutError(
                f"Latest causal xArm RT state is {age_ms:.3f} ms old; "
                f"limit is {limit_ms:.3f} ms"
            )
        if sample.capture_monotonic_s > target_monotonic_s:
            raise AssertionError("Future xArm RT state selected")
        return sample

    def _camera_read_worker(self) -> None:
        """Prefetch synchronized camera frames and resize them off the control loop."""
        logger.info("Camera async reader thread started")
        last_anchor_s = None
        last_frame_times = None
        try:
            while not self._camera_stop_event.is_set():
                anchor_s = self._last_rt_report_monotonic_s
                if anchor_s is None:
                    anchor_s = time.perf_counter()
                if last_anchor_s is not None and anchor_s <= last_anchor_s:
                    self._camera_stop_event.wait(0.001)
                    continue

                try:
                    synchronized_cameras = self._read_synchronized_cameras(anchor_s)
                    obs_dict = {}
                    camera_timing = {}
                    before_cameras_s = time.perf_counter()
                    frame_times = []
                    for camera_key, camera in self.cameras.items():
                        frame, sample_timing = synchronized_cameras[camera_key]
                        frame_times.append(sample_timing["capture_monotonic_s"])
                        shape = frame.shape
                        if (
                            self.camera_height > 0 and self.camera_height != shape[0]
                        ) or (
                            self.camera_width > 0 and self.camera_width != shape[1]
                        ):
                            import cv2

                            width = self.camera_width if self.camera_width != 0 else shape[1]
                            height = self.camera_height if self.camera_height != 0 else shape[0]
                            frame = cv2.resize(
                                frame, (width, height), interpolation=cv2.INTER_AREA
                            )

                        obs_dict[f"{self.camera_prefix}{camera_key}"] = frame
                        if getattr(camera, "saves_marker_motion_3d", False):
                            motion_key = camera.motion_3d_feature_key
                            obs_dict[f"{self.camera_prefix}{camera_key}.{motion_key}"] = (
                                sample_timing[motion_key]
                            )
                            obs_dict[f"{self.camera_prefix}{camera_key}.sensor_timestamp"] = (
                                sample_timing["sensor_timestamp_s"]
                            )
                        camera_timing[camera_key] = {
                            "frame_index": self._realtime_camera_frame_index[camera_key],
                            "read_start_s": before_cameras_s,
                            "read_end_s": time.perf_counter(),
                            **sample_timing,
                        }
                        self._realtime_camera_frame_index[camera_key] += 1

                    self._validate_camera_pair_skew(camera_timing)
                    frame_times = tuple(frame_times)
                    if frame_times == last_frame_times:
                        last_anchor_s = anchor_s
                        self._camera_stop_event.wait(0.001)
                        continue
                    with self._camera_cond:
                        self._latest_camera_obs = obs_dict
                        self._latest_camera_timing = camera_timing
                        self._latest_camera_anchor_s = anchor_s
                        self._camera_updated = True
                        self._camera_cond.notify_all()
                    last_anchor_s = anchor_s
                    last_frame_times = frame_times
                except TimeoutError:
                    last_anchor_s = anchor_s
                except Exception:
                    logger.exception("Camera async reader error")
                    self._camera_stop_event.wait(0.01)
        finally:
            with self._camera_cond:
                self._camera_cond.notify_all()
            logger.info("Camera async reader thread stopped")

    def _validate_camera_pair_skew(self, camera_timing: dict) -> None:
        """Reject a frame if any saved visual samples exceed the pair bound."""
        capture_times = [
            timing["capture_monotonic_s"]
            for timing in camera_timing.values()
            if "capture_monotonic_s" in timing
        ]
        if len(capture_times) < 2:
            return

        pair_skew_ms = (max(capture_times) - min(capture_times)) * 1_000
        if pair_skew_ms > self.config.sync_pair_max_skew_ms:
            raise TimeoutError(
                "Visual-stream pair skew is "
                f"{pair_skew_ms:.3f} ms; limit is "
                f"{self.config.sync_pair_max_skew_ms:.3f} ms"
            )
        for timing in camera_timing.values():
            if "capture_monotonic_s" in timing:
                timing["pair_skew_ms"] = pair_skew_ms

    def prepare_current_pose(self) -> None:
        """Leave teaching mode and hold the current arm pose without any pose target."""
        if not self._is_connected or self.real_arm is None:
            raise ConnectionError("UF Robot is not connected")
        if self.real_arm.error_code:
            raise RuntimeError("Clear the controller fault before starting gripper evaluation")
        if self._gripper_type not in (GripperType.xArmGripper, GripperType.xArmGripperG2):
            raise ValueError("Closed-loop diagnostics requires an xArm gripper with measured position feedback")
        # state=4 cancels old queued targets; set_state(0) must never resume them.
        self._check_motion_code("current-pose stop", self.real_arm.set_state(4))
        self._check_motion_code("current-pose mode", self.real_arm.set_mode(0))
        self._check_motion_code("current-pose enable", self.real_arm.motion_enable(enable=True))
        self._check_motion_code("current-pose ready", self.real_arm.set_state(0))
        self._last_gripper_command = None

    def prepare_policy_from_current(self) -> None:
        """Enable policy control at the operator's pose; never reset or close first."""
        self.prepare_current_pose()  # Cancels any old queue without a pose target.
        self._initialize_tcp_z_guard()
        mode = 7 if self._control_space == "cartesian" else 6
        self._check_motion_code("diagnostic policy mode", self.real_arm.set_mode(mode))
        self._check_motion_code("diagnostic policy ready", self.real_arm.set_state(0))
        # Avoid a blocking first arm command delaying the first gripper command.
        # The existing reduced speed for the first 20 joint commands still applies.
        self._cmd_cnt = 1

    def get_motion_observation(self) -> dict:
        """Read timestamped arm/gripper telemetry from RT cache, without cameras or RPCs."""
        now = time.perf_counter()
        sample = self.latest_state_before(now)
        gripper = sample.gripper_position
        gripper_time = sample.gripper_sample_monotonic_s
        if gripper_time is None:
            gripper_time = sample.capture_monotonic_s
        if gripper is None or not math.isfinite(gripper):
            raise TimeoutError("Actual gripper feedback is unavailable")
        if not 0 <= (now - gripper_time) * 1000 <= self.config.sync_max_skew_ms:
            raise TimeoutError("Actual gripper feedback is stale")
        return {**{f'{self.prefix}J{i+1}.pos': value for i, value in enumerate(sample.joint_positions)},
                f'{self.prefix}gripper.pos': float(gripper),
                '_state_sample_monotonic_s': sample.capture_monotonic_s,
                '_gripper_sample_monotonic_s': gripper_time}

    def get_action_diagnostics(self) -> dict:
        """SDK acceptance/skip results, not a claim that a target was reached."""
        return dict(arm=dict(getattr(self, '_last_arm_dispatch', {})),
                    gripper=dict(getattr(self, '_last_gripper_dispatch', {})),
                    gripper_last_sent=self._last_gripper_command)

    def pause_motion(self) -> None:
        """Pause controller motion and cancel any active gripper target."""
        if not self._is_connected or self.real_arm is None:
            return
        code = self.real_arm.set_state(3)
        self._check_motion_code('web pause set_state(3)', code)
        if self._gripper_type in (GripperType.xArmGripper, GripperType.xArmGripperG2):
            self.stop_gripper_at_current_position()

    def open_gripper(self) -> None:
        """Wait for the configured gripper to open before resetting the arm."""
        if not self._is_connected or self.real_arm is None:
            raise ConnectionError("UF Robot is not connected")
        if self._gripper_type > GripperType.NoGripper:
            self._configure_gripper(move_to_open=True)

    def reset_to_initial(self, cancel_check=None) -> None:
        """Open the gripper successfully, then move to the SDK initial pose."""
        if not self._is_connected or self.real_arm is None:
            raise ConnectionError("UF Robot is not connected")
        if self._initial_point is None:
            raise RuntimeError("xArm initial point has not been loaded")
        if cancel_check is not None and cancel_check():
            self.pause_motion()
            raise InterruptedError("Reset cancelled before motion")

        code = self.real_arm.motion_enable(enable=True)
        self._check_motion_code("motion_enable", code)
        code = self.real_arm.clean_error()
        self._check_motion_code("clean_error", code)
        code = self.real_arm.set_mode(0)
        self._check_motion_code("set_mode(0)", code)
        code = self.real_arm.set_state(0)
        self._check_motion_code("set_state(0)", code)
        if cancel_check is not None and cancel_check():
            self.pause_motion()
            raise InterruptedError("Reset cancelled before opening the gripper")
        self.open_gripper()
        if cancel_check is not None and cancel_check():
            self.pause_motion()
            raise InterruptedError("Reset cancelled after opening the gripper")
        code = self.real_arm.set_servo_angle(
            angle=self._initial_point,
            speed=ROBOT_RESET_SPEED_DEG,
            is_radian=False,
            wait=cancel_check is None,
        )
        if code != 0:
            raise RuntimeError(f"Failed to move to xArm initial point, code={code}")
        if cancel_check is not None:
            deadline = time.monotonic() + 60.0
            stable = 0
            while stable < 3:
                if cancel_check():
                    self.pause_motion()
                    raise InterruptedError("Web reset interrupted by disconnect")
                code, angles = self.real_arm.get_servo_angle(is_radian=False)
                self._check_motion_code("reset feedback", code)
                arrived = np.max(np.abs(np.asarray(angles[:self._dof]) -
                    np.asarray(self._initial_point[:self._dof]))) < 0.5
                stable = stable + 1 if arrived else 0
                if time.monotonic() >= deadline:
                    self.pause_motion()
                    raise TimeoutError("Web reset did not reach the initial pose")
                time.sleep(0.05)

        self.configure(move_gripper_to_open=False)
        if self._min_tcp_z_mm is not None:
            self._initialize_tcp_z_guard()

    def _initialize_tcp_z_guard(self) -> None:
        """Initialize guard state from the robot's current physical target."""
        if self._min_tcp_z_mm is None or self.real_arm is None:
            return

        code, states = self.real_arm.get_joint_states(is_radian=True, num=1)
        if code != 0 or not states or len(states[0]) < self._dof:
            raise RuntimeError(f"Unable to initialize TCP z guard from joint state, code={code}")
        target = np.asarray(states[0][:self._dof], dtype=np.float64)
        if not np.all(np.isfinite(target)):
            raise RuntimeError("Unable to initialize TCP z guard from non-finite joint state")
        self._last_safe_joint_target = target
        if self._local_kinematics is None:
            raise RuntimeError("Local xArm7 kinematics has not been initialized")
        current_z = float(self._local_kinematics.tcp_position(target)[2])
        if current_z < self._min_tcp_z_mm:
            raise RuntimeError(
                f"Current TCP z {current_z:.2f} mm is below the hard floor "
                f"{self._min_tcp_z_mm:.2f} mm"
            )
        self._tcp_z_is_clamped = False
        self._tcp_z_last_log_time = 0.0
        self._tcp_z_last_error_log_time = 0.0

    def _controller_pose_offset(self, name: str) -> np.ndarray:
        pose = np.asarray(getattr(self.real_arm, name), dtype=np.float64)
        if pose.shape != (6,) or not np.all(np.isfinite(pose)):
            raise RuntimeError(f"Controller returned an invalid {name}: {pose}")
        if not self.real_arm.default_is_radian:
            pose[3:6] = np.radians(pose[3:6])
        return pose

    def _initialize_local_kinematics(self) -> None:
        if self._local_joint_origins is None:
            raise RuntimeError("xArm7 calibration parameters were not loaded")
        code, states = self.real_arm.get_joint_states(is_radian=True, num=1)
        if code != 0 or not states or len(states[0]) < 7:
            raise RuntimeError(f"Unable to validate local kinematics from joint state, code={code}")
        current = np.asarray(states[0][:7], dtype=np.float64)
        world_offset = self._controller_pose_offset("world_offset")
        chain_kinematics = XArm7Kinematics(
            self._local_joint_origins,
            world_offset=world_offset,
        )
        code, current_pose = self.real_arm.get_forward_kinematics(
            current.tolist(), input_is_radian=True, return_is_radian=True
        )
        if code != 0 or current_pose is None or len(current_pose) < 6:
            raise RuntimeError(f"Controller FK failed while identifying its TCP endpoint, code={code}")
        controller_transform = xarm_rpy_transform(current_pose[:6])
        endpoint_transform = (
            np.linalg.inv(chain_kinematics.forward_matrix(current)) @ controller_transform
        )
        self._local_kinematics = XArm7Kinematics(
            self._local_joint_origins,
            world_offset=world_offset,
            end_transform=endpoint_transform,
        )

        current_z = float(self._local_kinematics.tcp_position(current)[2])
        if self._min_tcp_z_mm is not None and current_z < self._min_tcp_z_mm:
            raise RuntimeError(
                f"Current TCP z {current_z:.2f} mm is below the configured hard floor "
                f"{self._min_tcp_z_mm:.2f} mm"
            )
        validation_points = [current.copy(), current.copy()]
        validation_points[0][1] = np.clip(
            validation_points[0][1] + 0.05,
            XARM7_JOINT_LOWER_RAD[1],
            XARM7_JOINT_UPPER_RAD[1],
        )
        validation_points[1][3] = np.clip(
            validation_points[1][3] + 0.05,
            XARM7_JOINT_LOWER_RAD[3],
            XARM7_JOINT_UPPER_RAD[3],
        )
        for joints in validation_points:
            code, pose = self.real_arm.get_forward_kinematics(
                joints.tolist(), input_is_radian=True, return_is_radian=True
            )
            if code != 0 or pose is None or len(pose) < 3:
                raise RuntimeError(f"Controller FK failed during local model validation, code={code}")
            local_position = self._local_kinematics.tcp_position(joints)
            error_mm = float(np.linalg.norm(local_position - np.asarray(pose[:3], dtype=np.float64)))
            if not math.isfinite(error_mm) or error_mm > self.config.local_kinematics_max_error_mm:
                raise RuntimeError(
                    f"Local kinematics differs from controller FK by {error_mm:.3f} mm "
                    f"(limit {self.config.local_kinematics_max_error_mm:.3f} mm)"
                )

    @staticmethod
    def _motion_code(code):
        return code[0] if isinstance(code, (tuple, list)) else code

    def _configure_controller_safety_boundary(self) -> None:
        floor = int(math.ceil(self._min_tcp_z_mm))
        boundary = [9999, -9999, 9999, -9999, 9999, floor]
        code = self._motion_code(self.real_arm.set_reduced_tcp_boundary(boundary))
        self._check_motion_code("set_reduced_tcp_boundary", code)
        code = self._motion_code(self.real_arm.set_fence_mode(True))
        self._check_motion_code("set_fence_mode(True)", code)

        code, states = self.real_arm.get_reduced_states(is_radian=True)
        self._check_motion_code("get_reduced_states", code)
        if len(states) < 2 or list(map(int, states[1][:6])) != boundary:
            raise RuntimeError(f"Controller safety boundary readback mismatch: {states}")
        if len(states) >= 6 and not bool(states[5]):
            raise RuntimeError("Controller fence mode did not remain enabled")

    def _log_tcp_z_clamp(self, clamped: bool, requested_z: float | None = None) -> None:
        """Log clamp state changes while avoiding per-cycle console spam."""
        now = time.monotonic()
        if clamped:
            should_log = not self._tcp_z_is_clamped or now - self._tcp_z_last_log_time >= TCP_Z_LOG_INTERVAL_S
            if should_log:
                logger.warning(
                    "TCP z safety clamp active: requested %.2f mm, limiting to %.2f mm",
                    requested_z if requested_z is not None else float("nan"),
                    self._min_tcp_z_mm,
                )
                self._tcp_z_last_log_time = now
        elif self._tcp_z_is_clamped:
            logger.info("TCP z safety clamp released")
        self._tcp_z_is_clamped = clamped

    def _log_tcp_z_guard_error(self, message: str) -> None:
        now = time.monotonic()
        if now - self._tcp_z_last_error_log_time >= TCP_Z_LOG_INTERVAL_S:
            logger.error("TCP z safety guard rejected target: %s", message)
            self._tcp_z_last_error_log_time = now

    def _guard_joint_target(self, command: list[float], *, hold_first_six: bool = False) -> np.ndarray | None:
        """Project a joint update onto the local TCP-height constraint."""
        desired = np.asarray(command, dtype=np.float64)
        fallback = self._last_safe_joint_target
        try:
            if self._local_kinematics is None:
                raise RuntimeError("local kinematics is unavailable")
            if not self._local_model_matches_rt():
                self._last_guard_path = "model_fault"
                return None if hold_first_six or fallback is None else np.asarray(fallback, dtype=np.float64).copy()
            if desired.shape != (7,) or not np.all(np.isfinite(desired)):
                raise ValueError("joint target has invalid shape or contains NaN/Inf")
            if fallback is None:
                raise RuntimeError("last safe joint target is unavailable")

            previous = np.asarray(fallback, dtype=np.float64)
            if previous.shape != (7,) or not np.all(np.isfinite(previous)):
                raise RuntimeError("last safe joint target is invalid")
            delta = (desired - previous + math.pi) % (2 * math.pi) - math.pi
            delta = np.clip(delta, -TCP_Z_MAX_JOINT_STEP_RAD, TCP_Z_MAX_JOINT_STEP_RAD)
            candidate = np.clip(previous + delta, XARM7_JOINT_LOWER_RAD, XARM7_JOINT_UPPER_RAD)
            if hold_first_six:
                # Keyboard wrist turns must never project a height violation
                # onto J1-J6. Keep their measured anchor exactly, or reject.
                if np.any(desired < XARM7_JOINT_LOWER_RAD) or np.any(desired > XARM7_JOINT_UPPER_RAD):
                    raise ValueError("Keyboard J7 target exceeds joint limits")
                candidate[:6] = desired[:6]
            soft_floor = float(self._tcp_z_soft_floor_mm)

            requested_z = float(self._local_kinematics.tcp_position(candidate)[2])
            if requested_z >= soft_floor:
                self._last_guard_path = "local_safe"
                self._last_safe_joint_target = candidate.copy()
                self._log_tcp_z_clamp(False)
                return candidate

            if hold_first_six:
                self._last_guard_path = "keyboard_j7_hold"
                self._log_tcp_z_clamp(True, requested_z)
                return None

            projected = candidate
            for _ in range(LOCAL_GUARD_MAX_ITERATIONS):
                z_value, jacobian_z = self._local_kinematics.tcp_z_and_jacobian(projected)
                error = soft_floor - z_value
                if error <= TCP_Z_CLAMP_TOLERANCE_MM:
                    break
                norm_sq = float(jacobian_z @ jacobian_z)
                if not math.isfinite(norm_sq) or norm_sq < 1e-10:
                    raise RuntimeError("TCP-height Jacobian is singular")
                projected = projected + jacobian_z * error / (
                    norm_sq + LOCAL_GUARD_JACOBIAN_DAMPING
                )
                projected = np.clip(projected, XARM7_JOINT_LOWER_RAD, XARM7_JOINT_UPPER_RAD)

            projected_delta = (projected - previous + math.pi) % (2 * math.pi) - math.pi
            max_delta = float(np.max(np.abs(projected_delta)))
            if max_delta > TCP_Z_MAX_JOINT_STEP_RAD:
                projected = previous + projected_delta * (TCP_Z_MAX_JOINT_STEP_RAD / max_delta)

            projected_z = float(self._local_kinematics.tcp_position(projected)[2])
            if projected_z < soft_floor - TCP_Z_CLAMP_TOLERANCE_MM:
                # The linearized correction can overshoot near high curvature.
                # Backtrack toward the known-safe previous command without an RPC.
                accepted = None
                for alpha in np.linspace(0.875, 0.0, 8):
                    trial = previous + alpha * (projected - previous)
                    if float(self._local_kinematics.tcp_position(trial)[2]) >= soft_floor:
                        accepted = trial
                        break
                if accepted is None:
                    self._last_guard_path = "local_hold"
                    self._log_tcp_z_clamp(True, requested_z)
                    return previous.copy()
                projected = accepted

            self._last_guard_path = "local_projected"
            self._last_safe_joint_target = projected.copy()
            self._log_tcp_z_clamp(True, requested_z)
            return projected
        except Exception as exc:
            self._last_guard_path = "local_hold"
            self._log_tcp_z_guard_error(str(exc))
            return None if hold_first_six or fallback is None else np.asarray(fallback, dtype=np.float64).copy()

    def _local_model_matches_rt(self) -> bool:
        """Compare co-timed RT joint/TCP feedback without making an SDK request."""
        if not getattr(self, "_rt_report_normal", False):
            return True
        with self._update_lock:
            joints = np.asarray(self.rt_actual_joint_pos, dtype=np.float64).copy()
            reported = np.asarray(self.rt_actual_tcp_pose[:3], dtype=np.float64).copy()
        try:
            local = self._local_kinematics.tcp_position(joints)
            error_mm = float(np.linalg.norm(local - reported))
            limit = float(self.config.local_kinematics_max_error_mm)
            if getattr(self, "enable_logs", True):
                self.logs["local_kinematics_error_mm"] = error_mm
            if math.isfinite(error_mm) and error_mm <= limit:
                self._local_model_fault_count = 0
                return True
        except Exception as exc:
            self._log_tcp_z_guard_error(f"RT model validation failed: {exc}")
        self._local_model_fault_count += 1
        if self._local_model_fault_count >= 3:
            self._log_tcp_z_guard_error(
                f"local/RT TCP mismatch persisted for {self._local_model_fault_count} frames"
            )
            return False
        return True

    def configure(self, *, move_gripper_to_open: bool = True) -> None:
        self.real_arm.motion_enable()
        self.real_arm.clean_error()
        self.real_arm.set_mode(0)  # set to idle mode
        self.real_arm.set_state(0)  # set to start state
        time.sleep(0.5)

        _, err_warn = self.real_arm.get_err_warn_code()
        if err_warn[0] != 0:
            raise RuntimeError(f"Failed to set correct state to UF robot! Controller Error code: {err_warn[0]} !")

        if self._gripper_type > GripperType.NoGripper:
            self._configure_gripper(move_to_open=move_gripper_to_open and not self.config.manual_mode)
        self._configure_g2_current_monitor()
        self._start_gripper_position_reader_if_needed()

        if self.config.manual_mode:
            if self.config.teach_sensitivity is not None:
                code = self.real_arm.set_teach_sensitivity(self.config.teach_sensitivity)
                if code != 0:
                    raise RuntimeError(f"set_teach_sensitivity failed, code={code}")

            code = self.real_arm.set_mode(2)
            if code != 0:
                raise RuntimeError(f"set_mode(2) failed, code={code}")
            code = self.real_arm.set_state(0)
            if code != 0:
                raise RuntimeError(f"set_state(0) failed, code={code}")

            _, err_warn = self.real_arm.get_err_warn_code()
            if err_warn[0] != 0:
                raise RuntimeError(
                    f"Failed to set manual mode for UF robot! Controller Error code: {err_warn[0]} !"
                )
            if self._gripper_current_monitor_active:
                self._start_rt_report_thread_if_needed()
                time.sleep(0.2)
            return

        if self._control_space == "joint":
            code = self.real_arm.set_mode(self.config.joint_command_mode)
            if code != 0:
                raise RuntimeError(f"set_mode({self.config.joint_command_mode}) failed, code={code}")
        elif self._control_space == "cartesian":
            self._check_motion_code("set_mode(7)", self.real_arm.set_mode(7))
        else:
            raise ValueError(f"Please check the given control space of uf_robot! got {self._control_space}")

        self._check_motion_code("set_state(0)", self.real_arm.set_state(0))

        _, err_warn = self.real_arm.get_err_warn_code()
        if err_warn[0] != 0:
            raise RuntimeError(f"Failed to set correct state to UF robot! Controller Error code: {err_warn[0]} !")

        self._start_rt_report_thread_if_needed()
        time.sleep(0.2)

    def _configure_g2_current_monitor(self) -> None:
        """Enable G2 actual-position/current reports before the RT reader starts."""
        if not self._gripper_external_report_requested:
            return
        with self._update_lock:
            if self._gripper_current_monitor_active:
                return

        try:
            code = self.real_arm.set_external_device_monitor_params(
                int(GripperType.xArmGripperG2),
                self.config.gripper_current_monitor_frequency_hz,
            )
        except Exception as exc:
            self._mark_g2_current_monitor_unavailable(
                f"set_external_device_monitor_params raised {exc!r}"
            )
            return

        if code != 0:
            self._mark_g2_current_monitor_unavailable(
                f"set_external_device_monitor_params failed, code={code}"
            )
            return

        with self._update_lock:
            self._gripper_current_monitor_active = True
            self._gripper_current_monitor_error = None
        self._use_rt_report = True

        # UFACTORY's official TCP 30000 example waits for the controller
        # setting to take effect before opening the report socket.
        time.sleep(G2_MONITOR_STARTUP_DELAY_S)

    def _mark_g2_current_monitor_unavailable(self, error: str) -> None:
        with self._update_lock:
            self._gripper_current_monitor_active = False
            self._gripper_current_monitor_error = error
        if not self._rt_report_required_for_control:
            self._use_rt_report = False
        logger.warning("Gripper G2 position/current report unavailable: %s", error)

    def _start_rt_report_thread_if_needed(self) -> None:
        if not self._use_rt_report or self._rt_report_normal or self.is_alive():
            return
        if self.ident is not None:
            error = "TCP 30000 report thread has already exited and cannot be restarted"
            if self._gripper_external_report_requested:
                self._mark_g2_current_monitor_unavailable(error)
            else:
                logger.warning(error)
            return
        self.start()

    def _configure_gripper(self, move_to_open: bool) -> None:
        """Initialize the configured gripper without moving it in manual mode."""
        self.real_arm._arm._baud_checkset = True
        try:
            if self._gripper_type == GripperType.xArmGripper:
                self._check_gripper_code("set_gripper_enable", self.real_arm.set_gripper_enable(True))
                self._check_gripper_code("set_gripper_mode", self.real_arm.set_gripper_mode(0))
                self._check_gripper_code("set_gripper_speed", self.real_arm.set_gripper_speed(self._gripper_param.speed))
                if move_to_open:
                    self._check_gripper_code(
                        "set_gripper_position",
                        self.real_arm.set_gripper_position(
                            self._gripper_param.open_pos,
                            wait=True,
                        ),
                    )
            elif self._gripper_type == GripperType.xArmGripperG2:
                self._check_gripper_code("set_gripper_enable", self.real_arm.set_gripper_enable(True))
                self._check_gripper_code("set_gripper_mode", self.real_arm.set_gripper_mode(0))
                if move_to_open:
                    self._check_gripper_code(
                        "set_gripper_g2_position",
                        self.real_arm.set_gripper_g2_position(
                            self._gripper_param.open_pos,
                            speed=self._gripper_g2_speed,
                            force=self._gripper_param.force,
                            wait=True,
                            check_baud=False,
                        ),
                    )
            elif self._gripper_type == GripperType.BioGripperG2:
                _, mode = self.real_arm.get_bio_gripper_control_mode()
                if mode != 1:
                    self.real_arm.set_bio_gripper_control_mode(1)
                self.real_arm.set_bio_gripper_enable(True)
                if move_to_open:
                    self.real_arm.open_bio_gripper()
            elif self._gripper_type == GripperType.PikaGripper:
                self.pika_gripper.enable()
                if move_to_open:
                    time.sleep(0.5)
                    self.pika_gripper.set_gripper_distance(self._gripper_param.open_pos)
            elif self._gripper_type == GripperType.RobotiqGripper:
                self.real_arm.robotiq_reset()
                self.real_arm.robotiq_set_activate(wait=True)
                if move_to_open:
                    self.real_arm.robotiq_set_position(self._gripper_param.open_pos, wait=True)
        finally:
            self.real_arm._arm._baud_checkset = False

        _, err_warn = self.real_arm.get_err_warn_code()
        if err_warn[0] != 0:
            raise RuntimeError(f"Failed to set correct state to Gripper! Controller Error code: {err_warn[0]} !")

        if move_to_open:
            self._gripper_param.grippos = self._gripper_param.open_pos
            self._gripper_param.gripper_norm = 0.0
            with self._update_lock:
                self._last_gripper_command = 0.0

    def _read_actual_gripper_position(self) -> float:
        """Read measured opening; never substitute a commanded goal on failure."""
        if self._gripper_type == GripperType.xArmGripper:
            code, position = self.real_arm.get_gripper_position()
        elif self._gripper_type == GripperType.xArmGripperG2:
            code, position = self.real_arm.get_gripper_g2_position()
        elif self._gripper_type == GripperType.BioGripperG2:
            code, position = self.real_arm.get_bio_gripper_g2_position()
        elif self._gripper_type == GripperType.PikaGripper:
            code, position = 0, self.pika_gripper.get_gripper_distance()
        elif self._gripper_type == GripperType.RobotiqGripper:
            code, _ = self.real_arm.robotiq_get_status(number_of_registers=3)
            position = self.real_arm.robotiq_status.get('gPO')
        else:
            raise RuntimeError("No gripper position feedback is configured")
        if code != 0:
            raise RuntimeError(f"Actual gripper position read failed, code={code}")
        return float(self._gripper_param.get_gripper_norm(position))

    def _start_gripper_position_reader_if_needed(self) -> None:
        """Poll measured positions off the control thread if RT feedback is absent."""
        if self._gripper_type == GripperType.NoGripper or self._gripper_current_monitor_active:
            self._stop_gripper_position_reader()
            return
        if self._gripper_position_thread is not None and self._gripper_position_thread.is_alive():
            return
        self._gripper_position_stop_event.clear()
        self._gripper_position_thread = Thread(
            target=self._gripper_position_read_worker,
            daemon=True,
            name="uf-gripper-position",
        )
        self._gripper_position_thread.start()

    def _stop_gripper_position_reader(self) -> None:
        self._gripper_position_stop_event.set()
        thread = self._gripper_position_thread
        if thread is not None:
            thread.join(timeout=2.0)
            if thread.is_alive():
                logger.warning("Gripper position reader did not stop within 2 seconds")
            else:
                self._gripper_position_thread = None

    def _gripper_position_read_worker(self) -> None:
        error_logged = False
        while not self._gripper_position_stop_event.is_set():
            try:
                position = self._read_actual_gripper_position()
                received_s = time.perf_counter()
                with self._update_lock:
                    self._gripper_position_history.append((received_s, position))
                error_logged = False
            except Exception as exc:
                if not error_logged:
                    logger.warning("Actual gripper position read failed: %s", exc)
                    error_logged = True
            self._gripper_position_stop_event.wait(GRIPPER_POSITION_POLL_INTERVAL_S)

    def calibrate(self) -> None:
        self._is_calibrated = True
        pass # CHECK! currently No-op

    def get_observation(self) -> dict[str, np.ndarray]:
        obs_dict = {}
        self._log_controller_error_if_changed("get_observation")
        logs_enabled = bool(getattr(self, "enable_logs", True))

        # Read robot state
        before_read_t = time.perf_counter() if logs_enabled else None
        if self._control_space == "joint":
            code, states = self.real_arm.get_joint_states(is_radian=True, num=3)
            state_sample_ns = _perf_counter_ns()
            state_sample_s = state_sample_ns / 1_000_000_000
            state_rt_receive_s = None
            state_rt_receive_ns = None
            pos_list = states[0].copy()
            obs_dict = {f"{self.prefix}J{k+1}.pos": pos_list[k] for k in range(self._dof)}
            if self._jnt_obs_has_vel:
                vel_list = states[1].copy()
                obs_dict.update({f"{self.prefix}J{k+1}.vel": vel_list[k] for k in range(self._dof)})
        elif self._control_space == "cartesian":
            if not self._rt_report_normal:
                raise ConnectionError("RT Report for target robot NOT READY! ")

            with self._update_lock:
                pos_list = self.rt_actual_tcp_pose.copy()
                vel_list = self.rt_actual_tcp_speed.copy()
                state_sample_ns = _perf_counter_ns()
                state_sample_s = state_sample_ns / 1_000_000_000
                state_rt_receive_s = self._last_rt_report_monotonic_s
                state_rt_receive_ns = self._last_rt_report_monotonic_ns
                # pos_cmd_list = self.rt_cmd_tcp_pose.copy()
                # vel_cmd_list = self.rt_cmd_tcp_vel.copy()
                # jpos_fbk_list = self.rt_actual_joint_pos.copy()
                # jvel_fbk_list = self.rt_actual_joint_speed.copy()

            obs_dict = {f"{self.prefix}pose.x": pos_list[0], f"{self.prefix}pose.y": pos_list[1], f"{self.prefix}pose.z": pos_list[2], f"{self.prefix}pose.rx": pos_list[3], f"{self.prefix}pose.ry": pos_list[4], f"{self.prefix}pose.rz": pos_list[5]}
            if self._cart_obs_has_vel:
                obs_dict.update({f"{self.prefix}velo.x": vel_list[0], f"{self.prefix}velo.y": vel_list[1], f"{self.prefix}velo.z": vel_list[2], f"{self.prefix}velo.rx": vel_list[3], f"{self.prefix}velo.ry": vel_list[4], f"{self.prefix}velo.rz": vel_list[5]})
        else:
            ValueError(f"Please check the given control space of uf_robot! got {self._control_space}")
        
        if self._gripper_type > GripperType.NoGripper:
            grippos_norm = self._read_actual_gripper_position()
            if logs_enabled:
                self.logs["read_pos_dt_s"] = time.perf_counter() - before_read_t
            obs_dict[f"{self.prefix}gripper.pos"] = grippos_norm

        # Keep the arm state's own receipt time, including any delay introduced
        # by the subsequent gripper query, when selecting visual samples.
        sync_anchor_s = state_rt_receive_s if state_rt_receive_s is not None else state_sample_s
        if (state_sample_s - sync_anchor_s) * 1_000 > self.config.sync_max_skew_ms:
            raise TimeoutError("Robot RT state was stale when sampled")
        before_cameras_s = time.perf_counter()
        synchronized_cameras = self._read_synchronized_cameras(sync_anchor_s)
        camera_timing = {}
        for cam_key, cam in self.cameras.items():
            before_camread_t = time.perf_counter() if logs_enabled else None
            frame, sample_timing = synchronized_cameras[cam_key]
            shape = frame.shape
            if (self.camera_height > 0 and self.camera_height != shape[0]) or (self.camera_width > 0 and self.camera_width != shape[1]):
                camera_width = self.camera_width if self.camera_width != 0 else shape[1]
                camera_height = self.camera_height if self.camera_height != 0 else shape[0]
                import cv2
                frame = cv2.resize(frame, (camera_width, camera_height), interpolation=cv2.INTER_AREA)
            obs_dict[f"{self.camera_prefix}{cam_key}"] = frame
            if getattr(cam, "saves_marker_motion_3d", False):
                obs_dict[f"{self.camera_prefix}{cam_key}.{cam.motion_3d_feature_key}"] = sample_timing[
                    cam.motion_3d_feature_key
                ]
                obs_dict[f"{self.camera_prefix}{cam_key}.sensor_timestamp"] = sample_timing[
                    "sensor_timestamp_s"
                ]
            camera_timing[cam_key] = {
                "frame_index": self._realtime_camera_frame_index[cam_key],
                "read_start_s": before_cameras_s,
                "read_end_s": time.perf_counter(),
                **sample_timing,
            }
            self._realtime_camera_frame_index[cam_key] += 1
            if logs_enabled:
                self.logs[f"async_read_camera_{cam_key}_dt_s"] = (
                    time.perf_counter() - before_camread_t
                )

        self._validate_camera_pair_skew(camera_timing)
        self._last_observation_sync_timing = {
            "state_sample_s": state_sample_s,
            "state_sample_ns": state_sample_ns,
            "state_rt_receive_s": state_rt_receive_s,
            "state_rt_receive_ns": state_rt_receive_ns,
            "state_age_ms": (before_cameras_s - sync_anchor_s) * 1_000,
            "camera": camera_timing,
        }

        return obs_dict

    def get_realtime_observation(
        self,
        target_monotonic_s: float | None = None,
        target_monotonic_ns: int | None = None,
        *,
        joint_feedback: bool = False,
    ) -> dict[str, np.ndarray]:
        """Build a recording observation without controller command-channel reads.

        Joint feedback comes from the asynchronous RT report, while gripper
        feedback is snapshotted with that report. When ``target_monotonic_s``
        is supplied it is the action send-start anchor, and both state and
        cameras are selected strictly at or before it. Camera reads remain
        outside the realtime joint control thread. ``joint_feedback=True`` also
        supplies joints during Cartesian EEF evaluation, for training-compatible FK.
        """
        if self._control_space != "joint" and not joint_feedback:
            return self.get_observation()
        if not self._rt_report_normal:
            raise ConnectionError("RT Report for target robot NOT READY!")
        logs_enabled = bool(getattr(self, "enable_logs", True))
        if target_monotonic_s is None:
            selection_request_ns = _perf_counter_ns()
            selection_request_s = selection_request_ns / 1_000_000_000
        else:
            selection_request_s = float(target_monotonic_s)
            selection_request_ns = (
                round(selection_request_s * 1_000_000_000)
                if target_monotonic_ns is None
                else int(target_monotonic_ns)
            )
        state_sample = self.latest_state_before(selection_request_s)
        positions = state_sample.joint_positions
        velocities = state_sample.joint_velocities
        state_rt_receive_s = state_sample.capture_monotonic_s
        state_rt_receive_ns = (
            round(state_rt_receive_s * 1_000_000_000)
            if state_sample.capture_monotonic_ns is None
            else state_sample.capture_monotonic_ns
        )
        self._last_realtime_observation_monotonic_s = state_rt_receive_s
        self._last_realtime_observation_monotonic_ns = state_rt_receive_ns
        camera_timing = {}
        # In teleop-only mode retain the older state-centered camera view. In
        # recording, the explicit action anchor drives all observation lookup.
        sync_anchor_s = (
            state_rt_receive_s
            if target_monotonic_s is None
            else selection_request_s
        )
        sync_anchor_ns = (
            state_rt_receive_ns
            if target_monotonic_s is None
            else selection_request_ns
        )
        state_age_ms = (selection_request_s - state_rt_receive_s) * 1_000
        obs_dict = {
            f"{self.prefix}J{index + 1}.pos": positions[index]
            for index in range(self._dof)
        }
        if self._jnt_obs_has_vel:
            obs_dict.update(
                {
                    f"{self.prefix}J{index + 1}.vel": velocities[index]
                    for index in range(self._dof)
                }
            )
        if self._gripper_type > GripperType.NoGripper:
            gripper = state_sample.gripper_position
            gripper_sample_s = state_sample.gripper_sample_monotonic_s
            if gripper_sample_s is None:
                gripper_sample_s = state_rt_receive_s
            if gripper is None or not math.isfinite(gripper):
                raise TimeoutError("Actual gripper position unavailable for the selected state sample")
            gripper_age_ms = (selection_request_s - gripper_sample_s) * 1_000
            if not 0 <= gripper_age_ms <= self.config.sync_max_skew_ms:
                raise TimeoutError(
                    f"Actual gripper position is {gripper_age_ms:.3f} ms old; "
                    f"limit is {self.config.sync_max_skew_ms:.3f} ms"
                )
            obs_dict[f"{self.prefix}gripper.pos"] = float(gripper)

        before_cameras_s = time.perf_counter()
        synchronized_cameras = self._read_synchronized_cameras(sync_anchor_s)
        for camera_key, camera in self.cameras.items():
            before_camera_t = time.perf_counter()
            frame, sample_timing = synchronized_cameras[camera_key]
            after_camera_t = time.perf_counter()
            shape = frame.shape
            if (
                self.camera_height > 0
                and self.camera_height != shape[0]
                or self.camera_width > 0
                and self.camera_width != shape[1]
            ):
                import cv2

                width = self.camera_width if self.camera_width != 0 else shape[1]
                height = self.camera_height if self.camera_height != 0 else shape[0]
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            obs_dict[f"{self.camera_prefix}{camera_key}"] = frame
            if getattr(camera, "saves_marker_motion_3d", False):
                obs_dict[f"{self.camera_prefix}{camera_key}.{camera.motion_3d_feature_key}"] = sample_timing[
                    camera.motion_3d_feature_key
                ]
                obs_dict[f"{self.camera_prefix}{camera_key}.sensor_timestamp"] = sample_timing[
                    "sensor_timestamp_s"
                ]
            camera_timing[camera_key] = {
                "frame_index": self._realtime_camera_frame_index[camera_key],
                "read_start_s": before_cameras_s,
                "read_end_s": after_camera_t,
                **sample_timing,
            }
            self._realtime_camera_frame_index[camera_key] += 1
            if logs_enabled:
                self.logs[f"async_read_camera_{camera_key}_dt_s"] = (
                    after_camera_t - before_camera_t
                )
                if not hasattr(self, "_last_realtime_camera_timings"):
                    self._last_realtime_camera_timings = {}
                self._last_realtime_camera_timings[camera_key] = (
                    before_camera_t,
                    after_camera_t,
                )
        self._validate_camera_pair_skew(camera_timing)
        self._last_realtime_observation_end_monotonic_s = time.perf_counter()
        self._last_realtime_sync_timing = {
            "state_sample_s": self._last_realtime_observation_monotonic_s,
            "state_sample_ns": self._last_realtime_observation_monotonic_ns,
            "state_rt_receive_s": state_rt_receive_s,
            "state_rt_receive_ns": state_rt_receive_ns,
            "state_age_ms": state_age_ms,
            "sync_target_monotonic_s": sync_anchor_s,
            "sync_target_monotonic_ns": sync_anchor_ns,
            "camera": camera_timing,
        }
        return obs_dict

    def _joints_to_tcp_pose_dict(self, joints: list[float]) -> dict:
        """FK joint positions -> TCP pose dict (mm, 6D rotation) for recording."""
        if self._local_kinematics is None:
            raise RuntimeError("Local xArm7 kinematics has not been initialized")
        transform = self._local_kinematics.forward_matrix(
            np.asarray(joints, dtype=np.float64)
        )
        position = transform[:3, 3]
        rotation_6d = rotation_to_6d(transform[:3, :3])
        return {
            f"{self.prefix}{key}": float(value)
            for key, value in zip(TCP_RECORD_POSE_KEYS, (*position, *rotation_6d))
        }

    def convert_observation_for_recording(self, obs: dict) -> dict:
        """Add or swap in the FK-converted TCP pose for 'tcp'/'both' recording.

        Control-facing observations keep joint keys; this conversion only runs
        at the dataset frame boundary in the record loop. 'tcp' replaces the
        J* keys, 'both' keeps them alongside the pose.* keys.
        """
        record_space = getattr(self, "_record_space", "joint")
        if record_space == "joint":
            return obs
        joints = [obs[f"{self.prefix}J{i + 1}.pos"] for i in range(self._dof)]
        converted = {
            key: value
            for key, value in obs.items()
            if record_space == "both" or not key.startswith(f"{self.prefix}J")
        }
        converted.update(self._joints_to_tcp_pose_dict(joints))
        return converted

    def convert_action_for_recording(self, action: dict) -> dict:
        """Add or swap in the FK-converted TCP pose for 'tcp'/'both' recording."""
        record_space = getattr(self, "_record_space", "joint")
        if record_space == "joint":
            return action
        joints = [action[f"{self.prefix}J{i + 1}.pos"] for i in range(self._dof)]
        converted = {
            key: value
            for key, value in action.items()
            if record_space == "both" or not key.startswith(f"{self.prefix}J")
        }
        converted.update(self._joints_to_tcp_pose_dict(joints))
        return converted

    def _send_gripper_action(self, gripper_norm: float, *, force: bool = False) -> None:
        gripper_norm = min(max(float(gripper_norm), 0.0), 1.0)
        self._last_gripper_dispatch = dict(status='pending', target=gripper_norm)
        logs_enabled = bool(getattr(self, "enable_logs", True))
        if (
            not force
            and self._last_gripper_command is not None
            and abs(gripper_norm - self._last_gripper_command)
            < self.config.gripper_command_threshold
        ):
            self._last_gripper_dispatch['status'] = 'threshold'
            return

        # The gripper goes through the controller RS485 bridge. Driving that
        # bridge at the 60 Hz joint-command rate can trigger controller error 19.
        # Intermediate targets are coalesced and failed attempts are also
        # rate-limited so an error cannot cause a retry storm.
        now = time.perf_counter()
        if not force and now - self._last_gripper_command_attempt_s < self.config.gripper_command_interval_s:
            self._last_gripper_dispatch['status'] = 'rate_limit'
            return
        self._last_gripper_command_attempt_s = now
        command_start_s = now if logs_enabled else None

        if self._gripper_type == GripperType.xArmGripper:
            grippos = self._gripper_param.get_grippos(gripper_norm)
            # Use the SDK's dedicated gripper command instead of injecting a
            # generic RS485 packet through set_rs485_data. During continuous
            # online joint motion the default wait_motion check may not finish,
            # so bypass it while retaining a non-blocking write.
            result = self.real_arm.set_gripper_position(
                grippos,
                wait=False,
                wait_motion=False,
                check_baud=False,
                check_err=False,
            )
        elif self._gripper_type == GripperType.xArmGripperG2:
            grippos = self._gripper_param.get_grippos(gripper_norm)
            result = self.real_arm.set_gripper_g2_position(
                grippos,
                speed=self._gripper_g2_speed,
                force=self._gripper_param.force,
                wait=False,
                wait_motion=False,
                check_baud=False,
                check_err=False,
            )
        elif self._gripper_type == GripperType.BioGripperG2:
            grippos = self._gripper_param.get_grippos(gripper_norm)
            grippos = int(grippos * 3.7342 - 265.13)
            modbus_datas = [0x08, 0x10, 0x0C, 0x00, 0x00, 0x05, 0x0A, 0x00, 0x01]
            modbus_datas.extend(list(struct.pack('>h', self._gripper_param.speed)))
            modbus_datas.extend(list(struct.pack('>h', self._gripper_param.force)))
            modbus_datas.extend(list(struct.pack('>i', grippos)))
            result = self.real_arm.getset_tgpio_modbus_data(modbus_datas)
        elif self._gripper_type == GripperType.PikaGripper:
            grippos = self._gripper_param.get_grippos(gripper_norm)
            self.pika_gripper.set_gripper_distance(grippos)
            result = 0
        elif self._gripper_type == GripperType.RobotiqGripper:
            grippos = self._gripper_param.get_grippos(gripper_norm)
            modbus_datas = [0x09, 0x10, 0x03, 0xE8, 0x00, 0x03, 0x06, 0x09, 0x00, 0x00, grippos, self._gripper_param.speed, self._gripper_param.force]
            result = self.real_arm.getset_tgpio_modbus_data(modbus_datas)

        code = result[0] if isinstance(result, (tuple, list)) else result
        self._last_gripper_dispatch.update(status='sent' if code in (None, 0) else 'error', code=code)
        command_dt_ms = (
            (time.perf_counter() - command_start_s) * 1000
            if logs_enabled
            else None
        )
        if code not in (None, 0):
            detail = f"target={gripper_norm:.6f}, position={grippos}"
            if command_dt_ms is not None:
                detail += f", dt_ms={command_dt_ms:.3f}"
            self._log_gripper_error(
                "send_gripper_action",
                code,
                detail,
            )
            if force:
                raise RuntimeError(f"Gripper hold command failed, code={code}")
            return
        if logs_enabled:
            self._log_gripper_command(gripper_norm, grippos, command_dt_ms)
        with self._update_lock:
            self._last_gripper_command = gripper_norm

    def stop_gripper_at_current_position(self) -> float:
        """Replace an active goal with actual position on keyboard release."""
        if not self._is_connected:
            raise ConnectionError()
        if self.config.no_action:
            return float(self._last_gripper_command or 0.0)
        # Read once per release so the hold uses the latest measurement.
        if self._gripper_type == GripperType.xArmGripperG2:
            code, position = self.real_arm.get_gripper_g2_position()
        elif self._gripper_type == GripperType.xArmGripper:
            code, position = self.real_arm.get_gripper_position()
        else:
            raise RuntimeError("Keyboard release stopping requires an xArm gripper")
        self._check_gripper_code("get_gripper_position_on_release", code)
        if not math.isfinite(float(position)):
            raise RuntimeError("Invalid physical gripper position on keyboard release")
        target = min(max(float(self._gripper_param.get_gripper_norm(position)), 0.0), 1.0)
        # This single release command must bypass ordinary goal coalescing.
        self._send_gripper_action(target, force=True)
        return target

    def get_gripper_motion_parameters(self) -> tuple[float, float]:
        """Return effective gripper speed and open/close stroke in mm."""
        if self._gripper_type <= GripperType.NoGripper:
            return 0.0, 1.0
        if self._gripper_type == GripperType.xArmGripperG2:
            speed = float(self._gripper_g2_speed)
        else:
            speed = float(self.config.gripper_speed)
            if speed < 0:
                speed = float(self._gripper_param.speed)
        stroke = abs(float(self._gripper_param.open_pos - self._gripper_param.close_pos))
        return speed, max(stroke, 1.0)

    def get_cached_gripper_position(self) -> float | None:
        """Return the freshest normalized G2 position without controller I/O."""
        if not self._gripper_external_report_requested:
            return None
        if not self._update_lock.acquire(blocking=False):
            return None
        try:
            if (
                not self._gripper_current_monitor_active
                or self._gripper_actual_pos_mm is None
                or self._gripper_current_sample_monotonic_s is None
            ):
                return None
            age_s = time.perf_counter() - self._gripper_current_sample_monotonic_s
            if age_s > self.config.gripper_current_stale_timeout_s:
                return None
            return float(
                self._gripper_param.get_gripper_norm(self._gripper_actual_pos_mm)
            )
        finally:
            self._update_lock.release()

    def get_gripper_current_sample(
        self,
        *,
        max_age_s: float | None = None,
    ) -> G2CurrentSample:
        """Return the latest cached G2 current without robot or RS485 I/O."""
        stale_timeout_s = (
            self.config.gripper_current_stale_timeout_s
            if max_age_s is None
            else max_age_s
        )
        if not math.isfinite(stale_timeout_s) or stale_timeout_s <= 0:
            raise ValueError("max_age_s must be finite and positive")

        if not self._gripper_current_monitor_requested:
            return G2CurrentSample(
                current_ma=None,
                sample_monotonic_s=None,
                gripper_state=None,
                age_s=None,
                available=False,
                stale=False,
                reason="monitor_disabled",
                error=None,
            )

        if not self._update_lock.acquire(blocking=False):
            return G2CurrentSample(
                current_ma=None,
                sample_monotonic_s=None,
                gripper_state=None,
                age_s=None,
                available=False,
                stale=False,
                reason="cache_busy",
                error=None,
            )
        try:
            active = self._gripper_current_monitor_active
            error = self._gripper_current_monitor_error
            current_ma = self._gripper_current_ma
            sample_monotonic_s = self._gripper_current_sample_monotonic_s
            gripper_state = self._gripper_current_state
        finally:
            self._update_lock.release()

        now = time.perf_counter()
        age_s = (
            None
            if sample_monotonic_s is None
            else max(0.0, now - sample_monotonic_s)
        )
        stale = age_s is not None and age_s > stale_timeout_s
        if error is not None or not active:
            return G2CurrentSample(
                current_ma=current_ma,
                sample_monotonic_s=sample_monotonic_s,
                gripper_state=gripper_state,
                age_s=age_s,
                available=False,
                stale=stale,
                reason="monitor_error" if error is not None else "monitor_inactive",
                error=error,
            )
        if sample_monotonic_s is None:
            return G2CurrentSample(
                current_ma=None,
                sample_monotonic_s=None,
                gripper_state=None,
                age_s=None,
                available=False,
                stale=False,
                reason="no_sample",
                error=None,
            )
        if stale:
            return G2CurrentSample(
                current_ma=current_ma,
                sample_monotonic_s=sample_monotonic_s,
                gripper_state=gripper_state,
                age_s=age_s,
                available=False,
                stale=True,
                reason="stale",
                error=None,
            )
        return G2CurrentSample(
            current_ma=current_ma,
            sample_monotonic_s=sample_monotonic_s,
            gripper_state=gripper_state,
            age_s=age_s,
            available=True,
            stale=False,
            reason=None,
            error=None,
        )

    def _log_gripper_command(self, target: float, position: int, dt_ms: float) -> None:
        log_path = self.config.gripper_error_log_path
        if not log_path:
            return
        try:
            path = Path(log_path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
            with path.open("a", encoding="utf-8") as stream:
                stream.write(
                    f"{timestamp} gripper command: target={target:.6f}, "
                    f"position={position}, dt_ms={dt_ms:.3f}, code=0\n"
                )
        except OSError:
            logging.exception("Failed to write gripper command log to %s", log_path)

    def _log_gripper_error(self, operation: str, code, detail: str = "") -> None:
        controller_error = getattr(self.real_arm, "error_code", None)
        message = (
            f"gripper communication error: operation={operation}, code={code}, "
            f"controller_error={controller_error}, {detail}"
        ).rstrip(", ")
        logging.error(message)

        log_path = self.config.gripper_error_log_path
        if not log_path:
            return
        try:
            path = Path(log_path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
            with path.open("a", encoding="utf-8") as stream:
                stream.write(f"{timestamp} {message}\n")
        except OSError:
            logging.exception("Failed to write gripper error log to %s", log_path)

    def _check_gripper_code(self, operation: str, code) -> None:
        if code in (None, 0):
            return
        self._log_gripper_error(operation, code)
        raise RuntimeError(f"{operation} failed, code={code}, {self._motion_status()}")

    def _log_controller_error_if_changed(self, operation: str) -> None:
        controller_error = getattr(self.real_arm, "error_code", 0)
        if controller_error and controller_error != self._last_logged_controller_error:
            self._log_gripper_error(operation, "controller", "controller error became active")
        self._last_logged_controller_error = controller_error

    def _motion_status(self) -> str:
        """Return controller state details for a failed motion command."""
        arm = self.real_arm
        mode = getattr(arm, "mode", "unknown")
        state = getattr(arm, "state", "unknown")
        error_code = getattr(arm, "error_code", "unknown")
        warn_code = getattr(arm, "warn_code", "unknown")
        return f"mode={mode}, state={state}, error_code={error_code}, warn_code={warn_code}"

    def _check_motion_code(self, command: str, code: int | None) -> None:
        """Fail loudly when the SDK explicitly rejects a motion command."""
        if code is not None and code != 0:
            raise RuntimeError(f"{command} failed, code={code}, {self._motion_status()}")

    def check_recording_health(self) -> None:
        """Reject capture or actions while the controller is stopped or faulted."""
        if not self._is_connected or self.real_arm is None:
            raise ConnectionError("xArm is disconnected")
        if self.real_arm.error_code != 0 or getattr(self.real_arm, "state", 0) in (4, 5):
            raise RuntimeError(f"xArm controller stopped or faulted, {self._motion_status()}")

    def send_action(self, action: dict) -> np.ndarray:
        self._last_arm_dispatch = dict(status='not_sent')
        if not self._is_connected:
            raise ConnectionError()
        self._log_controller_error_if_changed("send_action")
        self.check_recording_health()
        if self.config.manual_mode:
            gripper_key = f"{self.prefix}gripper.pos"
            if (
                self._gripper_type > GripperType.NoGripper
                and gripper_key in action
                and self.real_arm.error_code == 0
                and not self.config.no_action
            ):
                self._send_gripper_action(action[gripper_key])
            return action
        if self.config.no_action:
            return action

        logs_enabled = bool(getattr(self, "enable_logs", True))
        before_write_t = time.perf_counter() if logs_enabled else None
        safe_action = dict(action)
        if self._control_space == "joint":
            # first sync with gello or other control device SLOWLY!
            jnt_spd = INIT_SYNC_JOINT_VELOCITY_RAD if self._cmd_cnt < 20 else self._max_joint_velocity
            wait_ = True if self._cmd_cnt == 0 else False

            cmd_list = [0]*(self._dof)
            for i in range(self._dof):
                cmd_list[i] = action[f"{self.prefix}J{i+1}.pos"]
            guard_start_t = time.perf_counter() if logs_enabled else None
            if action.get("_hold_joints_1_to_6", False):
                safe_cmd = self._guard_joint_target(cmd_list, hold_first_six=True)
            else:
                safe_cmd = self._guard_joint_target(cmd_list)
            if logs_enabled:
                self.logs["safety_guard_dt_s"] = time.perf_counter() - guard_start_t
                self.logs["safety_guard_path"] = self._last_guard_path
            if safe_cmd is None:
                self._last_arm_dispatch['status'] = 'guard_rejected'
                # Do not send an unverified arm target. Gripper handling below
                # remains independent and can continue safely.
                safe_cmd = None
            else:
                for i in range(self._dof):
                    safe_action[f"{self.prefix}J{i+1}.pos"] = float(safe_cmd[i])

            if safe_cmd is not None:
                # All joint-space control uses xArm mode 6 online trajectory
                # planning. Targets are absolute and sent without waiting.
                if wait_ == False and self.real_arm.mode != 6:
                    code = self.real_arm.set_mode(6)
                    self._check_motion_code("set_mode(6)", code)
                    code = self.real_arm.set_state(0)
                    self._check_motion_code("set_state(0)", code)
                    time.sleep(0.1)
                elif wait_ and self.real_arm.mode != 0:
                    code = self.real_arm.set_mode(0)
                    self._check_motion_code("set_mode(0)", code)
                    code = self.real_arm.set_state(0)
                    self._check_motion_code("set_state(0)", code)
                    time.sleep(0.1)

                code = self.real_arm.set_servo_angle(
                    angle=safe_cmd[:self._dof].tolist(),
                    speed=jnt_spd,
                    is_radian=True,
                    wait=wait_,
                )
                self._check_motion_code("set_servo_angle", code)
                self._last_arm_dispatch = dict(status='sent', space='joint', target=safe_cmd[:self._dof].tolist())
        elif self._control_space == "cartesian":
            requested_speed = float(action.get("_cartesian_speed_mm_s", self._max_linear_velocity))
            if not np.isfinite(requested_speed) or requested_speed <= 0:
                raise ValueError("Cartesian speed must be finite and positive")
            lin_spd = min(requested_speed, self._max_linear_velocity)

            if not self._rt_report_normal:
                raise ConnectionError("RT Report for target robot NOT READY! ")
            cmd_list = [action[f"{self.prefix}pose.x"], action[f"{self.prefix}pose.y"], action[f"{self.prefix}pose.z"], action[f"{self.prefix}pose.rx"], action[f"{self.prefix}pose.ry"], action[f"{self.prefix}pose.rz"]]
            if not np.isfinite(cmd_list).all():
                raise ValueError("Cartesian target must contain six finite values")
            if self._min_tcp_z_mm is not None and cmd_list[2] < self._min_tcp_z_mm:
                raise ValueError("Cartesian target is below min_tcp_z_mm; no target was sent")
            if self.real_arm.mode != 7:
                raise RuntimeError("Cartesian execution requires mode 7; reset before sending targets")
            if action.get("_pose_is_rpy", False):
                # EEF10: absolute position in mm, RPY angles in radians, base frame.
                code = self.real_arm.set_position(
                    x=cmd_list[0], y=cmd_list[1], z=cmd_list[2],
                    roll=cmd_list[3], pitch=cmd_list[4], yaw=cmd_list[5],
                    speed=lin_spd, is_radian=True, relative=False, wait=False,
                )
                self._check_motion_code("set_position", code)
            else:
                # Preserve the legacy Cartesian action format (axis-angle).
                code = self.real_arm.set_position_aa(
                    axis_angle_pose=cmd_list, speed=lin_spd, is_radian=True,
                    is_tool_coord=False, relative=False, wait=False,
                )
                self._check_motion_code("set_position_aa", code)
            self._last_arm_dispatch = dict(status='sent', space='cartesian', target=list(cmd_list))

        if self._cmd_cnt < 99999:
            self._cmd_cnt += 1 # CHECK!! possibility of overflow?
        if self._gripper_type > GripperType.NoGripper:
            self._send_gripper_action(safe_action[f"{self.prefix}gripper.pos"])

        if logs_enabled:
            self.logs["write_pos_dt_s"] = time.perf_counter() - before_write_t
        return safe_action

    def print_logs(self) -> None:
        pass

    def disconnect(self) -> None:
        self._stop_gripper_position_reader()
        if not self._is_connected and self.real_arm is None:
            return
        self._camera_stop_event.set()
        with self._camera_cond:
            self._camera_cond.notify_all()
        if self._camera_thread is not None and self._camera_thread.is_alive():
            self._camera_thread.join(timeout=1.0)
            if self._camera_thread.is_alive():
                logger.warning("Camera async reader thread did not stop within 1 second")
        self._camera_thread = None
        # Stop timestamp readers before disconnecting their underlying USB
        # cameras, so no worker can issue a read against a released device.
        self._stop_rgb_sync_buffers()
        if self._use_rt_report:
            self.report_stop_event.set()
            if self.is_alive():
                self.join()
        if self.real_arm is not None and getattr(self.real_arm, "connected", False):
            self.real_arm.set_state(4) # stop
            self.real_arm.set_mode(0)
            self.real_arm.disconnect()
        # CHECK!! how about gripper? 

        for cam in self.cameras.values():
            if getattr(cam, "is_connected", False):
                cam.disconnect()

        with self._update_lock:
            self._rt_state_history.clear()
            self._gripper_position_history.clear()
        self._is_connected = False

    @property
    def is_calibrated(self) -> bool:
        """Whether the robot is currently calibrated or not. Should be always `True` if not applicable"""
        return self._is_calibrated

    @property
    def is_connected(self) -> bool:
        """Whether the robot is currently calibrated or not. Should be always `True` if not applicable"""
        return self._is_connected

    def run(self):
        import socket

        robot_port = 30000  # DO NOT CHANGE
        sock = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.setblocking(True)
            sock.settimeout(1)
            sock.connect((self.config.robot_ip, robot_port))

            buffer = b""
            while len(buffer) < 4 and not self.report_stop_event.is_set():
                try:
                    chunk = sock.recv(4 - len(buffer))
                except socket.timeout:
                    continue
                if not chunk:
                    raise ConnectionError("TCP 30000 closed while reading report header")
                buffer += chunk
            if self.report_stop_event.is_set():
                return

            size = convert.bytes_to_u32(buffer[:4])
            if size < TCP_30000_MIN_REPORT_SIZE:
                raise ValueError(
                    f"TCP 30000 report size {size} is smaller than "
                    f"{TCP_30000_MIN_REPORT_SIZE}"
                )
            logger.info(
                "UFACTORY Robot (%s) TCP 30000 report thread started, packet_size=%d",
                self.config.robot_ip,
                size,
            )

            while not self.report_stop_event.is_set():
                while len(buffer) < size and not self.report_stop_event.is_set():
                    try:
                        chunk = sock.recv(size - len(buffer))
                    except socket.timeout:
                        continue
                    if not chunk:
                        raise ConnectionError("TCP 30000 connection closed by controller")
                    buffer += chunk
                if self.report_stop_event.is_set():
                    break

                data = buffer[:size]
                buffer = buffer[size:]
                sample_monotonic_ns = _perf_counter_ns()
                sample_monotonic_s = sample_monotonic_ns / 1_000_000_000
                external_report = None
                monitor_error = None
                if self._gripper_external_report_requested:
                    external_report = _decode_g2_external_device_report(data)
                    if len(data) < G2_EXTERNAL_REPORT_END:
                        monitor_error = (
                            f"TCP 30000 packet has no external-device block: size={len(data)}, "
                            f"required={G2_EXTERNAL_REPORT_END}"
                        )
                    elif external_report is None:
                        monitor_error = (
                            "unexpected external-device type in TCP 30000 report: "
                            f"type={data[G2_EXTERNAL_REPORT_OFFSET]}"
                        )

                actual_joint_pos = convert.bytes_to_fp32s(data[116:144], 7)
                actual_joint_speed = convert.bytes_to_fp32s(data[144:172], 7)
                cmd_tcp_pose = convert.bytes_to_fp32s(data[424:448], 6)
                cmd_tcp_vel = convert.bytes_to_fp32s(data[448:472], 6)
                actual_tcp_pose = convert.bytes_to_fp32s(data[472:496], 6)
                actual_tcp_speed = convert.bytes_to_fp32s(data[496:520], 6)
                with self._update_lock:
                    self.rt_actual_joint_pos = actual_joint_pos
                    self.rt_actual_joint_speed = actual_joint_speed
                    self.rt_cmd_tcp_pose = cmd_tcp_pose
                    self.rt_cmd_tcp_vel = cmd_tcp_vel
                    self.rt_actual_tcp_pose = actual_tcp_pose
                    self.rt_actual_tcp_speed = actual_tcp_speed
                    # Host arrival/decode time, in the recorder's monotonic clock domain.
                    self._last_rt_report_monotonic_s = sample_monotonic_s
                    self._last_rt_report_monotonic_ns = sample_monotonic_ns
                    if external_report is not None:
                        self._gripper_current_ma = external_report.current_ma
                        self._gripper_current_sample_monotonic_s = sample_monotonic_s
                        self._gripper_current_state = external_report.gripper_state
                        self._gripper_actual_pos_mm = external_report.position_mm
                        self._gripper_current_monitor_error = None
                    elif monitor_error is not None:
                        self._gripper_current_monitor_error = monitor_error
                    if external_report is not None:
                        gripper_position = float(
                            self._gripper_param.get_gripper_norm(
                                external_report.position_mm
                            )
                        )
                        gripper_sample_s = sample_monotonic_s
                    else:
                        position_sample = next(
                            (
                                (received_s, position)
                                for received_s, position in reversed(
                                    self._gripper_position_history
                                )
                                if received_s <= sample_monotonic_s
                            ),
                            None,
                        )
                        gripper_sample_s, gripper_position = (
                            (None, None) if position_sample is None else position_sample
                        )
                    self._rt_state_history.append(
                        TimestampedStateSample(
                            capture_monotonic_s=sample_monotonic_s,
                            joint_positions=tuple(float(value) for value in actual_joint_pos),
                            joint_velocities=tuple(float(value) for value in actual_joint_speed),
                            tcp_pose=tuple(float(value) for value in actual_tcp_pose),
                            tcp_velocity=tuple(float(value) for value in actual_tcp_speed),
                            gripper_position=gripper_position,
                            capture_monotonic_ns=sample_monotonic_ns,
                            gripper_sample_monotonic_s=gripper_sample_s,
                        )
                    )
                self._rt_report_normal = True
        except Exception as exc:
            if not self.report_stop_event.is_set():
                logger.warning(
                    "UFACTORY Robot (%s) TCP 30000 report thread failed: %r",
                    self.config.robot_ip,
                    exc,
                )
                if self._gripper_external_report_requested:
                    self._mark_g2_current_monitor_unavailable(
                        f"TCP 30000 report reader failed: {exc!r}"
                    )
        finally:
            self._rt_report_normal = False
            if self._gripper_external_report_requested:
                with self._update_lock:
                    self._gripper_current_monitor_active = False
            if sock is not None:
                sock.close()
            logger.info(
                "UFACTORY Robot (%s) TCP 30000 report thread exited",
                self.config.robot_ip,
            )
