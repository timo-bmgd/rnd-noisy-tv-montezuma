import cv2
import gymnasium as gym
import ale_py
import numpy as np
import torch
import torch.nn as nn
from gymnasium.wrappers import (
    AtariPreprocessing,
    ClipReward,
    FrameStackObservation,
    RecordEpisodeStatistics,
    RecordVideo,
)

gym.register_envs(ale_py)


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class NatureCNN(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Conv2d(4, 32, 8, stride=4)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * 7 * 7, 512)),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x / 255.0)


class RoomTracker(gym.Wrapper):

    _ROOM_RAM_ADDR = 3

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self._rooms: set[int] = {self._room()}
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        self._rooms.add(self._room())
        info["rooms_visited"] = len(self._rooms)
        return obs, reward, terminated, truncated, info

    def _room(self) -> int:
        return int(self.unwrapped.ale.getRAM()[self._ROOM_RAM_ADDR])


class NewRoomRecorder(gym.Wrapper):

    def __init__(self, env: gym.Env, video_folder: str, fps: int = 30):
        super().__init__(env)
        import pathlib
        self._folder = pathlib.Path(video_folder)
        self._folder.mkdir(parents=True, exist_ok=True)
        self._fps = fps
        self._best_rooms = 0
        self._frames: list = []
        self._ep = 0

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self._frames = [self.render()]
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        self._frames.append(self.render())
        if (terminated or truncated) and "rooms_visited" in info:
            if info["rooms_visited"] > self._best_rooms:
                self._best_rooms = info["rooms_visited"]
                self._write_video()
            self._frames = []
            self._ep += 1
        return obs, reward, terminated, truncated, info

    def _write_video(self):
        if not self._frames:
            return
        import imageio
        path = self._folder / f"new_room_ep{self._ep:05d}_r{self._best_rooms:02d}.mp4"
        imageio.mimwrite(str(path), self._frames, fps=self._fps)


class OverlayFrameProbe(gym.Wrapper):

    def __init__(self, env: gym.Env, active: bool):
        super().__init__(env)
        self._active = active

    def overlay_render(self):
        return self.render() if self._active else None


class NoisyTVWrapper(gym.Wrapper):

    _RNG_SALT = 0x7F00D

    def __init__(self, env: gym.Env, mode: str, size: tuple[int, int] = (12, 84),
                 position: tuple[int, int] = (0, 0), refresh_every: int = 1):
        super().__init__(env)
        assert mode in ("static", "remote", "sham-remote"), f"unknown tv mode {mode!r}"
        check_tv_geometry(size, position, refresh_every, env.observation_space.shape)
        self.mode = mode
        self.size = tuple(size)
        self.position = tuple(position)
        self.refresh_every = refresh_every
        self._region = tv_region_slices(self.position, self.size)
        self._rng: np.random.Generator | None = None
        self._patch: np.ndarray | None = None
        self._patch_up: np.ndarray | None = None
        self._steps = 0
        if mode in ("remote", "sham-remote"):
            self.tv_action = env.action_space.n
            self.action_space = gym.spaces.Discrete(env.action_space.n + 1)

    @staticmethod
    def remote_action_index(action_space_n: int) -> int:
        return action_space_n - 1

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        if seed is not None:
            self._rng = np.random.default_rng([seed, self._RNG_SALT])
        elif self._rng is None:
            self._rng = np.random.default_rng()
        self._steps = 0
        if self.mode != "sham-remote":
            self._resample()
            self._stamp(obs)
        return obs, info

    def step(self, action):
        if self.mode in ("remote", "sham-remote"):
            pressed = action == self.tv_action
            env_action = 0 if pressed else action
        else:
            self._steps += 1
            pressed = self._steps % self.refresh_every == 0
            env_action = action
        obs, reward, terminated, truncated, info = super().step(env_action)
        if self.mode != "sham-remote":
            if pressed:
                self._resample()
            self._stamp(obs)
        return obs, reward, terminated, truncated, info

    def _resample(self) -> None:
        self._patch = self._rng.integers(0, 256, size=self.size, dtype=np.uint8)
        self._patch_up = None

    def _stamp(self, obs: np.ndarray) -> None:
        obs[self._region] = self._patch

    def render(self):
        frame = self.env.render()
        if frame is None or self._patch is None:
            return frame
        row, col = self.position
        h, w = self.observation_space.shape
        fh, fw = frame.shape[:2]
        r0, r1 = round(row * fh / h), round((row + self.size[0]) * fh / h)
        c0, c1 = round(col * fw / w), round((col + self.size[1]) * fw / w)
        if self._patch_up is None:
            self._patch_up = cv2.resize(self._patch, (c1 - c0, r1 - r0),
                                        interpolation=cv2.INTER_NEAREST)
        frame = frame.copy()
        frame[r0:r1, c0:c1] = self._patch_up[..., None]
        return frame


def check_tv_geometry(size, position, refresh_every, frame_shape=(84, 84)) -> None:
    ph, pw = size
    row, col = position
    h, w = frame_shape
    if ph < 1 or pw < 1:
        raise ValueError(f"TV patch size must be positive, got {ph}x{pw}")
    if row < 0 or col < 0 or row + ph > h or col + pw > w:
        raise ValueError(f"TV patch {ph}x{pw} at ({row}, {col}) exceeds the {h}x{w} frame")
    if refresh_every < 1:
        raise ValueError(f"--tv-refresh-every must be >= 1, got {refresh_every}")


def tv_region_slices(position, size):
    row, col = position
    ph, pw = size
    return slice(row, row + ph), slice(col, col + pw)


def check_tv_args_match(ckpt_args: dict, args) -> None:
    def _abort(name, old, new):
        raise SystemExit(
            f"--resume checkpoint was trained with --{name.replace('_', '-')}={old} "
            f"but this invocation sets {new}; a mismatched resume silently changes "
            f"the experiment. Pass the checkpoint's own --tv-* flags."
        )

    old_mode = ckpt_args.get("tv_mode", "off")
    if old_mode != args.tv_mode:
        _abort("tv_mode", old_mode, args.tv_mode)
    if args.tv_mode == "off":
        return
    for name, new in sorted(vars(args).items()):
        if not name.startswith("tv_") or name in ("tv_mode", "tv_diag_interval"):
            continue
        old = ckpt_args.get(name)
        if isinstance(old, (list, tuple)) or isinstance(new, (list, tuple)):
            old = tuple(old) if isinstance(old, (list, tuple)) else (old,)
            new = tuple(new) if isinstance(new, (list, tuple)) else (new,)
        if old != new:
            _abort(name, old, new)


def make_env(
    env_id: str,
    idx: int,
    capture_video: bool,
    run_name: str,
    videos_dir: str = "videos",
    video_episode_interval: int = 1,
    record_room_discovery: bool = False,
    clip_reward: bool = True,
    overlay_video: bool = False,
    tv_mode: str = "off",
    tv_size: tuple[int, int] = (12, 84),
    tv_position: tuple[int, int] = (0, 0),
    tv_refresh_every: int = 1,
):

    def thunk():
        render_mode = "rgb_array" if (idx == 0 and (capture_video or overlay_video)) else None
        env = gym.make(env_id, frameskip=1, render_mode=render_mode)
        env = RoomTracker(env)
        env = AtariPreprocessing(
            env,
            noop_max=30,
            frame_skip=4,
            screen_size=84,
            grayscale_obs=True,
            terminal_on_life_loss=False,
        )
        if tv_mode != "off":
            env = NoisyTVWrapper(env, mode=tv_mode, size=tuple(tv_size),
                                 position=tuple(tv_position), refresh_every=tv_refresh_every)
        env = FrameStackObservation(env, 4)
        env = RecordEpisodeStatistics(env)
        if clip_reward:
            env = ClipReward(env, -1, 1)
        if overlay_video:
            env = OverlayFrameProbe(env, active=(idx == 0))
        elif capture_video and idx == 0:
            if record_room_discovery:
                env = NewRoomRecorder(env, f"{videos_dir}/{run_name}/room_discovery")
            trigger = lambda ep, n=video_episode_interval: ep % n == 0
            env = RecordVideo(env, f"{videos_dir}/{run_name}", episode_trigger=trigger, disable_logger=True)
        return env

    return thunk


def compute_gae(rewards, values, done_buf, next_value, next_done,
                gamma, gae_lambda, episodic=True):
    num_steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    lastgaelam = 0
    for t in reversed(range(num_steps)):
        if t == num_steps - 1:
            nextnonterminal = (1.0 - next_done) if episodic else 1.0
            nextvalues = next_value
        else:
            nextnonterminal = (1.0 - done_buf[t + 1]) if episodic else 1.0
            nextvalues = values[t + 1]
        delta = rewards[t] + gamma * nextvalues * nextnonterminal - values[t]
        lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
        lastgaelam = lastgaelam * (1.0 - done_buf[t])
        advantages[t] = lastgaelam
    return advantages


def masked_mean(x, mask):
    return (x * mask).sum() / mask.sum().clamp(min=1.0)
