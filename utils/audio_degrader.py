# Copyright (c) 2026 Dolby Laboratories. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are
# met:
#
# * Redistributions of source code must retain the above copyright
#   notice, this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright
#   notice, this list of conditions and the following disclaimer in the
#   documentation and/or other materials provided with the distribution.
# * Neither the name of Dolby Laboratories nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
# IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
# TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
# PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
# THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

from __future__ import annotations

import logging
import random
import re
import typing as tp
import warnings
from pathlib import Path

import numpy as np
import torch
import torchaudio  # type: ignore[import-untyped]
from torch import Tensor, nn
from torchaudio import functional as AF  # type: ignore[import-untyped]

from .audio_effects import highpass as highpass_fx
from .audio_effects import lowpass as lowpass_fx
from .audio_effects import reverb as reverb_fx

logger = logging.getLogger(__name__)

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}

# Use audio from one recording location for each split to avoid data
# leakage between train/val/test.
WHAM_TRAIN_LOCATIONS = {
    "loc05",
    "loc19",
    "loc17",
    "loc10",
    "loc38",
    "loc09",
    "loc07",
    "loc33",
    "loc26",
    "loc25",
    "loc37",
    "loc32",
    "loc43",
    "loc00",
    "loc08",
    "loc27",
    "loc20",
    "loc02",
    "loc18",
    "loc42",
    "loc01",
    "loc24",
}
WHAM_VAL_LOCATIONS = {
    "loc23",
    "loc15",
    "loc41",
    "loc14",
    "loc16",
    "loc03",
    "loc39",
    "loc35",
    "loc34",
    "loc28",
    "loc40",
}
WHAM_TEST_LOCATIONS = {
    "loc04",
    "loc06",
    "loc36",
    "loc29",
    "loc31",
    "loc11",
    "loc30",
    "loc21",
    "loc12",
    "loc22",
    "loc13",
}
WHAM_LOCATIONS_BY_SPLIT = {
    "train": WHAM_TRAIN_LOCATIONS,
    "val": WHAM_VAL_LOCATIONS,
    "test": WHAM_TEST_LOCATIONS,
}
WHAM_NOISE_FILENAME_RE = re.compile(r"^file\d+_\d+_(loc\d+)_day\d+\.wav$")


class AudioDegrader(nn.Module):
    """Audio degradation transform for mixed audio augmentation.

    Applies a randomized subset of degradations:
    - Highpass filtering
    - Lowpass filtering
    - Reverb
    - Background noise mixing from a noise dataset
    """

    def __init__(
        self,
        sample_rate: int,
        split: str = "train",
        enabled: bool = True,
        apply_prob: float = 0.5,
        highpass_prob: float = 0.33,
        lowpass_prob: float = 0.33,
        reverb_prob: float = 0.33,
        noise_prob: float = 0.33,
        highpass_hz_range: tuple[float, float] = (120.0, 1400.0),
        lowpass_hz_range: tuple[float, float] = (1800.0, 9000.0),
        reverb_reverberance_range: tuple[float, float] = (30.0, 100.0),
        reverb_hf_damping_range: tuple[float, float] = (30.0, 100.0),
        reverb_room_scale_range: tuple[float, float] = (50.0, 100.0),
        reverb_stereo_depth_range: tuple[float, float] = (100.0, 100.0),
        reverb_pre_delay_range: tuple[float, float] = (20.0, 20.0),
        reverb_wet_gain_range: tuple[float, float] = (0.0, 0.0),
        reverb_wet_only_prob: float = 0.0,
        noise_snr_db_range: tuple[float, float] = (6.0, 25.0),
        bg_noise_root: tp.Optional[tp.Union[str, Path]] = None,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.split = split.lower().strip()
        self.enabled = enabled

        self.apply_prob = apply_prob
        self.highpass_prob = highpass_prob
        self.lowpass_prob = lowpass_prob
        self.reverb_prob = reverb_prob
        self.noise_prob = noise_prob

        self.highpass_hz_range = highpass_hz_range
        self.lowpass_hz_range = lowpass_hz_range
        self.reverb_reverberance_range = reverb_reverberance_range
        self.reverb_hf_damping_range = reverb_hf_damping_range
        self.reverb_room_scale_range = reverb_room_scale_range
        self.reverb_stereo_depth_range = reverb_stereo_depth_range
        self.reverb_pre_delay_range = reverb_pre_delay_range
        self.reverb_wet_gain_range = reverb_wet_gain_range
        self.reverb_wet_only_prob = reverb_wet_only_prob
        self.noise_snr_db_range = noise_snr_db_range

        self.bg_noise_root = Path(bg_noise_root) if bg_noise_root is not None else None
        self._noise_files: list[Path] = []
        if self.bg_noise_root is not None:
            self._noise_files = self._collect_noise_files(self.bg_noise_root)
            if not self._noise_files:
                logger.warning(
                    "AudioDegrader enabled with bg_noise_root=%s but no audio files were found.",
                    self.bg_noise_root,
                )

    def _collect_noise_files(self, root: Path) -> list[Path]:
        if not root.exists() or not root.is_dir():
            logger.warning(
                "Background noise root does not exist or is not a dir: %s", root
            )
            return []

        files: list[Path] = []
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS:
                files.append(path)

        split_locations = WHAM_LOCATIONS_BY_SPLIT.get(self.split)
        if split_locations is None:
            return files

        wham_files = [
            path
            for path in files
            if self._matches_wham_split(path.name, split_locations)
        ]

        # Fallback for non-WHAM datasets: keep prior behavior and do not hard-fail.
        if not wham_files:
            logger.warning(
                "No WHAM-style noise files matched split='%s' under %s. "
                "Falling back to all discovered noise files.",
                self.split,
                root,
            )
            return files
        return wham_files

    @staticmethod
    def _matches_wham_split(filename: str, split_locations: set[str]) -> bool:
        match = WHAM_NOISE_FILENAME_RE.match(filename)
        if match is None:
            return False
        location = match.group(1)
        return location in split_locations

    def _sample_uniform(self, value_range: tuple[float, float]) -> float:
        low, high = value_range
        if high < low:
            low, high = high, low
        return random.uniform(low, high)

    def _ensure_2d_audio(self, audio: Tensor) -> tuple[Tensor, bool]:
        if audio.ndim == 1:
            return audio.unsqueeze(0), True
        if audio.ndim == 2:
            return audio, False
        raise ValueError(
            f"Expected audio ndim in [1, 2], got shape={tuple(audio.shape)}"
        )

    def _apply_highpass(self, audio_2d: Tensor) -> Tensor:
        cutoff_hz = self._sample_uniform(self.highpass_hz_range)
        effect_chain, _ = highpass_fx(frequency=cutoff_hz)
        return self._apply_pysndfx_effect(audio_2d, effect_chain)

    def _apply_lowpass(self, audio_2d: Tensor) -> Tensor:
        cutoff_hz = self._sample_uniform(self.lowpass_hz_range)
        effect_chain, _ = lowpass_fx(frequency=cutoff_hz)
        return self._apply_pysndfx_effect(audio_2d, effect_chain)

    def _apply_pysndfx_effect(self, audio_2d: Tensor, effect_chain: tp.Any) -> Tensor:
        """Apply a pysndfx effect chain channel-wise and preserve input shape."""
        in_device = audio_2d.device
        in_dtype = audio_2d.dtype
        audio_np = audio_2d.detach().cpu().numpy()

        out_channels: list[np.ndarray] = []
        for ch_audio in audio_np:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                effected = effect_chain(ch_audio, sample_in=self.sample_rate)
            out_channels.append(np.asarray(effected, dtype=np.float32))

        out_np = np.stack(out_channels, axis=0)
        out = torch.from_numpy(out_np).to(device=in_device, dtype=in_dtype)
        return out

    def _apply_reverb(self, audio_2d: Tensor) -> Tensor:
        reverberance = int(round(self._sample_uniform(self.reverb_reverberance_range)))
        hf_damping = int(round(self._sample_uniform(self.reverb_hf_damping_range)))
        room_scale = int(round(self._sample_uniform(self.reverb_room_scale_range)))
        stereo_depth = int(round(self._sample_uniform(self.reverb_stereo_depth_range)))
        pre_delay = int(round(self._sample_uniform(self.reverb_pre_delay_range)))
        wet_gain = int(round(self._sample_uniform(self.reverb_wet_gain_range)))
        wet_only = random.random() < self.reverb_wet_only_prob

        effect_chain, _ = reverb_fx(
            reverberance=reverberance,
            hf_damping=hf_damping,
            room_scale=room_scale,
            stereo_depth=stereo_depth,
            pre_delay=pre_delay,
            wet_gain=wet_gain,
            wet_only=wet_only,
        )
        return self._apply_pysndfx_effect(audio_2d, effect_chain)

    def _fit_noise_length(self, noise: Tensor, target_samples: int) -> Tensor:
        if noise.shape[-1] == target_samples:
            return noise

        if noise.shape[-1] > target_samples:
            max_offset = noise.shape[-1] - target_samples
            offset = random.randint(0, max_offset)
            return noise[..., offset : offset + target_samples]

        repeats = (target_samples + noise.shape[-1] - 1) // noise.shape[-1]
        repeated = noise.repeat(1, repeats)
        return repeated[..., :target_samples]

    def _load_noise_audio(
        self, target_channels: int, target_samples: int
    ) -> tp.Optional[Tensor]:
        if not self._noise_files:
            return None

        noise_path = random.choice(self._noise_files)
        try:
            noise, sr = torchaudio.load(noise_path.as_posix())
            if sr != self.sample_rate:
                noise = AF.resample(noise, orig_freq=sr, new_freq=self.sample_rate)

            if noise.shape[0] != target_channels:
                if noise.shape[0] == 1 and target_channels > 1:
                    noise = noise.repeat(target_channels, 1)
                else:
                    noise = noise.mean(dim=0, keepdim=True).repeat(target_channels, 1)

            return self._fit_noise_length(noise, target_samples)
        except Exception as exc:
            logger.debug("Failed to load noise file %s: %s", noise_path, exc)
            return None

    def _add_background_noise(self, audio_2d: Tensor) -> Tensor:
        noise = self._load_noise_audio(
            target_channels=audio_2d.shape[0], target_samples=audio_2d.shape[-1]
        )
        if noise is None:
            return audio_2d

        noise = noise.to(device=audio_2d.device, dtype=audio_2d.dtype)

        audio_rms = torch.sqrt(torch.mean(audio_2d.pow(2)) + 1e-8)
        noise_rms = torch.sqrt(torch.mean(noise.pow(2)) + 1e-8)
        target_snr_db = self._sample_uniform(self.noise_snr_db_range)
        snr_gain = 10.0 ** (-target_snr_db / 20.0)

        target_noise_rms = audio_rms * snr_gain
        noise_scale = target_noise_rms / (noise_rms + 1e-8)
        return audio_2d + noise * noise_scale

    def _peak_limit(self, audio_2d: Tensor) -> Tensor:
        peak = torch.max(torch.abs(audio_2d)).item()
        if peak > 0.999:
            audio_2d = audio_2d * (0.999 / peak)
        return audio_2d

    def forward(self, audio: Tensor) -> Tensor:
        """Apply degradations to audio tensor.

        Args:
                audio (Tensor): Shape [T] or [C, T].

        Returns:
                Tensor: Degraded audio with same shape as input.
        """
        if not self.enabled or random.random() > self.apply_prob:
            return audio

        input_dtype = audio.dtype
        audio_2d, squeezed = self._ensure_2d_audio(audio)
        audio_2d = audio_2d.float()

        if random.random() < self.noise_prob:
            audio_2d = self._add_background_noise(audio_2d)
        if random.random() < self.highpass_prob:
            audio_2d = self._apply_highpass(audio_2d)
        if random.random() < self.lowpass_prob:
            audio_2d = self._apply_lowpass(audio_2d)
        if random.random() < self.reverb_prob:
            audio_2d = self._apply_reverb(audio_2d)

        audio_2d = self._peak_limit(audio_2d)
        if input_dtype != audio_2d.dtype:
            audio_2d = audio_2d.to(dtype=input_dtype)
        return audio_2d.squeeze(0) if squeezed else audio_2d
