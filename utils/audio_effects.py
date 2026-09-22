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

import typing as tp

from pysndfx import AudioEffectsChain  # type: ignore[import-untyped]


def get_audio_effects_chains() -> tp.Dict[str, tp.Callable]:
    """Get a dictionary of audio effects chains.

    Returns:
        tp.Dict[str, AudioEffectsChain]: Dictionary of audio effects chains.
    """
    effects_chains: tp.Dict[str, tp.Callable] = {}

    effects_chains["vol"] = vol
    effects_chains["reverb"] = reverb
    effects_chains["pitch"] = pitch
    effects_chains["phaser"] = phaser
    effects_chains["overdrive"] = overdrive
    effects_chains["delay"] = delay
    effects_chains["highpass"] = highpass
    effects_chains["lowpass"] = lowpass
    return effects_chains


def get_audio_effects_chains_parameters() -> tp.Dict[str, tp.Dict[str, tp.Any]]:
    """Get a dictionary of audio effects chain parameters.

    Returns:
        tp.Dict[str, tp.Dict[str, tp.Any]]: Dictionary of audio effects chain parameter ranges.
    """
    effects_params: tp.Dict[str, tp.Dict[str, tp.Any]] = {}

    effects_params["vol"] = {"gain": (-10, 20)}
    effects_params["reverb"] = {
        "reverberance": (30, 100),
        "hf_damping": (30, 100),
        "room_scale": (50, 100),
    }
    effects_params["pitch"] = {"shift": (-500, 500)}
    effects_params["phaser"] = {
        "speed": (0.3, 2),
        "decay": (0.3, 0.5),
        "delay": (1, 5),
    }
    effects_params["overdrive"] = {"gain": (10, 30)}
    effects_params["delay"] = {"delay": (15, 100), "decay": (0.2, 1)}
    effects_params["highpass"] = {"frequency": (400.0, 2000.0)}
    effects_params["lowpass"] = {"frequency": (200.0, 2500.0)}
    return effects_params


def vol(gain: float) -> tuple[AudioEffectsChain, str]:
    """Get a volume adjustment audio effects chain.

    Args:
        gain (float): Gain in dB.

    Returns:
        tuple[AudioEffectsChain, str]: Volume adjustment audio effects chain and a description string.
    """
    desc = f"{'Increasing' if gain > 0 else 'Decreasing'} volume by {abs(gain):.1f} decibels"
    return AudioEffectsChain().gain(gain), desc


def reverb(
    reverberance=50,
    hf_damping=50,
    room_scale=100,
    stereo_depth=100,
    pre_delay=20,
    wet_gain=0,
    wet_only=False,
) -> tuple[AudioEffectsChain, str]:
    """Get a reverb audio effects chain.

    Args:
        reverberance (int, optional): Reverberance percentage. Defaults to 50.
    Returns:
        tuple[AudioEffectsChain, str]: Reverb audio effects chain and a description string.
    """
    desc = (
        f"Applying reverb with {reverberance:.0f}% reverberance, {hf_damping:.0f}% HF damping, "
        f"and {room_scale:.0f}% room scale"
    )
    return (
        AudioEffectsChain().reverb(
            reverberance=reverberance,
            hf_damping=hf_damping,
            room_scale=room_scale,
            stereo_depth=stereo_depth,
            pre_delay=pre_delay,
            wet_gain=wet_gain,
            wet_only=wet_only,
        ),
        desc,
    )


def pitch(
    shift, use_tree=False, segment=82, search=14.68, overlap=12
) -> tuple[AudioEffectsChain, str]:
    """Get a pitch shift audio effects chain.

    Args:
        semitones (float): Number of semitones to shift.

    Returns:
        tuple[AudioEffectsChain, str]: Pitch shift audio effects chain and a description string.
    """
    desc = f"Shifting pitch by {shift:.0f} semitones"
    return (
        AudioEffectsChain().pitch(
            shift, use_tree=use_tree, segment=segment, search=search, overlap=overlap
        ),
        desc,
    )


def phaser(
    gain_in=0.9,
    gain_out=0.8,
    delay=1,
    decay=0.25,
    speed=2,
    triangular=False,
) -> tuple[AudioEffectsChain, str]:
    """Get a phaser audio effects chain.

    Args:
        gain_in (float, optional): Input gain. Defaults to 0.9.
        gain_out (float, optional): Output gain. Defaults to 0.8.
        delay (int, optional): Delay in milliseconds. Defaults to 1.
        decay (float, optional): Decay factor. Defaults to 0.25.
        speed (int, optional): Speed in Hz. Defaults to 2.
        triangular (bool, optional): Use triangular waveform. Defaults to False.

    Returns:
        tuple[AudioEffectsChain, str]: Phaser audio effects chain and a description string.
    """
    delay = int(delay)
    desc = (
        f"Applying phaser with input gain {gain_in:.2f}, output gain {gain_out:.2f}, "
        f"delay {delay} ms, decay {decay:.2f}, and speed {speed:.2f} Hz"
    )
    return (
        AudioEffectsChain().phaser(
            gain_in=gain_in,
            gain_out=gain_out,
            delay=delay,
            decay=decay,
            speed=speed,
            triangular=triangular,
        ),
        desc,
    )


def overdrive(
    gain=20,
) -> tuple[AudioEffectsChain, str]:
    """Get an overdrive audio effects chain.

    Args:
        gain (int, optional): Gain percentage. Defaults to 20.

    Returns:
        tuple[AudioEffectsChain, str]: Overdrive audio effects chain and a description string.
    """
    gain = int(gain)
    desc = f"Applying overdrive with {gain:.0f}% gain"
    return AudioEffectsChain().overdrive(gain=gain), desc


def delay(
    gain_in=0.8, gain_out=0.5, delay=None, decay=None, parallel=False
) -> tuple[AudioEffectsChain, str]:
    """Get a delay audio effects chain.

    Args:
        gain_in (float, optional): Input gain. Defaults to 0.8.
        gain_out (float, optional): Output gain. Defaults to 0.5.
        delay (int, optional): Delay time in milliseconds. Defaults to None.
        decay (float, optional): Decay factor. Defaults to None.
        parallel (bool, optional): Use parallel delay. Defaults to False.

    Returns:
        tuple[AudioEffectsChain, str]: Delay audio effects chain and a description string.
    """
    delays = [delay] if delay is not None else None
    decays = [decay] if decay is not None else None
    delay_desc = f"delays {delay:.0f}" if delay else "no delays"
    decay_desc = f"decays {decay:.2f}" if decay else "no decays"
    desc = (
        f"Applying delay with input gain {gain_in}, output gain {gain_out}, "
        f"{delay_desc}, {decay_desc}, and {'parallel' if parallel else 'serial'} mode"
    )
    return (
        AudioEffectsChain().delay(
            gain_in=gain_in,
            gain_out=gain_out,
            delays=delays,
            decays=decays,
            parallel=parallel,
        ),
        desc,
    )


def highpass(
    frequency: float,
) -> tuple[AudioEffectsChain, str]:
    """Get a highpass filter audio effects chain.

    Args:
        frequency (float): Cutoff frequency in Hz.

    Returns:
        tuple[AudioEffectsChain, str]: Highpass filter audio effects chain and a description string.
    """
    desc = f"Applying highpass filter with cutoff frequency {frequency:.0f} Hz"
    return AudioEffectsChain().highpass(frequency), desc


# TODO: max cutoff is a bit too low
def lowpass(
    frequency: float,
) -> tuple[AudioEffectsChain, str]:
    """Get a lowpass filter audio effects chain.

    Args:
        frequency (float): Cutoff frequency in Hz.

    Returns:
        tuple[AudioEffectsChain, str]: Lowpass filter audio effects chain and a description string.
    """
    desc = f"Applying lowpass filter with cutoff frequency {frequency:.0f} Hz"
    return AudioEffectsChain().lowpass(frequency), desc
