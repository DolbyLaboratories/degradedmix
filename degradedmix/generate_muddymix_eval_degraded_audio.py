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

import argparse
import json
import logging
import random
import typing as tp
from pathlib import Path

import pandas as pd
import torch
import torchaudio as ta  # type: ignore[import-untyped]
from tqdm import tqdm  # type: ignore[import-untyped]

from degradedmix.utils.audio_degrader import AudioDegrader

logger = logging.getLogger(__name__)

DEFAULT_SPLITS = ["val", "test", "train"]
DEFAULT_AUDIO_REL_PATH = Path("remix_global") / "target_mix.wav"


def parse_degrader_kwargs(json_path: tp.Optional[Path]) -> dict[str, tp.Any]:
    if json_path is None:
        return {}

    assert json_path.exists(), f"Degrader config file not found: {json_path}"
    with json_path.open("r", encoding="utf-8") as f:
        parsed = json.load(f)
    assert isinstance(parsed, dict), "Degrader config must be a JSON object"
    return parsed


def load_split_ids(meta_dir: Path, split: str) -> list[str]:
    metadata_path = meta_dir / f"{split}.csv"
    assert metadata_path.exists(), f"Missing split metadata: {metadata_path}"

    metadata = pd.read_csv(metadata_path, header=None)
    sample_ids = metadata[0].astype(str).tolist()
    logger.info("Loaded %d ids from %s", len(sample_ids), metadata_path)
    return sample_ids


def get_mix_path(muddymix_root: Path, sample_id: str, rel_audio_path: Path) -> Path:
    movie_id = sample_id.rsplit("_", 1)[0]
    return muddymix_root / movie_id / "sub_video" / sample_id / rel_audio_path


def get_degraded_output_path(input_path: Path, suffix: str) -> Path:
    return input_path.with_name(f"{input_path.stem}{suffix}{input_path.suffix}")


def generate_degraded_file(
    input_path: Path,
    output_path: Path,
    degrader: AudioDegrader,
) -> None:
    audio, sr = ta.load(input_path)
    degrader.sample_rate = sr  # Ensure degrader uses the correct sample rate
    degraded = degrader(audio)
    ta.save(output_path, degraded, sr)


def process_split(
    split: str,
    sample_ids: list[str],
    muddymix_root: Path,
    rel_audio_path: Path,
    output_suffix: str,
    degrader_kwargs: dict[str, tp.Any],
    overwrite: bool,
    dry_run: bool,
    limit: tp.Optional[int],
) -> tuple[int, int, int]:
    written, skipped, missing = 0, 0, 0
    ids = sample_ids[:limit] if limit is not None else sample_ids
    degrader = AudioDegrader(
        sample_rate=48000,
        split=split,
        enabled=True,
        **degrader_kwargs,
    )

    for sample_id in tqdm(ids, desc=f"{split}: degrading"):
        mix_path = get_mix_path(muddymix_root, sample_id, rel_audio_path)
        if not mix_path.exists():
            logger.warning("Missing source mix file: %s", mix_path)
            missing += 1
            continue

        out_path = get_degraded_output_path(mix_path, output_suffix)
        if out_path.exists() and not overwrite:
            skipped += 1
            continue

        if dry_run:
            logger.info("[dry-run] %s -> %s", mix_path, out_path)
            written += 1
            continue

        out_path.parent.mkdir(parents=True, exist_ok=True)
        generate_degraded_file(mix_path, out_path, degrader)
        written += 1

    return written, skipped, missing


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate DegradedMix eval audios for val/test/train and save them next "
            "to the undegraded files."
        )
    )
    parser.add_argument(
        "--muddymix-root",
        type=Path,
        required=True,
        help="Root path of MuddyMix dataset.",
    )
    parser.add_argument(
        "--meta-dir",
        type=Path,
        default=Path("metadata"),
        help=("Path to directory containing metadata files."),
    )
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=DEFAULT_SPLITS,
        help="Splits to process. Defaults to: val test train",
    )
    parser.add_argument(
        "--audio-rel-path",
        type=Path,
        default=DEFAULT_AUDIO_REL_PATH,
        help="Relative path from subclip dir to undegraded mix file.",
    )
    parser.add_argument(
        "--output-suffix",
        type=str,
        default=".degraded",
        help="Suffix inserted before .wav extension for output files.",
    )
    parser.add_argument(
        "--degrader-config-json",
        type=Path,
        default=None,
        help=(
            "Optional JSON object of kwargs passed to AudioDegrader, excluding "
            "sample_rate and enabled."
        ),
    )
    parser.add_argument(
        "--bg-noise-root",
        type=Path,
        default=None,
        help="Optional background noise dataset root passed to AudioDegrader.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing degraded files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print planned file operations.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of samples per split (for debugging).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Random seed for reproducible degradations.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Log verbosity.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    assert (
        args.muddymix_root.exists()
    ), f"MuddyMix root does not exist: {args.muddymix_root}"
    assert args.meta_dir.exists(), f"Meta dir does not exist: {args.meta_dir}"
    assert args.output_suffix.startswith("."), "Output suffix must start with a dot"
    assert not args.output_suffix.endswith("."), "Output suffix must not end with a dot"

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    degrader_kwargs = parse_degrader_kwargs(args.degrader_config_json)
    if args.bg_noise_root is not None:
        degrader_kwargs["bg_noise_root"] = args.bg_noise_root

    # Ensure script behavior applies degradations on eval splits regardless of
    # training-only dataset gating.
    degrader_kwargs.pop("enabled", None)
    degrader_kwargs.pop("sample_rate", None)

    total_written, total_skipped, total_missing = 0, 0, 0
    for split in args.splits:
        sample_ids = load_split_ids(args.meta_dir, split)
        written, skipped, missing = process_split(
            split=split,
            sample_ids=sample_ids,
            muddymix_root=args.muddymix_root,
            rel_audio_path=args.audio_rel_path,
            output_suffix=args.output_suffix,
            degrader_kwargs=degrader_kwargs,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
            limit=args.limit,
        )
        total_written += written
        total_skipped += skipped
        total_missing += missing

        logger.info(
            "Split=%s done: written=%d skipped=%d missing=%d",
            split,
            written,
            skipped,
            missing,
        )

    logger.info(
        "All done: written=%d skipped=%d missing=%d",
        total_written,
        total_skipped,
        total_missing,
    )


if __name__ == "__main__":
    main()
