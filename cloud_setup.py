"""Install mazgu_tts without replacing Colab/Kaggle's PyTorch build."""

from __future__ import annotations

import argparse
import subprocess
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify the environment without installing packages.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.check_only:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-r",
                "requirements-colab.txt",
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-e",
                ".",
                "--no-deps",
            ],
            check=True,
        )

    import torch
    import torchaudio

    print(f"torch={torch.__version__}")
    print(f"torchaudio={torchaudio.__version__}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"cuda_device={torch.cuda.get_device_name(0)}")

    import mazgu_tts

    print(f"mazgu_tts import={mazgu_tts.__file__}")


if __name__ == "__main__":
    main()
