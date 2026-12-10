"""Evaluate the pinned EXACT checkpoint with MotionChallenge."""

from pathlib import Path

from verify_sources import verify

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    verify(root)
    from motion_challenge.runtime.mjwarp_entrypoint import main

    main(root)
