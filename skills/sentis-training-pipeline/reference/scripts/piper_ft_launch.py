#!/usr/bin/env python3
"""Thin launcher for piper.train: allowlist the pickle globals baked into the
official piper checkpoints BEFORE Lightning's _parse_ckpt_path torch.load's the
resume ckpt with weights_only=True (torch 2.6+ default). Without this, resuming
from an rhasspy checkpoint dies on `pathlib.PosixPath` (and friends).

Usage: identical to the CLI — `python3 piper_ft_launch.py fit --data.* --model.* --trainer.* --ckpt_path ...`
Trusted-source only: these globals are from the official rhasspy/piper-checkpoints ckpts.
"""
import torch

# Lightning's _parse_ckpt_path + VitsModel.load_from_checkpoint call torch.load with
# weights_only=True (torch 2.6+ default); the official rhasspy ckpts embed pathlib.PosixPath
# globals that the safe unpickler rejects, and add_safe_globals doesn't cover every internal
# call site. Force weights_only=False for this trusted-source run.
_orig_load = torch.load
def _load(*a, **k):
    k["weights_only"] = False
    return _orig_load(*a, **k)
torch.load = _load

from piper.train.__main__ import main  # noqa: E402

if __name__ == "__main__":
    main()
