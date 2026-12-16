"""Short training pilots to choose the curvature-penalty caps.

Each pilot trains for a few epochs with ``train.OVERRIDES`` and a scaled
penalty cap, keeping the best epoch by validation loss as the original does, then runs the model gates of ``validate_model`` (without the MSM).
Models and a summary go to data/pilots/.
"""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from AlanineDipeptide.compute_data import FORCE_MATCHING_CONFIG
from AlanineDipeptide.train import train
from AlanineDipeptide.validate_model import DATA, validate

EPOCHS = 5
SCALES = (1.0, 0.1, 0.0)


def main():
    out = DATA / "pilots"
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for scale in SCALES:
        caps = dict(max_laplacian_penalty=FORCE_MATCHING_CONFIG["max_laplacian_penalty"] * scale,
                    max_hessian_penalty=FORCE_MATCHING_CONFIG["max_hessian_penalty"] * scale)
        print(f"\n=== penalty caps x{scale}: {caps} ===", flush=True)
        path = train(output=out / f"caps_x{scale}.pt", epochs=EPOCHS, patience=EPOCHS,
                     early_stop_min_delta=FORCE_MATCHING_CONFIG["early_stop_min_delta"], **caps)
        report = validate(path, output=None, msm=False)
        summary[str(scale)] = dict(caps=caps, models=report["models"], failures=report["failures"],
                                   training=json.loads(path.with_suffix(".json").read_text())["history"])
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
