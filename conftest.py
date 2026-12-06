"""Cross-stack conformance tests for drone_simulation & terminal_guidance.

Run from the repository root::

    pytest tests/ -v

These tests pin the two packages together:

* shared frame-annotated scenarios (drone_simulation/scenario_io.py) load,
  convert between ENU/NED losslessly, and adapt to each stack;
* terminal_guidance's NED target stepper produces bit-identical
  trajectories to drone_simulation's ENU motion models for the same
  scenario (frame-converted);
* terminal_guidance's SphericalKalmanFilter produces identical state
  estimates to drone_simulation's RadarTracker for the same measurement
  stream.

Each package also keeps its own test suite (run them from inside the
package directories).
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
for _pkg in ("drone_simulation", "terminal_guidance"):
    _path = REPO_ROOT / _pkg
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
