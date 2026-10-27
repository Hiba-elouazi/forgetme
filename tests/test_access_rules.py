"""Training, unlearning and stopping code must never touch H_eval or the test set.

Only evaluation/ and the runner (which hands data to evaluation) may name them.
"""

import re
from pathlib import Path

FORBIDDEN = re.compile(r"\bh_eval\b|\.test\b|x_test|y_test")
GUARDED = ["models", "unlearning", "calibrate", "tune.py", "stopping.py"]  # may use the oracle only
ROOT = Path(__file__).resolve().parents[1] / "src" / "forgetme"


def test_guarded_packages_never_reference_held_out_data():
    offenders = []
    for pkg in GUARDED:
        paths = [ROOT / pkg] if pkg.endswith(".py") else (ROOT / pkg).rglob("*.py")
        for path in paths:
            for i, line in enumerate(path.read_text().splitlines(), 1):
                code = line.split("#", 1)[0]
                if FORBIDDEN.search(code):
                    offenders.append(f"{path.relative_to(ROOT)}:{i}: {line.strip()}")
    assert not offenders, "Held-out data referenced outside evaluation:\n" + "\n".join(offenders)
