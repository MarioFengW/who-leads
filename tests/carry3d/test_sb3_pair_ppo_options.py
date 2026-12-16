"""PPO step-size options of scripts/carry3d/sb3_pair.py: --lr, --n-epochs, --gae-lambda, --kl-adaptive."""
import csv
import subprocess
import sys

import pytest

sys.path.insert(0, "scripts/carry3d")
from sb3_pair import KL_LR_RANGE, kl_adapt  # noqa: E402


def test_kl_adapt_rule_and_clamp():
    assert kl_adapt(3e-4, 0.05, 0.01) == pytest.approx(2e-4)  # KL above 2 x target: / 1.5
    assert kl_adapt(3e-4, 0.002, 0.01) == pytest.approx(4.5e-4)  # KL under target / 2: x 1.5
    assert kl_adapt(3e-4, 0.01, 0.01) == 3e-4  # in band: unchanged
    assert kl_adapt(KL_LR_RANGE[0], 1.0, 0.01) == KL_LR_RANGE[0]
    assert kl_adapt(KL_LR_RANGE[1], 0.0, 0.01) == KL_LR_RANGE[1]


def test_ppo_option_guards_and_tiny_run(tmp_path):
    base = [sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(tmp_path / "x")]
    for extra in (["--lr", "0"], ["--lr", "0.5"], ["--n-epochs", "0"], ["--gae-lambda", "1.5"],
                  ["--kl-adaptive", "0"], ["--kl-adaptive", "0.01", "--lr-decay"],
                  ["--init-from", str(tmp_path), "--lr", "1e-4"]):
        r = subprocess.run(base + extra, capture_output=True, text=True, timeout=120)
        assert r.returncode == 2, (extra, r.stderr[-400:])
    run = tmp_path / "run"
    r = subprocess.run([sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(run), "--task", "onepost",
                        "--lanes", "1", "--n-steps", "64", "--batch-size", "64", "--robot-steps", "512",
                        "--eval-scenes", "1", "--eval-modes", "both", "--both-informed-frac", "1.0",
                        "--lr", "1e-4", "--n-epochs", "3", "--gae-lambda", "0.9", "--kl-adaptive", "0.01"],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    rows = list(csv.DictReader(open(run / "progress.csv")))
    lrs = [float(x["kl_adaptive/lr"]) for x in rows if x.get("kl_adaptive/lr")]
    assert lrs and lrs[0] == pytest.approx(1e-4)
    assert all(KL_LR_RANGE[0] <= v <= KL_LR_RANGE[1] for v in lrs)
    sb = [float(x["train/learning_rate"]) for x in rows if x.get("train/learning_rate")]
    assert sb and sb[0] == pytest.approx(lrs[0])  # the optimizer used the rate the callback set
