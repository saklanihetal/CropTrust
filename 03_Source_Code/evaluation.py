"""Steps 7-9 of the manual: fit the trust layer, certify the rule and evaluate (CPU).

    python evaluation.py calibrate --arch convnext --features-dir cache/convnext \\
                                   --val-features-dir cache/convnext_val --out-dir reports/phase4/convnext
    python evaluation.py certify   --arch convnext
    python evaluation.py ood       --arch convnext --features-dir cache/convnext ...
    python evaluation.py metrics   --arch convnext --features-dir cache/convnext \\
                                   --phase4-dir reports/phase4/convnext --out-dir reports/final_eval/convnext
    python evaluation.py figures   --cache convnext=cache/convnext --cache vit=cache/vit
    python evaluation.py farms     --arch convnext --checkpoint <ckpt>/best.pt ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # works without pip install -e .

from croptrust.cli import dispatch

COMMANDS = {
    "calibrate": ("croptrust.evaluate_calibration", "temperature scaling and conformal sets (Algorithms 4-5)"),
    "certify": ("croptrust.phase5_fixed_rule", "fit and certify the two-step rule (Algorithm 6)"),
    "ood": ("croptrust.evaluate_ood", "familiarity scores: AUROC, FPR@95%TPR"),
    "metrics": ("croptrust.final_evaluation", "every metric: F1, confusion, ECE, risk bound"),
    "figures": ("croptrust.final_eval_report", "figures and markdown report of the metrics"),
    "farms": ("croptrust.phase9_unseen_farms", "leave-one-farm-out study (Algorithm 8)"),
}

if __name__ == "__main__":
    raise SystemExit(dispatch("evaluation.py", __doc__.splitlines()[0], COMMANDS))
