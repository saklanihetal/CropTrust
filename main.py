"""Step 10 of the manual: run the CropTrust web application.

    python main.py --arch convnext --checkpoint <ckpt>/best.pt --feature-bank cache/convnext
    python main.py --demo                    # untrained stand-in model, to try the page
Then open http://127.0.0.1:8000
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # works without pip install -e .

from croptrust.app.server import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
