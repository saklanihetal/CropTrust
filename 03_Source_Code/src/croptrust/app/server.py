"""Phase 7: CropTrust web app (FastAPI). Serves the upload page and POST /api/classify.

Run (from the repo root):
    python -m croptrust.app --arch convnext \\
        --checkpoint path/to/best.pt \\
        --feature-bank reports/phase3/features/convnext
    # then open http://127.0.0.1:8000

Without the trained checkpoint, `--demo` starts an untrained stand-in model so the page and
API can be tried end to end; every response then carries "demo": true and the page says so.
"""
import argparse
import io
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

STATIC = Path(__file__).parent / "static"
MAX_BYTES = 15 * 1024 * 1024


def create_app(service):
    app = FastAPI(title="CropTrust")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health():
        return {"ok": True, "arch": service.arch, "demo": service.demo, "feature_bank": service.bank_size,
                "adapted": service.adapted is not None}

    @app.get("/api/report")
    def report():
        from croptrust.app.report import build_report

        return build_report(service.arch, service.reports_dir, adapted=service.adapted is not None)

    @app.post("/api/classify")
    async def classify(file: UploadFile = File(...)):
        data = await file.read()
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "Image is larger than 15 MB.")
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except (UnidentifiedImageError, OSError):
            raise HTTPException(400, "That file is not an image CropTrust can read.")
        return service.classify(image)

    return app


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m croptrust.app")
    ap.add_argument("--arch", choices=("convnext", "vit"), default="convnext")
    ap.add_argument("--checkpoint", type=Path, help="Phase 2 best.pt for --arch")
    ap.add_argument("--feature-bank", type=Path,
                    help="Phase 3 feature cache folder (rows.csv + features.npy) or a .npy of training features")
    ap.add_argument("--reports", type=Path, default=Path("reports"), help="repo reports/ (Phase 4 T, Phase 5 thresholds)")
    ap.add_argument("--adapted", type=Path,
                    help="Phase 9 farm-adapted rule (reports/phase9/<arch>/adapted_rule.npz)")
    ap.add_argument("--demo", action="store_true", help="untrained stand-in model, to try the app without a checkpoint")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)

    import uvicorn

    from croptrust.app.service import CropTrustService

    service = CropTrustService(a.arch, a.checkpoint, a.feature_bank, a.reports, demo=a.demo, adapted=a.adapted)
    print(f"CropTrust ({a.arch}{', DEMO' if a.demo else ''}{', farm-adapted' if a.adapted else ''}) on http://{a.host}:{a.port}")
    uvicorn.run(create_app(service), host=a.host, port=a.port, log_level="warning")
    return 0
