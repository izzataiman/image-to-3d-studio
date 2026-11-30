import inspect
import os
import shutil
import time
import uuid
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from cloud_engines import run_trellis2

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Image to 3D Studio")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


def call_run_trellis2(
    input_path: str,
    preset: str,
    safe_faces: int,
    texture_size: int,
    export_3mf: bool,
):
    """Call run_trellis2 safely with a PIL Image (falling back to path if needed)."""
    sig = inspect.signature(run_trellis2)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    candidate_kwargs = {
        "preset": preset,
        "preset_name": preset,
        "speed_preset": preset,
        "quality_preset": preset,
        "decimation_target": safe_faces,
        "mesh_faces": safe_faces,
        "target_faces": safe_faces,
        "texture_size": texture_size,
        "export_3mf": export_3mf,
        "make_3mf": export_3mf,
        "convert_3mf": export_3mf,
        "include_3mf": export_3mf,
    }

    kwargs = {}
    for key, val in candidate_kwargs.items():
        if key in params:
            kwargs[key] = val

    if not kwargs and has_var_kw:
        kwargs = {
            "preset": preset,
            "decimation_target": safe_faces,
            "texture_size": texture_size,
            "export_3mf": export_3mf,
        }

    with Image.open(input_path) as img:
        pil_image = img.convert("RGB")

    t0 = time.perf_counter()
    try:
        result = run_trellis2(pil_image, **kwargs)
    except TypeError as exc:
        if "str, bytes or os.PathLike" in str(exc):
            result = run_trellis2(input_path, **kwargs)
        else:
            raise
    elapsed_fallback = time.perf_counter() - t0

    if isinstance(result, (tuple, list)):
        glb_src = result[0]
        threemf_src = result[1] if len(result) > 1 else None
        elapsed = result[2] if len(result) > 2 and isinstance(result[2], (int, float)) else elapsed_fallback
    else:
        glb_src = result
        threemf_src = None
        elapsed = elapsed_fallback

    return glb_src, threemf_src, elapsed


@app.get("/")
def serve_home():
    return FileResponse(BASE_DIR / "index.html")


@app.post("/api/generate")
def generate_3d(
    image: UploadFile = File(...),
    preset: str = Form("Fast Preview"),
    decimation_target: int = Form(100000),
    texture_size: int = Form(1024),
    export_3mf: bool = Form(False),
):
    job_id = uuid.uuid4().hex[:10]
    ext = Path(image.filename or "upload.png").suffix or ".png"
    input_path = UPLOAD_DIR / f"{job_id}{ext}"

    try:
        with input_path.open("wb") as buffer:
            shutil.copyfileobj(image.file, buffer)

        safe_faces = max(100000, int(decimation_target))
        glb_src, threemf_src, elapsed = call_run_trellis2(
            input_path=str(input_path),
            preset=preset,
            safe_faces=safe_faces,
            texture_size=int(texture_size),
            export_3mf=bool(export_3mf),
        )

        if not glb_src or not os.path.exists(glb_src):
            raise RuntimeError("TRELLIS.2 finished but did not return a valid .glb file path.")

        glb_name = f"model_{job_id}.glb"
        glb_dest = OUTPUT_DIR / glb_name
        shutil.copy2(glb_src, glb_dest)
        size_mb = f"{os.path.getsize(glb_dest) / (1024 * 1024):.2f} MB"

        threemf_url = None
        if threemf_src and os.path.exists(threemf_src):
            threemf_name = f"model_{job_id}.3mf"
            threemf_dest = OUTPUT_DIR / threemf_name
            shutil.copy2(threemf_src, threemf_dest)
            threemf_url = f"/outputs/{threemf_name}"

        return {
            "glb_url": f"/outputs/{glb_name}",
            "threemf_url": threemf_url,
            "elapsed": round(float(elapsed), 1),
            "faces": f"{safe_faces:,} faces",
            "texture_size": f"{int(texture_size)} px",
            "size_mb": size_mb,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        if input_path.exists():
            try:
                input_path.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    print("Image to 3D Studio running at http://127.0.0.1:7860")
    uvicorn.run(app, host="127.0.0.1", port=7860)
