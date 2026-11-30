# Image to 3D Studio

A lightweight web application that turns a single object photo into a full-color PBR 3D model (`.GLB` and `.3MF`) using a FastAPI backend, custom HTML/CSS frontend, and cloud-hosted **Microsoft TRELLIS.2** inference.

## Features
- **Custom Studio UI:** Drag-and-drop upload, speed/quality presets (`Fast Preview`, `Balanced`, `HD Detail`), synchronized loading animations with a live elapsed timer, and an interactive `<model-viewer>` 3D stage.
- **Hybrid Cloud Architecture:** Offloads heavy 3D reconstruction to cloud GPUs so the app runs smoothly on low-spec hardware and free CPU hosting.
- **Multi-Format Export:** Outputs full-color `.GLB` files with optional local `.3MF` conversion for Windows 3D viewers and 3D slicers.

## Tech Stack
- **Frontend:** HTML5, CSS3, Vanilla JS, Google `<model-viewer>`
- **Backend:** Python, FastAPI, Uvicorn
- **3D & AI Pipeline:** `gradio_client`, `Pillow`, `trimesh`, Microsoft `TRELLIS.2`

## Run Locally
```bash
pip install -r requirements.txt
export HF_TOKEN="your_huggingface_token"   # PowerShell: $env:HF_TOKEN="your_token"
python app.py
```

Open `http://127.0.0.1:7860` in your browser.