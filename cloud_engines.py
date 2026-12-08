import os
import shutil
import tempfile
from PIL import Image
from gradio_client import Client, handle_file


DEFAULT_SPACE_ID = os.environ.get("TRELLIS_SPACE_ID", "trellis-community/TRELLIS")

PRESETS = {
    "fast": {
        "resolution": "512",
        "ss_sampling_steps": 8,
        "shape_slat_sampling_steps": 8,
        "tex_slat_sampling_steps": 8,
        "decimation_target": 100000,
        "mesh_simplify": 0.95,
        "texture_size": 1024,
    },
    "balanced": {
        "resolution": "1024",
        "ss_sampling_steps": 12,
        "shape_slat_sampling_steps": 12,
        "tex_slat_sampling_steps": 12,
        "decimation_target": 150000,
        "mesh_simplify": 0.95,
        "texture_size": 1024,
    },
    "hd": {
        "resolution": "1024",
        "ss_sampling_steps": 12,
        "shape_slat_sampling_steps": 12,
        "tex_slat_sampling_steps": 12,
        "decimation_target": 300000,
        "mesh_simplify": 0.90,
        "texture_size": 2048,
    },
}


def _get_hf_token() -> str:
    token = (os.environ.get("HF_TOKEN") or "").strip()
    if not token:
        raise RuntimeError(
            "HF_TOKEN is not set. Run $env:HF_TOKEN='hf_...' in your VS Code terminal "
            "or add HF_TOKEN to Render Environment Variables."
        )
    return token


def _connect(space_id: str) -> Client:
    token = _get_hf_token()
    try:
        return Client(space_id, token=token)
    except TypeError:
        return Client(space_id, hf_token=token)


def _filter_kwargs(api_info: dict, api_name: str, candidate_kwargs: dict) -> dict:
    """Only passes parameters that the live Space endpoint actually accepts."""
    try:
        ep_info = api_info.get("named_endpoints", {}).get(api_name, {})
        valid_names = {
            p.get("parameter_name")
            for p in ep_info.get("parameters", [])
            if p.get("parameter_name")
        }
        if valid_names:
            return {k: v for k, v in candidate_kwargs.items() if k in valid_names}
    except Exception:
        pass
    return candidate_kwargs


def _extract_path_from_result(result) -> str | None:
    """Safely extracts the first existing file path from str/dict/list/tuple."""
    if isinstance(result, str) and os.path.exists(result):
        return result
    if isinstance(result, dict):
        for v in result.values():
            if isinstance(v, str) and os.path.exists(v):
                return v
    if isinstance(result, (list, tuple)):
        for item in result:
            found = _extract_path_from_result(item)
            if found:
                return found
    return None


def _extract_glb_path(result) -> str:
    """Finds the .glb file path from the Gradio Space response."""
    candidates = []

    def _collect(obj):
        if isinstance(obj, str):
            candidates.append(obj)
        elif isinstance(obj, dict):
            for v in obj.values():
                _collect(v)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _collect(item)

    _collect(result)

    for path in candidates:
        if path.lower().endswith((".glb", ".obj", ".ply")) and os.path.exists(path):
            out_dir = tempfile.mkdtemp(prefix="trellis_")
            dest = os.path.join(out_dir, os.path.basename(path))
            shutil.copy2(path, dest)
            return dest

    raise RuntimeError(f"TRELLIS finished, but no .glb file was found in response: {result}")


def convert_glb_to_3mf(glb_path: str):
    """Converts a .glb file to .3mf for 3D printing & staff review. Returns path or None."""
    if not glb_path or not os.path.exists(glb_path):
        return None
    try:
        import trimesh

        scene_or_mesh = trimesh.load(glb_path)
        out_3mf = os.path.splitext(glb_path)[0] + ".3mf"
        scene_or_mesh.export(out_3mf, file_type="3mf")
        if os.path.exists(out_3mf):
            return out_3mf
    except Exception:
        pass
    return None


def run_trellis2(
    front_img: Image.Image,
    preset: str = "fast",
    decimation_target: int | None = None,
    texture_size: int | None = None,
) -> tuple[str, str | None]:
    """
    Runs TRELLIS on Hugging Face ZeroGPU (free-tier compatible).
    Function name kept as run_trellis2 so app.py does not need changes.
    Returns (glb_path, preprocessed_preview_path_or_None).
    """
    cfg = PRESETS.get(preset, PRESETS["fast"])
    raw_faces = int(decimation_target or cfg["decimation_target"])
    final_faces = max(100000, min(500000, raw_faces))
    final_tex = int(texture_size or cfg["texture_size"])

    tmp_in = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    front_img.convert("RGBA").save(tmp_in.name)
    tmp_in.close()

    preview_path = None

    try:
        print(f"[TRELLIS] Connecting to {DEFAULT_SPACE_ID}...")
        client = _connect(DEFAULT_SPACE_ID)
        api_info = client.view_api(return_format="dict")
        endpoints = list(api_info.get("named_endpoints", {}).keys())
        print(f"[TRELLIS] Endpoints: {endpoints}")

        if "/start_session" in endpoints:
            try:
                client.predict(api_name="/start_session")
            except Exception:
                pass

        img_input = handle_file(tmp_in.name)

        if "/preprocess_image" in endpoints:
            print("[TRELLIS] Running /preprocess_image...")
            prep_kwargs = _filter_kwargs(
                api_info, "/preprocess_image", {"image": img_input, "input": img_input}
            )
            prep_res = (
                client.predict(**prep_kwargs, api_name="/preprocess_image")
                if prep_kwargs
                else client.predict(img_input, api_name="/preprocess_image")
            )
            prep_file = _extract_path_from_result(prep_res)
            if prep_file:
                preview_dir = tempfile.mkdtemp(prefix="trellis_prep_")
                preview_path = os.path.join(preview_dir, os.path.basename(prep_file))
                shutil.copy2(prep_file, preview_path)
                img_input = handle_file(prep_file)

        # Single-call endpoint on trellis-community/TRELLIS
        if "/generate_and_extract_glb" in endpoints:
            print(f"[TRELLIS] Running /generate_and_extract_glb (preset={preset})...")
            gen_kwargs = _filter_kwargs(
                api_info,
                "/generate_and_extract_glb",
                {
                    "image": img_input,
                    "multiimages": [],
                    "is_multiimage": False,
                    "seed": 1,
                    "ss_guidance_strength": 7.5,
                    "ss_sampling_steps": cfg["ss_sampling_steps"],
                    "slat_guidance_strength": 3.0,
                    "slat_sampling_steps": cfg["shape_slat_sampling_steps"],
                    "multiimage_algo": "stochastic",
                    "mesh_simplify": cfg["mesh_simplify"],
                    "texture_size": final_tex,
                },
            )
            print(f"[TRELLIS] Passing params: {list(gen_kwargs.keys())}")
            glb_res = client.predict(**gen_kwargs, api_name="/generate_and_extract_glb")
            return _extract_glb_path(glb_res), preview_path

        # Legacy 2-step TRELLIS flow
        if "/image_to_3d" in endpoints and "/extract_glb" in endpoints:
            print(f"[TRELLIS] Running /image_to_3d (preset={preset})...")
            gen_kwargs = _filter_kwargs(
                api_info,
                "/image_to_3d",
                {
                    "image": img_input,
                    "multiimages": [],
                    "is_multiimage": False,
                    "seed": 1,
                    "ss_guidance_strength": 7.5,
                    "ss_sampling_steps": cfg["ss_sampling_steps"],
                    "slat_guidance_strength": 3.0,
                    "slat_sampling_steps": cfg["shape_slat_sampling_steps"],
                    "multiimage_algo": "stochastic",
                    "resolution": cfg["resolution"],
                },
            )
            client.predict(**gen_kwargs, api_name="/image_to_3d")

            print("[TRELLIS] Running /extract_glb...")
            ext_kwargs = _filter_kwargs(
                api_info,
                "/extract_glb",
                {
                    "mesh_simplify": cfg["mesh_simplify"],
                    "decimation_target": final_faces,
                    "texture_size": final_tex,
                },
            )
            glb_res = client.predict(**ext_kwargs, api_name="/extract_glb")
            return _extract_glb_path(glb_res), preview_path

        # Unified fallback (e.g. microsoft/TRELLIS.2 if using HF PRO)
        if "/generate_glb" in endpoints:
            gen_kwargs = _filter_kwargs(
                api_info,
                "/generate_glb",
                {
                    "image": img_input,
                    "seed": 1,
                    "resolution": cfg["resolution"],
                    "ss_sampling_steps": cfg["ss_sampling_steps"],
                    "shape_slat_sampling_steps": cfg["shape_slat_sampling_steps"],
                    "tex_slat_sampling_steps": cfg["tex_slat_sampling_steps"],
                    "decimation_target": final_faces,
                    "texture_size": final_tex,
                },
            )
            glb_res = client.predict(**gen_kwargs, api_name="/generate_glb")
            return _extract_glb_path(glb_res), preview_path

        raise RuntimeError(f"Unsupported Space endpoints on {DEFAULT_SPACE_ID}: {endpoints}")
    finally:
        if os.path.exists(tmp_in.name):
            os.remove(tmp_in.name)
