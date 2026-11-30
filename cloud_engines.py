import os
import shutil
import tempfile
from PIL import Image
from gradio_client import Client, handle_file


PRESETS = {
    "fast": {
        "resolution": "512",
        "ss_sampling_steps": 8,
        "shape_slat_sampling_steps": 8,
        "tex_slat_sampling_steps": 8,
        "decimation_target": 80000,
        "texture_size": 1024,
    },
    "balanced": {
        "resolution": "1024",
        "ss_sampling_steps": 12,
        "shape_slat_sampling_steps": 12,
        "tex_slat_sampling_steps": 12,
        "decimation_target": 150000,
        "texture_size": 1024,
    },
    "hd": {
        "resolution": "1024",
        "ss_sampling_steps": 12,
        "shape_slat_sampling_steps": 12,
        "tex_slat_sampling_steps": 12,
        "decimation_target": 300000,
        "texture_size": 2048,
    },
}


def _get_hf_token() -> str:
    token = (os.environ.get("HF_TOKEN") or "").strip()
    if not token:
        raise RuntimeError(
            "HF_TOKEN is not set. Run $env:HF_TOKEN='hf_...' in your VS Code terminal "
            "or add HF_TOKEN to Hugging Face Spaces Secrets."
        )
    return token


def _connect(space_id: str) -> Client:
    token = _get_hf_token()
    try:
        return Client(space_id, token=token)
    except TypeError:
        return Client(space_id, hf_token=token)


def _filter_kwargs(client: Client, api_name: str, candidate_kwargs: dict) -> dict:
    """Only passes parameters that the live Space endpoint actually accepts."""
    try:
        api_info = client.view_api(return_format="dict")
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


def _extract_glb_path(result) -> str:
    """Finds the .glb file path from the Gradio Space response."""
    candidates = []
    if isinstance(result, str):
        candidates.append(result)
    elif isinstance(result, dict):
        for v in result.values():
            if isinstance(v, str):
                candidates.append(v)
    elif isinstance(result, (list, tuple)):
        for item in result:
            if isinstance(item, str):
                candidates.append(item)
            elif isinstance(item, dict):
                for v in item.values():
                    if isinstance(v, str):
                        candidates.append(v)

    for path in candidates:
        if path.lower().endswith((".glb", ".obj", ".ply")) and os.path.exists(path):
            out_dir = tempfile.mkdtemp(prefix="trellis2_")
            dest = os.path.join(out_dir, os.path.basename(path))
            shutil.copy2(path, dest)
            return dest

    raise RuntimeError(f"TRELLIS.2 finished, but no .glb file was found in response: {result}")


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
    Runs Microsoft TRELLIS.2 on Hugging Face ZeroGPU.
    Returns (glb_path, preprocessed_preview_path_or_None).
    """
    cfg = PRESETS.get(preset, PRESETS["fast"])
    final_faces = int(decimation_target or cfg["decimation_target"])
    final_tex = int(texture_size or cfg["texture_size"])

    tmp_in = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    front_img.convert("RGBA").save(tmp_in.name)
    tmp_in.close()

    preview_path = None

    try:
        client = _connect("microsoft/TRELLIS.2")
        api_info = client.view_api(return_format="dict")
        endpoints = list(api_info.get("named_endpoints", {}).keys())

        if "/start_session" in endpoints:
            try:
                client.predict(api_name="/start_session")
            except Exception:
                pass

        img_input = handle_file(tmp_in.name)

        if "/preprocess_image" in endpoints:
            prep_kwargs = _filter_kwargs(client, "/preprocess_image", {"image": img_input, "input": img_input})
            if prep_kwargs:
                prep_res = client.predict(**prep_kwargs, api_name="/preprocess_image")
            else:
                prep_res = client.predict(img_input, api_name="/preprocess_image")
            if isinstance(prep_res, (list, tuple)):
                prep_res = prep_res[0]
            if isinstance(prep_res, str) and os.path.exists(prep_res):
                preview_dir = tempfile.mkdtemp(prefix="trellis2_prep_")
                preview_path = os.path.join(preview_dir, os.path.basename(prep_res))
                shutil.copy2(prep_res, preview_path)
                img_input = handle_file(prep_res)

        if "/image_to_3d" in endpoints and "/extract_glb" in endpoints:
            gen_kwargs = _filter_kwargs(
                client,
                "/image_to_3d",
                {
                    "image": img_input,
                    "seed": 1,
                    "resolution": cfg["resolution"],
                    "ss_guidance_strength": 7.5,
                    "ss_sampling_steps": cfg["ss_sampling_steps"],
                    "shape_slat_guidance_strength": 7.5,
                    "shape_slat_sampling_steps": cfg["shape_slat_sampling_steps"],
                    "tex_slat_guidance_strength": 1.0,
                    "tex_slat_sampling_steps": cfg["tex_slat_sampling_steps"],
                },
            )
            client.predict(**gen_kwargs, api_name="/image_to_3d")

            ext_kwargs = _filter_kwargs(
                client,
                "/extract_glb",
                {
                    "decimation_target": final_faces,
                    "texture_size": final_tex,
                },
            )
            glb_res = client.predict(**ext_kwargs, api_name="/extract_glb")
            return _extract_glb_path(glb_res), preview_path

        target_ep = "/generate" if "/generate" in endpoints else endpoints[0]
        res = client.predict(img_input, api_name=target_ep)
        return _extract_glb_path(res), preview_path
    finally:
        if os.path.exists(tmp_in.name):
            os.remove(tmp_in.name)
