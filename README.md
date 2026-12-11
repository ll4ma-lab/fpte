# FPTE

Standalone repo for the FPTE Viser grasp-planning visualizer, extracted so it can run without depending on the original monorepo layout or simulator packages.

## Layout

- `web_vis/`: the Viser app and its tests.
- `curobo_content/`: robot configs and URDF/mesh assets kept inside this repo so the CuRobo install itself stays clean.
- `object_meshes/`: object meshes shown in the app. The current default mesh is `z_up_frame_at_bottom.obj`.
- `used_models/`: required app checkpoints (`cvae.pt` and `evaluator.pt`). Not tracked in git; `download_models.py` fetches them from [ll4ma-lab/fpte on Hugging Face](https://huggingface.co/ll4ma-lab/fpte).
- `third_party/curobo/`: vendored CuRobo source used for reproducible Docker builds.
- `fpte_paths.py`: the single path map for repo-local models, meshes, CuRobo configs, and URDF assets.

## Local Setup

Use Python 3.10+ and a CUDA-capable PyTorch environment.

```bash
cd FPTE
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e third_party/curobo
python -m pip install -e .
python download_models.py
pytest -q
```

## Docker Build

Build the image from the repo root. The build downloads the checkpoints from Hugging Face unless `used_models/` already has them:

```bash
cd FPTE
docker build -t fpte:latest .
```

## Docker Test Run

Run the test suite inside Docker:

```bash
docker run --rm --gpus all fpte:latest pytest -q
```

## Run The Viser App

Start the app and expose Viser on port `8080`:

```bash
docker run --rm --gpus all -p 8080:8080 fpte:latest
```

Then open:

```text
http://localhost:8080
```

Note: first planning computation takes much longer than the subsequent planning computations, be patient.

## Useful Options

Use a different mesh or port:

```bash
python -m web_vis.main --mesh_path object_meshes/z_up_frame_at_bottom.obj --port 8080
```

Visualize only the full arm URDF, matching the minimal Viser URDF demo:

```bash
python -m web_vis.visualize_full_arm_urdf --port 8080
```

The Docker entrypoint accepts the same arguments:

```bash
docker run --rm --gpus all -p 8081:8081 fpte:latest python -m web_vis.main --port 8081
```

## Notes

- The app requires CUDA at runtime. The main visualizer exits if `torch.cuda.is_available()` is false.
- The CuRobo YAML files live under `curobo_content/` and point at repo-local URDF assets.
- The app does not import simulator packages.
- Generated simulator exports, archived asset bundles, and alternate experimental checkpoints are intentionally not bundled in this repo.
