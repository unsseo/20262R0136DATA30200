# Reproduce the DATA302 project on Linux

The repository contains the complete project source, the three submission packages, pinned dependency snapshots, and the feed-forward artifacts for all six graded clips. The six cache archives contain model-derived masks and depth maps, hand and object trajectories, camera intrinsics, meshes, and diagnostics. Original RGB clips and frames, MANO files, checkpoint weights, and machine-specific virtual environments must be obtained separately. The course limits distribution of its clips, MANO prohibits redistribution, and Meta requires authorization for its gated checkpoints.

## Prepare input data

1. Get the six course MP4s using the course link in the [project README](../README.md#3-input-videos). Save them as `data/<video_id>.mp4`. Follow the November 16 correction for `normal_02` and `hard_02`.
2. Download the licensed official MANO model using [the MANO instructions](../mano_models/README.md). Save `MANO_RIGHT.pkl` in `mano_models/`.
3. Check the clip hashes and frame counts against [videos.json](videos.json). Use the published frame counts to detect swapped or truncated inputs. Different encodes can have different hashes.

## Replay only the final optimization

This route uses the backed-up feed-forward predictions and bypasses downloading the SAM3, SAM 3D Objects, MoGe, HaPTIC and FoundationPose checkpoints. It still needs CUDA, a compatible NVIDIA driver, a CUDA development toolkit with `nvcc`, a C++ compiler and ffmpeg. The source server used an NVIDIA A10G (24 GB), Python 3.10 and CUDA 12.1 for this stage.

From the repo root, set up the optimizer environment:

```bash
python3.10 -m venv .venv-fpose
.venv-fpose/bin/python -m pip install setuptools wheel
.venv-fpose/bin/python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.venv-fpose/bin/python -m pip install -r reproduce/requirements/replay.txt
.venv-fpose/bin/python -m pip install --no-build-isolation \
  'chumpy @ git+https://github.com/mattloper/chumpy@580566eafc9ac68b2614b64d6f7aaa84eebb70da' \
  'nvdiffrast @ git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae'
```

Restore the cache and run one clip. The optimizer needs the first RGB frame to read the image dimensions. The backed-up original results stay in `results.zip`; the optimizer writes its new result files to `results/`.

```bash
python3 reproduce/restore-cache.py easy_01
mkdir -p data/easy_01/frames
ffmpeg -nostdin -n -i data/easy_01.mp4 -frames:v 1 data/easy_01/frames/000000.jpg
.venv-fpose/bin/python main/optimize_hoi.py --video easy_01 --mesh-frame 97
```

For another video, substitute its ID and the matching `mesh_frame` from [videos.json](videos.json). For a format-only check of the original submission, extract `results.zip` into `results/`, extract every source frame into `data/<video>/frames/` starting at 000000, and run `.venv-fpose/bin/python tools/check_results.py --video <video>`.

## Run the full feed-forward pipeline and optimization

Run this in a fresh checkout with no partial frame extraction or restored cache. Use Python 3.12 for `.venv-sam3`, 3.11 for `.venv-sam3d`, and 3.10 for `.venv-moge`, `.venv-haptic`, and `.venv-fpose`.

1. Run `bash reproduce/fetch-model-code.sh` to check out the upstream source revisions. The extra historical SAM 3D edits are in `submodules/local_patches/`. The current pipeline applies its SAM 3D changes at run time.
2. Create the five virtual environments at the paths in [main/config.yaml](../main/config.yaml). Use the corresponding [pip snapshots](requirements/) as exact version references. The snapshots describe an installed environment, including packages from custom CUDA indexes and compiled Git dependencies. Install each project's PyTorch/CUDA wheels and build prerequisites before extensions such as Kaolin, PyTorch3D, or Detectron2. HaPTIC's supplied install scripts document its wheel sources. To build FoundationPose's `mycpp` extension, install Eigen, pybind11 and Boost system/program-options development packages, then run `cmake -S submodules/FoundationPose/mycpp -B submodules/FoundationPose/mycpp/build -DPYTHON_EXECUTABLE="$PWD/.venv-fpose/bin/python"` and `cmake --build submodules/FoundationPose/mycpp/build --parallel`.
3. Obtain the runtime checkpoints at the paths below. Use the installed MoGe package pinned in `requirements/venv-moge.txt`; the code loads the MoGe model through Hugging Face.

| Model | Source and required path |
| --- | --- |
| SAM3 | [facebook/sam3](https://huggingface.co/facebook/sam3), `submodules/sam3/checkpoints/sam3.pt` |
| SAM 3D Objects | [facebook/sam-3d-objects](https://huggingface.co/facebook/sam-3d-objects), download its checkpoint directory to `submodules/sam-3d-objects/checkpoints/hf/` with `pipeline.yaml` inside |
| MoGe-3 | [Ruicheng/moge-3-vitl](https://huggingface.co/Ruicheng/moge-3-vitl), loaded automatically |
| HaPTIC | Use the pretrained model link in the pinned HaPTIC repository. Extract its complete release archive under `submodules/haptic/_extracted/`, preserving `output/release/mix_all/config.yaml` and `output/release/mix_all/checkpoints/last.ckpt`. The checkpoint used in the project is 8,387,322,897 bytes. Follow upstream MANO asset setup as needed. |
| FoundationPose | Use the weights download linked in its upstream README. Place the refiner folder `2023-10-28-18-33-37` and scorer folder `2024-01-11-20-02-45` inside `submodules/FoundationPose/weights/`. |

```bash
.venv-sam3d/bin/python main/run.py --config main/config.yaml --videos easy_01
# Omit --videos to run all six evaluation videos.
```
