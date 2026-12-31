# ErgoStand

ErgoStand is a Gradio demo for standing-desk ergonomics. It combines
RTMPose-based pose estimation, Florence-2 workstation grounding, and
SmolVLM-generated coaching advice. The displayed RULA/REBA values are simplified
project metrics, not a clinical assessment.

## Requirements

- Python 3.10-3.12
- NVIDIA GPU with a compatible CUDA/PyTorch installation for GPU acceleration.
  CPU mode is selected automatically when CUDA is unavailable, but inference
  will be slower.
- Internet access on first run to download the Hugging Face model files.

## Install and run

From this directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

On Windows, activate the environment with `.venv\Scripts\activate`.
The Gradio interface will print its local URL in the terminal. The app does not
create a public share URL by default. To explicitly enable one, set
`GRADIO_SHARE=true` before starting the app.

## Demo

**Demo screenshot placeholder:** After running the app and completing an analysis,
save a screenshot as `demo.png` and add it here with
`![ErgoStand demo](demo.png)`.

## Sample images

The six supplied JPG case studies in `sample_images/` are available in the
Model Benchmark selection gallery. Comparisons are organized into three module
tabs: **Module A** compares posture kinematics and segmentation, **Module B**
compares equipment grounding models, and **Module C** contrasts ungrounded and
grounded SmolVLM coaching. Modules A and B provide aggregated latency and VRAM
charts; Module C shows end-to-end latency and VRAM with its coaching result. The
source images are preserved unchanged. Confirm reuse rights before
redistributing them.

## ErgoAgent AI and ML module

The **ErgoAgent (CIS 607 AI & ML)** tab adds PCA and K-Means posture discovery,
a five-fold supervised model benchmark, and a local rule-and-utility-based
intervention planner. It reads the standing telemetry CSV under
`ergovlm_standing_outputs/` and augments small datasets with synthetic
biomechanical samples for reliable demonstrations.

## Pose model selection

The decision matrix compares RTMPose-m with ViTPose and MediaPipe Pose.
RTMPose-m is selected as the best fit for this implementation because its
17-keypoint layout is already connected to the ergonomic angle calculations
through `rtmlib` and ONNX Runtime. This is a project-integration rationale, not
a claim of universal accuracy or speed superiority; no controlled, same-image
benchmark of these three pose models has been run. Centimeter-level advice also
requires camera/scale calibration and workstation geometry.

## Outputs and privacy

Analysis images and the Machine Learning CSV are written to
`ergovlm_standing_outputs/`, which is excluded by `.gitignore`. Model weights
are downloaded to the Hugging Face cache rather than this source directory.
The app sends image inputs to local model inference; no public Gradio link is
created unless sharing is explicitly enabled.
