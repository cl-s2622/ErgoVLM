# ErgoVLM

Ergo-Stand is a Gradio demo for standing-desk ergonomics. It combines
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
`![Ergo-Stand demo](demo.png)`.

## Sample images

`sample_images/` is intentionally empty until 3-5 JPG test images are added.
Use standing-desk scenes with the subject visible from an oblique angle. Keep
each image at or below 1920x1080 and ensure you have permission to use it.

## Outputs and privacy

Analysis images and the Machine Learning CSV are written to
`ergovlm_standing_outputs/`, which is excluded by `.gitignore`. Model weights
are downloaded to the Hugging Face cache rather than this source directory.
The app sends image inputs to local model inference; no public Gradio link is
created unless sharing is explicitly enabled.
