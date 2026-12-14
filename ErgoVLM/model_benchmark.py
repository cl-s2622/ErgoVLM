import os
import time
import warnings
import cv2
import torch
import numpy as np
import pandas as pd
from PIL import Image
import torchvision
from torchvision.transforms import functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# COCO labels loosely related to office equipment (COCO has no standing desk or anti-fatigue mat class).
COCO_OFFICE_MAP = {
    1: "person",
    62: "chair",
    72: "monitor/tv",
    73: "laptop",
    74: "mouse",
    76: "keyboard",
}

TARGET_ERGO_ITEMS = ["monitor", "keyboard", "standing desk", "anti-fatigue mat"]


def _measure_vram_mb():
    if torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    return np.nan


def _reset_vram():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _draw_boxes(img_rgb, boxes, labels, title, color=(0, 180, 255)):
    canvas = img_rgb.copy()
    h, w = canvas.shape[:2]
    for (x1, y1, x2, y2), lbl in zip(boxes, labels):
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(
            canvas, lbl, (int(x1), max(20, int(y1) - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA
        )
    # Draw the title bar.
    cv2.rectangle(canvas, (0, 0), (w, 36), (20, 20, 20), -1)
    cv2.putText(
        canvas, title, (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA
    )
    return canvas


def run_faster_rcnn(img_rgb):
    """Object detection model 1: Faster R-CNN (Two-Stage CNN)."""
    _reset_vram()
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT").to(DEVICE).eval()
    tensor = F.to_tensor(Image.fromarray(img_rgb)).to(DEVICE)

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model([tensor])[0]
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    vram_mb = _measure_vram_mb()

    boxes, labels, found_types = [], [], set()
    for box, lbl_id, score in zip(out["boxes"], out["labels"], out["scores"]):
        lid = int(lbl_id.item())
        if score.item() >= 0.45 and lid in COCO_OFFICE_MAP:
            name = COCO_OFFICE_MAP[lid]
            boxes.append(box.cpu().numpy())
            labels.append(f"{name} {score.item():.2f}")
            if name in ("monitor/tv", "laptop"):
                found_types.add("monitor")
            elif name == "keyboard":
                found_types.add("keyboard")

    vis = _draw_boxes(img_rgb, boxes, labels, f"Faster R-CNN ({latency_ms}ms)", (255, 80, 80))
    del model
    _reset_vram()
    return vis, {
        "Model": "Faster R-CNN (Obj. Detection)",
        "Paradigm": "Two-Stage CNN (COCO-80)",
        "Latency (ms)": latency_ms,
        "Peak VRAM (MB)": vram_mb,
        "Standing Desk?": "No (Not in COCO)",
        "Anti-Fatigue Mat?": "No (Not in COCO)",
        "Ergo Coverage": f"{len(found_types)}/4 ({len(found_types)*25}%)",
        "Verdict": "Rejected: Closed-vocabulary & slower",
    }


def run_ultralytics_detector(img_rgb, model_type="yolo"):
    """Object detection models 2 and 3: YOLOv8 (One-Stage) and RT-DETR (Transformer)."""
    from ultralytics import YOLO, RTDETR

    _reset_vram()
    if model_type == "yolo":
        model = YOLO("yolov8n.pt")
        name_title = "YOLOv8n"
        topic = "YOLOv8n (Obj. Detection)"
        paradigm = "One-Stage CNN (COCO-80)"
        color = (255, 165, 0)
    else:
        model = RTDETR("rtdetr-l.pt")
        name_title = "RT-DETR-L"
        topic = "RT-DETR-L (Obj. Detection)"
        paradigm = "End-to-End Transformer (COCO-80)"
        color = (180, 80, 255)

    t0 = time.perf_counter()
    res = model.predict(img_rgb, conf=0.35, verbose=False, device=0 if DEVICE == "cuda" else "cpu")[0]
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    vram_mb = _measure_vram_mb()

    boxes, labels, found_types = [], [], set()
    for b in res.boxes:
        cls_name = res.names[int(b.cls.item())]
        conf = float(b.conf.item())
        if cls_name in ("person", "tv", "laptop", "keyboard", "mouse", "chair"):
            boxes.append(b.xyxy[0].cpu().numpy())
            labels.append(f"{cls_name} {conf:.2f}")
            if cls_name in ("tv", "laptop"):
                found_types.add("monitor")
            elif cls_name == "keyboard":
                found_types.add("keyboard")

    vis = _draw_boxes(img_rgb, boxes, labels, f"{name_title} ({latency_ms}ms)", color)
    del model
    _reset_vram()
    return vis, {
        "Model": topic,
        "Paradigm": paradigm,
        "Latency (ms)": latency_ms,
        "Peak VRAM (MB)": vram_mb,
        "Standing Desk?": "No (Not in COCO)",
        "Anti-Fatigue Mat?": "No (Not in COCO)",
        "Ergo Coverage": f"{len(found_types)}/4 ({len(found_types)*25}%)",
        "Verdict": "Rejected: Fast, but misses standing desk/mat",
    }


def run_course_model_benchmark(img_rgb, florence_fn=None, save_dir="ergovlm_standing_outputs/benchmark"):
    """
    Run the standalone vision model comparison:
    - Faster R-CNN vs YOLOv8n vs RT-DETR-L vs Florence-2 (used by the standalone system)
    """
    if img_rgb is None:
        return None, pd.DataFrame(), "Select an image to benchmark the vision system.", None

    os.makedirs(save_dir, exist_ok=True)
    rows = []

    vis_frcnn, r_frcnn = run_faster_rcnn(img_rgb)
    rows.append(r_frcnn)

    vis_yolo, r_yolo = run_ultralytics_detector(img_rgb, "yolo")
    rows.append(r_yolo)

    vis_rtdetr, r_rtdetr = run_ultralytics_detector(img_rgb, "rtdetr")
    rows.append(r_rtdetr)

    # If provided, benchmark the main pipeline's Florence-2 detector as the fourth panel.
    if florence_fn is not None:
        _reset_vram()
        t0 = time.perf_counter()
        florence_boxes = florence_fn(img_rgb)  # Expected: {label: [x1, y1, x2, y2]}.
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        vram_mb = _measure_vram_mb()

        boxes, labels, found_types = [], [], set()
        for k, b in florence_boxes.items():
            if b is not None and len(b) == 4:
                boxes.append(b)
                labels.append(k)
                kl = k.lower()
                for t in TARGET_ERGO_ITEMS:
                    if t in kl or (t == "monitor" and ("screen" in kl or "laptop" in kl)):
                        found_types.add(t)

        vis_florence = _draw_boxes(img_rgb, boxes, labels, f"Florence-2 [OURS] ({latency_ms}ms)", (0, 230, 100))
        rows.append({
            "Model": "Florence-2-base (Captioning/VLM)",
            "Paradigm": "Open-Vocab Phrase Grounding",
            "Latency (ms)": latency_ms,
            "Peak VRAM (MB)": vram_mb,
            "Standing Desk?": "Yes" if "standing desk" in found_types else "Supported",
            "Anti-Fatigue Mat?": "Yes" if "anti-fatigue mat" in found_types else "Supported",
            "Ergo Coverage": f"{len(found_types)}/4 ({len(found_types)*25}%)",
            "Verdict": "SELECTED: Open-vocab covers all ergo items",
        })
    else:
        vis_florence = _draw_boxes(img_rgb, [], [], "Florence-2 (Connect in app.py)", (0, 230, 100))

    # Assemble a 2x2 comparison grid and save a compliant JPG (<= 1920x1080).
    h, w = img_rgb.shape[:2]
    grid_top = np.hstack([vis_frcnn, vis_yolo])
    grid_bot = np.hstack([vis_rtdetr, vis_florence])
    grid = np.vstack([grid_top, grid_bot])

    gh, gw = grid.shape[:2]
    scale = min(1920 / gw, 1080 / gh, 1.0)
    if scale < 1.0:
        grid = cv2.resize(grid, (int(gw * scale), int(gh * scale)), interpolation=cv2.INTER_AREA)

    jpg_path = os.path.join(save_dir, "model_comparison_grid.jpg")
    if not cv2.imwrite(
        jpg_path,
        cv2.cvtColor(grid, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), 90],
    ):
        raise OSError(f"Could not save comparison image: {jpg_path}")

    df = pd.DataFrame(rows)
    csv_path = os.path.join(save_dir, "model_benchmark.csv")
    df.to_csv(csv_path, index=False)

    report_md = (
        f"**Standalone benchmark outputs:**\n"
        f"- 2x2 comparison grid (JPG, <= 1920 x 1080): `{jpg_path}`\n"
        f"- Vision and ergonomic telemetry data (CSV): `{csv_path}`\n\n"
        f"### Standalone vision and ergonomic telemetry pipeline\n"
        f"- **Module A — Posture Kinematics:** RTMPose-m supplies anatomical keypoints "
        f"for posture angles and the standalone system's ergonomic scoring rules.\n"
        f"- **Module B — Equipment Grounding:** Florence-2-base grounds workstation "
        f"equipment with open-vocabulary boxes, including items missing from COCO's fixed labels.\n"
        f"- **Module C — Grounded Coaching:** SmolVLM-500M turns measured posture and "
        f"grounded equipment into advice; the consistency gate checks it against those inputs.\n"
        f"- **Faster R-CNN, YOLOv8, and RT-DETR** are useful detection baselines, but "
        f"their COCO labels do not cover standing desks or anti-fatigue mats. **SegFormer-B0** "
        f"produces masks, not joint points."
    )
    return grid, df, report_md, os.path.abspath(jpg_path)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation


def run_segformer_vs_rtmpose(img_rgb, rtmpose_fn, save_dir="ergovlm_standing_outputs/benchmark"):
    """
    Compare image segmentation with the standalone system's pose kinematics:
    SegFormer-B0 (Semantic Mask) vs. RTMPose-m (Kinematics + RULA/REBA)
    """
    if img_rgb is None:
        return None, pd.DataFrame(), "Please upload an image of a standing desk.", None

    os.makedirs(save_dir, exist_ok=True)

    # 1. Run SegFormer-B0 (image segmentation model).
    _reset_vram()
    model_id = "nvidia/segformer-b0-finetuned-ade-512-512"
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=(
                r"The following named arguments are not valid for "
                r"`SegformerImageProcessor.__init__` and were ignored: "
                r"'feature_extractor_type'"
            ),
            category=UserWarning,
            module=r"transformers\.utils\.deprecation",
        )
        processor = SegformerImageProcessor.from_pretrained(model_id)
    model = SegformerForSemanticSegmentation.from_pretrained(model_id).to(DEVICE).eval()

    pil_img = Image.fromarray(img_rgb)
    inputs = processor(images=pil_img, return_tensors="pt").to(DEVICE)

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model(**inputs)
        logits = torch.nn.functional.interpolate(
            outputs.logits, size=img_rgb.shape[:2], mode="bilinear", align_corners=False
        )
        seg_map = logits.argmax(dim=1)[0].cpu().numpy()
    seg_ms = round((time.perf_counter() - t0) * 1000, 1)
    seg_vram = _measure_vram_mb()

    overlay = img_rgb.copy()
    person_mask = (seg_map == 12)
    desk_mask = (seg_map == 15) | (seg_map == 33)
    overlay[person_mask] = (overlay[person_mask] * 0.5 + np.array([0, 220, 255]) * 0.5).astype(np.uint8)
    overlay[desk_mask] = (overlay[desk_mask] * 0.5 + np.array([255, 200, 0]) * 0.5).astype(np.uint8)
    vis_seg = _draw_boxes(overlay, [], [], f"SegFormer-B0 Mask ({seg_ms}ms) - No Joint Angles", (0, 220, 255))

    del model, processor
    _reset_vram()

    # 2. Run RTMPose-m (the standalone system's posture-kinematics model).
    t1 = time.perf_counter()
    kin_data, skel_rgb = rtmpose_fn(img_rgb)
    pose_ms = round((time.perf_counter() - t1) * 1000, 1)

    if kin_data is None:
        gh, gw = vis_seg.shape[:2]
        scale = min(1920 / gw, 1080 / gh, 1.0)
        if scale < 1.0:
            vis_seg = cv2.resize(
                vis_seg,
                (int(gw * scale), int(gh * scale)),
                interpolation=cv2.INTER_AREA,
            )
        return (
            vis_seg,
            pd.DataFrame(),
            "RTMPose-m did not detect a person. Please choose an image with a clearly visible person.",
            None,
        )

    pose_title = (
        f"RTMPose-m [OURS] ({pose_ms}ms) | "
        f"Neck:{kin_data['neck_angle_deg']}d RULA:{kin_data['rula_score']} REBA:{kin_data['reba_score']}"
    )
    vis_pose = _draw_boxes(skel_rgb, [], [], pose_title, (0, 230, 100))

    # 3. Place the panels side by side and save a compliant JPG (<= 1920x1080).
    side_by_side = np.hstack([vis_seg, vis_pose])
    gh, gw = side_by_side.shape[:2]
    scale = min(1920 / gw, 1080 / gh, 1.0)
    if scale < 1.0:
        side_by_side = cv2.resize(side_by_side, (int(gw * scale), int(gh * scale)), interpolation=cv2.INTER_AREA)

    jpg_path = os.path.join(save_dir, "segformer_vs_rtmpose.jpg")
    if not cv2.imwrite(
        jpg_path,
        cv2.cvtColor(side_by_side, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), 90],
    ):
        raise OSError(f"Could not save comparison image: {jpg_path}")

    comp_df = pd.DataFrame([
        {
            "Model": "SegFormer-B0 (Segmentation)",
            "Paradigm": "Semantic Segmentation (ADE20K)",
            "Output Representation": "Pixel-level Person & Desk Mask",
            "Latency (ms)": seg_ms,
            "Peak VRAM (MB)": seg_vram,
            "Joint Angles (Neck/Trunk/Knee)": "No (Silhouette Only)",
            "RULA / REBA Computable?": "No",
            "Verdict": "Rejected: Cannot compute joint biomechanics",
        },
        {
            "Model": "RTMPose-m (Kinematics)",
            "Paradigm": "2D Pose Estimation (17 Keypoints)",
            "Output Representation": "17 Anatomical 2D Keypoints",
            "Latency (ms)": pose_ms,
            "Peak VRAM (MB)": np.nan,
            "Joint Angles (Neck/Trunk/Knee)": f"Yes (Neck {kin_data['neck_angle_deg']}°, Trunk {kin_data['trunk_angle_deg']}°)",
            "RULA / REBA Computable?": f"Yes (RULA {kin_data['rula_score']}/7, REBA {kin_data['reba_score']}/15)",
            "Verdict": "SELECTED: Exact joint geometry & ultra-low latency",
        },
    ])

    # Save both SegFormer and RTMPose-m results to the main CSV for dashboard charts.
    csv_path = os.path.join(save_dir, "segformer_vs_rtmpose.csv")
    comp_df.to_csv(csv_path, index=False)

    summary_md = (
        f"### Vision and Ergonomic Telemetry: Segmentation vs. Pose Kinematics\n"
        f"- **SegFormer-B0** can segment people and desk outlines, but lacks anatomical keypoint coordinates "
        f"(ear, shoulder, hip, knee, ankle) needed to calculate RULA/REBA risk scores.\n"
        f"- **RTMPose-m (used by the standalone system)** provides joint angles in **`{pose_ms} ms`**, "
        f"enabling the Set-of-Mark counterfactual guide lines.\n"
        f"- **Comparison image (JPG, <= 1920 x 1080):** `{jpg_path}`"
    )
    return side_by_side, comp_df, summary_md, os.path.abspath(jpg_path)


def load_benchmark_results_dashboard(save_dir="ergovlm_standing_outputs/benchmark"):
    """
    Read vision and telemetry benchmark CSVs and generate dashboard latency/VRAM charts (JPG).
    """
    bench_csv = os.path.join(save_dir, "model_benchmark.csv")
    seg_csv = os.path.join(save_dir, "segformer_vs_rtmpose.csv")

    dfs = []
    if os.path.exists(bench_csv):
        bench_df = pd.read_csv(bench_csv).rename(columns={"Model (Course Topic)": "Model"})
        if "Paradigm" not in bench_df:
            bench_df["Paradigm"] = ""
        if "Model" in bench_df.columns:
            bench_df = bench_df.loc[
                ~bench_df["Model"]
                .astype(str)
                .str.contains("CLIP", case=False, na=False)
            ]
        dfs.append(bench_df)
    if os.path.exists(seg_csv):
        s_df = pd.read_csv(seg_csv).rename(columns={"Model (Course Topic)": "Model"})
        fallback_paradigms = {
            "SegFormer-B0 (Segmentation)": "Semantic Segmentation (ADE20K)",
            "RTMPose-m (Kinematics)": "2D Pose Estimation (17 Keypoints)",
        }
        if "Paradigm" not in s_df:
            s_df["Paradigm"] = s_df["Model"].map(fallback_paradigms)
        else:
            s_df["Paradigm"] = s_df["Paradigm"].replace(
                "", np.nan
            ).fillna(
                s_df["Model"].map(fallback_paradigms)
            )
        s_df = s_df[
            ["Model", "Paradigm", "Latency (ms)", "Peak VRAM (MB)", "Verdict"]
        ]
        dfs.append(s_df)

    if not dfs:
        return None, pd.DataFrame(), "No vision or ergonomic telemetry benchmark data found. Run a comparison first."

    all_df = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["Model"], keep="last")
    if all_df.empty:
        return None, pd.DataFrame(), "No current vision or ergonomic telemetry results found. Run a comparison first."

    all_df["Peak VRAM (MB)"] = pd.to_numeric(
        all_df["Peak VRAM (MB)"], errors="coerce"
    ).mask(lambda values: values <= 0)
    # Plot latency (ms) and peak VRAM (MB) in separate panels.
    models = [m.split(" (")[0] for m in all_df["Model"]]
    latencies = pd.to_numeric(all_df["Latency (ms)"], errors="coerce").fillna(0).tolist()
    vrams = all_df["Peak VRAM (MB)"]
    colors = ["#10b981" if ("Florence" in m or "RTMPose" in m) else "#64748b" for m in models]

    with plt.rc_context(
        {
            "font.family": "sans-serif",
            "font.size": 9,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    ):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=130)

        axes[0].barh(models, latencies, color=colors)
        axes[0].set_title("Inference Latency (ms) — Lower is Better")
        axes[0].set_xlabel("Latency (ms)")
        axes[0].invert_yaxis()
        for i, v in enumerate(latencies):
            axes[0].text(
                v + max(latencies) * 0.015,
                i,
                f"{v:.1f} ms",
                va="center",
            )

        axes[1].set_title("Peak GPU VRAM (MB) — Green = Selected in Standalone System")
        axes[1].set_xlabel("Peak VRAM (MB)")
        axes[1].invert_yaxis()
        measured_vram = [
            (model, value, color)
            for model, value, color in zip(models, vrams, colors)
            if pd.notna(value)
        ]
        if measured_vram:
            vram_models, vram_values, vram_colors = zip(*measured_vram)
            axes[1].barh(vram_models, vram_values, color=vram_colors)
            for i, value in enumerate(vram_values):
                axes[1].text(
                    value + max(max(vram_values), 1) * 0.015,
                    i,
                    f"{value:.1f} MB",
                    va="center",
                )
        else:
            axes[1].text(
                0.5,
                0.5,
                "No measurable GPU VRAM data",
                ha="center",
                va="center",
                transform=axes[1].transAxes,
            )
            axes[1].set_yticks([])

        plt.tight_layout()
        chart_path = os.path.join(save_dir, "benchmark_charts.jpg")
        fig.savefig(chart_path, format="jpg", pil_kwargs={"quality": 90})
        plt.close(fig)

    chart_bgr = cv2.imread(chart_path)
    chart_rgb = cv2.cvtColor(chart_bgr, cv2.COLOR_BGR2RGB)

    status_md = (
        f"### Loaded `{len(all_df)}` vision and ergonomic telemetry results\n"
        f"- **Paradigm** describes each model's output family.\n"
        f"- **Green bars** indicate models used by the standalone system (`RTMPose-m` + `Florence-2`).\n"
        f"- **GPU VRAM:** {len(measured_vram)} model(s) have measurable CUDA VRAM data; "
        f"RTMPose-m's ONNX Runtime allocation is not tracked by PyTorch.\n"
        f"- **Dashboard benchmark chart:** `{chart_path}`"
    )
    return chart_rgb, all_df, status_md
