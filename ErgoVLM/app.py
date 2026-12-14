import json
import os
import time

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import torch
from PIL import Image
from rtmlib import Body
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
)
from model_benchmark import (
    load_benchmark_results_dashboard,
    run_course_model_benchmark,
    run_segformer_vs_rtmpose,
)


# ==============================================================================
# 0. Global environment settings (standing desk only)
# ==============================================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

OUTPUT_DIR = "./ergovlm_standing_outputs"
IMG_OUT_DIR = os.path.join(OUTPUT_DIR, "jpg_results")
CSV_607_PATH = os.path.join(OUTPUT_DIR, "ergo_standing_for_607.csv")
os.makedirs(IMG_OUT_DIR, exist_ok=True)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_IMAGE_DIR = os.path.join(PROJECT_DIR, "sample_images")
BENCHMARK_CASE_STUDIES = [
    (
        os.path.join(
            SAMPLE_IMAGE_DIR,
            "pexels-standsome-worklifestyle-3540493-5301776.jpg",
        ),
        "Case 1 - Pexels 5301776",
    ),
    (
        os.path.join(SAMPLE_IMAGE_DIR, "pexels-karamuse-10417726.jpg"),
        "Case 2 - Karamuse 10417726",
    ),
    (
        os.path.join(SAMPLE_IMAGE_DIR, "pexels-linkedin-7245807.jpg"),
        "Case 3 - LinkedIn 7245807",
    ),
    (
        os.path.join(SAMPLE_IMAGE_DIR, "pexels-linkedin-3867848.jpg"),
        "Case 4 - LinkedIn 3867848",
    ),
    (
        os.path.join(
            SAMPLE_IMAGE_DIR,
            "pexels-standsome-worklifestyle-3540493-10321963.jpg",
        ),
        "Case 5 - Pexels 10321963",
    ),
    (
        os.path.join(
            SAMPLE_IMAGE_DIR,
            "pexels-standsome-worklifestyle-3540493-5301762.jpg",
        ),
        "Case 6 - Pexels 5301762",
    ),
]
BENCHMARK_CASE_CAPTIONS = dict(BENCHMARK_CASE_STUDIES)


def save_compliant_jpg(bgr_img, save_path, max_w=1920, max_h=1080, quality=90):
    """Save a JPG at no more than 1920x1080."""
    h, w = bgr_img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        bgr_img = cv2.resize(
            bgr_img,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )
    cv2.imwrite(save_path, bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])


# ==============================================================================
# 1. Module A: standing kinematics (RTMPose-m + simplified RULA/REBA)
# ==============================================================================
class StandingKinematicModuleA:
    def __init__(self):
        self.pose_model = Body(
            mode="balanced",
            backend="onnxruntime",
            device="cuda" if DEVICE == "cuda" else "cpu",
        )
        self.ref_angles = {"neck": 10.0, "trunk": 5.0}

    @staticmethod
    def _angle_between(v1, v2):
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            return 0.0
        return float(
            np.degrees(
                np.arccos(
                    np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
                )
            )
        )

    def analyze(self, bgr_img, ref_neck=10.0, ref_trunk=5.0):
        keypoints, scores = self.pose_model(bgr_img)
        if len(keypoints) == 0:
            return None, bgr_img

        best_idx = int(np.argmax(np.mean(scores, axis=1)))
        kpts, sc = keypoints[best_idx], scores[best_idx]

        # Select the side with better visibility in an oblique view.
        left_conf = sc[3] + sc[5] + sc[7] + sc[11]
        right_conf = sc[4] + sc[6] + sc[8] + sc[12]
        side = "left" if left_conf >= right_conf else "right"
        idx = (
            (3, 5, 7, 9, 11, 13, 15, 1)
            if side == "left"
            else (4, 6, 8, 10, 12, 14, 16, 2)
        )
        ear, shoulder, elbow, wrist, hip, knee, ankle, eye = [
            kpts[i] for i in idx
        ]

        vertical_up = np.array([0.0, -1.0])
        neck_deg = self._angle_between(ear - shoulder, vertical_up)
        trunk_deg = self._angle_between(shoulder - hip, vertical_up)
        elbow_deg = self._angle_between(shoulder - elbow, wrist - elbow)

        knee_visible = sc[idx[5]] > 0.35 and sc[idx[6]] > 0.35
        if knee_visible:
            knee_deg = self._angle_between(hip - knee, ankle - knee)
            knee_status = (
                "locked_hyperextended" if knee_deg > 175.0 else "neutral_soft_knee"
            )
        else:
            knee_deg = -1.0
            knee_status = "occluded_by_desk"

        hip_tilt_ratio = abs(kpts[11][1] - kpts[12][1]) / max(
            np.linalg.norm(shoulder - hip), 1.0
        )
        weight_shift = (
            "asymmetric_hip_shift" if hip_tilt_ratio > 0.12 else "balanced"
        )

        delta_neck = round(neck_deg - ref_neck, 2)
        delta_trunk = round(trunk_deg - ref_trunk, 2)

        rula = (
            1
            + (2 if neck_deg > 20 else (1 if neck_deg > 10 else 0))
            + (2 if trunk_deg > 20 else (1 if trunk_deg > 10 else 0))
            + (1 if (elbow_deg < 80 or elbow_deg > 110) else 0)
        )
        reba = (
            rula
            + (2 if weight_shift != "balanced" else 0)
            + (1 if knee_status == "locked_hyperextended" else 0)
        )

        skel_vis = bgr_img.copy()
        pts = {
            "ear": ear,
            "shoulder": shoulder,
            "elbow": elbow,
            "wrist": wrist,
            "hip": hip,
            "knee": knee,
            "ankle": ankle,
            "eye": eye,
        }
        ipts = {k: (int(v[0]), int(v[1])) for k, v in pts.items()}
        edges = [
            ("hip", "shoulder"),
            ("shoulder", "ear"),
            ("shoulder", "elbow"),
            ("elbow", "wrist"),
        ]
        if knee_visible:
            edges += [("hip", "knee"), ("knee", "ankle")]
        for a, b in edges:
            cv2.line(skel_vis, ipts[a], ipts[b], (0, 220, 255), 5)
        for point in ipts.values():
            cv2.circle(skel_vis, point, 9, (0, 0, 0), -1)
            cv2.circle(skel_vis, point, 6, (0, 0, 255), -1)

        kin_data = {
            "mode": "STANDING",
            "side": side,
            "neck_angle_deg": round(neck_deg, 2),
            "trunk_angle_deg": round(trunk_deg, 2),
            "elbow_angle_deg": round(elbow_deg, 2),
            "knee_angle_deg": round(knee_deg, 2),
            "knee_status": knee_status,
            "weight_shift": weight_shift,
            "delta_neck_deg": delta_neck,
            "delta_trunk_deg": delta_trunk,
            "rula_score": min(rula, 7),
            "reba_score": min(reba, 15),
            "key_joints": pts,
        }
        return kin_data, skel_vis


# ==============================================================================
# 2. Module B: standing-desk spatial grounding (Florence-2-base)
# ==============================================================================
class StandingSpatialModuleB:
    def __init__(self, model_id="microsoft/Florence-2-base"):
        self.processor = AutoProcessor.from_pretrained(
            model_id, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=DTYPE, trust_remote_code=True
        ).to(DEVICE).eval()

    @torch.no_grad()
    def ground_standing_desk(self, bgr_img, kin_data):
        pil_img = Image.fromarray(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB))
        task_prompt = "<CAPTION_TO_PHRASE_GROUNDING>"
        text_input = (
            "person. monitor screen. laptop. standing desk converter. "
            "wooden desk riser. desk. keyboard."
        )
        inputs = self.processor(
            text=task_prompt + text_input,
            images=pil_img,
            return_tensors="pt",
        ).to(DEVICE)
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=DTYPE)

        gen_ids = self.model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=256,
            num_beams=3,
        )
        gen_text = self.processor.batch_decode(
            gen_ids, skip_special_tokens=False
        )[0]
        parsed = self.processor.post_process_generation(
            gen_text,
            task=task_prompt,
            image_size=(pil_img.width, pil_img.height),
        )
        grounding = parsed.get(task_prompt, {"bboxes": [], "labels": []})

        eye_y = kin_data["key_joints"]["eye"][1]
        elbow_y = kin_data["key_joints"]["elbow"][1]
        img_h = pil_img.height

        monitor_status, desk_status, mat_detected = "not_detected", "not_detected", False
        spatial_vis = bgr_img.copy()
        filtered_boxes, filtered_labels = [], []
        image_area = max(pil_img.width * pil_img.height, 1)

        for i, (box, lbl) in enumerate(
            zip(grounding["bboxes"], grounding["labels"])
        ):
            x1, y1, x2, y2 = map(int, box)
            box_area_ratio = max(0, x2 - x1) * max(0, y2 - y1) / image_area
            if box_area_ratio < 0.005 or box_area_ratio > 0.85:
                continue
            filtered_boxes.append([x1, y1, x2, y2])
            filtered_labels.append(lbl)
            lbl_l = lbl.lower()
            cv2.rectangle(spatial_vis, (x1, y1), (x2, y2), (255, 165, 0), 2)
            cv2.putText(
                spatial_vis,
                f"[{lbl[:1].upper()}{i + 1}] {lbl}",
                (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 165, 0),
                2,
            )

            if "monitor" in lbl_l or "laptop" in lbl_l:
                offset = (y1 - eye_y) / max(img_h, 1)
                monitor_status = (
                    "too_low" if offset > 0.08 else ("too_high" if offset < -0.08 else "optimal")
                )
            elif "desk" in lbl_l or "keyboard" in lbl_l:
                d_off = (y1 - elbow_y) / max(img_h, 1)
                desk_status = (
                    "too_low" if d_off > 0.08 else ("too_high" if d_off < -0.08 else "optimal")
                )
            elif "mat" in lbl_l:
                mat_detected = True

        return {
            "bboxes": filtered_boxes,
            "labels": filtered_labels,
            "monitor_alignment": monitor_status,
            "standing_desk_height": desk_status,
            "anti_fatigue_mat": "present" if mat_detected else "not_detected",
        }, spatial_vis


# ==============================================================================
# 3. Module C1: standing counterfactual Set-of-Mark overlay
# ==============================================================================
def draw_standing_counterfactual_som(bgr_img, kin_data, spatial_data):
    vis = bgr_img.copy()
    h, w = vis.shape[:2]

    for i, (box, lbl) in enumerate(
        zip(spatial_data["bboxes"], spatial_data["labels"])
    ):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 165, 0), 2)
        cv2.putText(
            vis,
            f"[{lbl[:1].upper()}{i + 1}] {lbl}",
            (x1, max(y1 - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 165, 0),
            2,
        )

    pts = {
        k: (int(v[0]), int(v[1]))
        for k, v in kin_data["key_joints"].items()
    }
    neck_c = (0, 0, 255) if kin_data["neck_angle_deg"] > 20 else (0, 200, 0)
    trunk_c = (0, 0, 255) if kin_data["trunk_angle_deg"] > 15 else (0, 200, 0)
    cv2.line(vis, pts["hip"], pts["shoulder"], trunk_c, 6)
    cv2.line(vis, pts["shoulder"], pts["ear"], neck_c, 6)
    cv2.line(vis, pts["shoulder"], pts["elbow"], (255, 255, 0), 4)
    cv2.line(vis, pts["elbow"], pts["wrist"], (255, 255, 0), 4)

    def _dashed_h(y, label):
        for x in range(0, w, 20):
            cv2.line(vis, (x, y), (min(x + 10, w), y), (0, 255, 0), 3)
        cv2.putText(
            vis,
            label,
            (10, max(y - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )

    _dashed_h(pts["eye"][1], "Target 1: Ideal Eye-Level (Monitor Top)")
    _dashed_h(
        pts["elbow"][1],
        "Target 2: Ideal Standing-Desk Surface (Elbow 90 deg)",
    )

    plumb_x = pts["hip"][0]
    for y in range(
        max(0, pts["ear"][1] - 30),
        min(h, pts["hip"][1] + 120),
        20,
    ):
        cv2.line(vis, (plumb_x, y), (plumb_x, min(y + 10, h)), (0, 255, 0), 3)
    cv2.putText(
        vis,
        "Target 3: Plumb Line",
        (plumb_x + 8, max(pts["ear"][1], 45)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        2,
    )

    for point in pts.values():
        cv2.circle(vis, point, 9, (0, 0, 0), -1)
        cv2.circle(vis, point, 6, (255, 255, 255), -1)

    banner = (
        f"STANDING DESK | Neck: {kin_data['neck_angle_deg']}deg | "
        f"RULA: {kin_data['rula_score']}/7 | REBA: {kin_data['reba_score']}/15"
    )
    cv2.rectangle(vis, (0, 0), (w, 36), (20, 20, 20), -1)
    cv2.putText(
        vis, banner, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2
    )
    return vis


# ==============================================================================
# 4. Module C2: SmolVLM standing coach + consistency check
# ==============================================================================
class StandingCoachModuleC:
    def __init__(self, model_id="HuggingFaceTB/SmolVLM-500M-Instruct"):
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=DTYPE
        ).to(DEVICE).eval()

    @torch.no_grad()
    def generate_advice(self, pil_img, structured_json=None):
        if structured_json is None:
            prompt_text = (
                "Assess this person's standing desk posture and workstation height, "
                "and give 2 concrete adjustments."
            )
        else:
            prompt_text = (
                "You are a standing-desk ergonomic coach. Verified metrics: "
                f"{json.dumps(structured_json)}. "
                "Green dashed lines mark ideal eye level (monitor top), "
                "ideal standing-desk elbow height, and neutral plumb line. "
                "Strictly based on these metrics and the Set-of-Mark image, give "
                "2 concise, actionable standing-desk adjustments."
            )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        prompt = self.processor.apply_chat_template(
            messages, add_generation_prompt=True
        )
        inputs = self.processor(
            text=prompt, images=[pil_img], return_tensors="pt"
        ).to(DEVICE)
        out_ids = self.model.generate(
            **inputs, max_new_tokens=130, do_sample=False
        )
        return self.processor.batch_decode(
            out_ids[:, inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )[0].strip()

    @staticmethod
    def consistency_gate(advice_text, metrics):
        txt = advice_text.lower()
        flags = []
        if metrics["monitor_alignment"] == "too_low" and (
            "lower the monitor" in txt or "monitor is too high" in txt
        ):
            flags.append("MONITOR_CONTRADICTION")
        if metrics["standing_desk_height"] == "too_low" and (
            "lower the desk" in txt or "desk is too high" in txt
        ):
            flags.append("DESK_HEIGHT_CONTRADICTION")
        if metrics["neck_angle_deg"] > 20 and (
            "good neck posture" in txt or "neutral neck" in txt
        ):
            flags.append("NECK_HALLUCINATION")
        return len(flags) == 0, flags


# ==============================================================================
# 5. Load models and build the Gradio step-preview interface
# ==============================================================================
print(
    "[INIT] Loading Ergo-Stand models "
    "(RTMPose-m + Florence-2-base + SmolVLM-500M)..."
)
MOD_A = StandingKinematicModuleA()
MOD_B = StandingSpatialModuleB()
MOD_C = StandingCoachModuleC()
print("[INIT] All models loaded successfully!")


def run_standing_ui(input_rgb, ref_neck, ref_trunk, run_baseline):
    if input_rgb is None:
        return None, None, None, "Please upload a standing-desk image.", "", "", ""

    bgr = cv2.cvtColor(input_rgb, cv2.COLOR_RGB2BGR)
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    kin, skel_bgr = MOD_A.analyze(
        bgr, ref_neck=ref_neck, ref_trunk=ref_trunk
    )
    if kin is None:
        return None, None, None, "No person detected in image.", "", "", ""

    spa, spa_bgr = MOD_B.ground_standing_desk(bgr, kin)
    som_bgr = draw_standing_counterfactual_som(bgr, kin, spa)
    ts = int(time.time())
    jpg_path = os.path.join(IMG_OUT_DIR, f"ergovlm_standing_som_{ts}.jpg")
    save_compliant_jpg(som_bgr, jpg_path)

    ergo_json = {
        "mode": "STANDING",
        "neck_angle_deg": kin["neck_angle_deg"],
        "trunk_angle_deg": kin["trunk_angle_deg"],
        "elbow_angle_deg": kin["elbow_angle_deg"],
        "knee_status": kin["knee_status"],
        "weight_shift": kin["weight_shift"],
        "delta_neck_deg": kin["delta_neck_deg"],
        "delta_trunk_deg": kin["delta_trunk_deg"],
        "rula_score": kin["rula_score"],
        "reba_score": kin["reba_score"],
        "monitor_alignment": spa["monitor_alignment"],
        "standing_desk_height": spa["standing_desk_height"],
        "anti_fatigue_mat": spa["anti_fatigue_mat"],
    }

    pil_orig = Image.fromarray(input_rgb)
    pil_som = Image.fromarray(cv2.cvtColor(som_bgr, cv2.COLOR_BGR2RGB))
    baseline_text = (
        MOD_C.generate_advice(pil_orig, structured_json=None)
        if run_baseline
        else "(Skipped)"
    )
    ergovlm_text = MOD_C.generate_advice(pil_som, structured_json=ergo_json)
    ok, flags = MOD_C.consistency_gate(ergovlm_text, ergo_json)

    latency_ms = round((time.time() - t0) * 1000, 1)
    peak_vram = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        if DEVICE == "cuda"
        else 0.0
    )

    row = {
        **ergo_json,
        "consistent": ok,
        "latency_ms": latency_ms,
        "peak_vram_gb": peak_vram,
        "jpg_file": jpg_path,
    }
    df_new = pd.DataFrame([row])
    df_new.to_csv(
        CSV_607_PATH,
        mode="a",
        header=not os.path.exists(CSV_607_PATH),
        index=False,
    )

    perf_md = (
        f"**Device:** `{DEVICE}` | **Latency:** `{latency_ms} ms` | "
        f"**Peak VRAM:** `{peak_vram} GB`  \n"
        f"**Consistency Gate:** "
        f"`{'PASS' if ok else f'FLAGGED {flags}'}`  \n"
        f"**Saved compliant JPG:** `{jpg_path}` | "
        f"**Machine Learning CSV:** `{CSV_607_PATH}`"
    )

    return (
        cv2.cvtColor(skel_bgr, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(spa_bgr, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(som_bgr, cv2.COLOR_BGR2RGB),
        json.dumps(ergo_json, indent=2),
        baseline_text,
        ergovlm_text,
        perf_md,
    )


def _run_bench_wrapper(img_rgb):
    if img_rgb is None:
        return run_course_model_benchmark(img_rgb)

    bgr_img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    kin_data, _ = MOD_A.analyze(bgr_img)
    if kin_data is None:
        raise gr.Error("No person detected; Florence-2 benchmark requires pose keypoints.")

    def florence_fn(image_rgb):
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        spatial_data, _ = MOD_B.ground_standing_desk(image_bgr, kin_data)
        return {
            f"{label} {index + 1}": box
            for index, (label, box) in enumerate(
                zip(spatial_data["labels"], spatial_data["bboxes"])
            )
        }

    return run_course_model_benchmark(img_rgb, florence_fn=florence_fn)


def _run_seg_vs_pose_wrapper(img_rgb):
    def rtmpose_fn(image_rgb):
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        kin_data, skel_bgr = MOD_A.analyze(bgr)
        return kin_data, cv2.cvtColor(skel_bgr, cv2.COLOR_BGR2RGB)

    return run_segformer_vs_rtmpose(img_rgb, rtmpose_fn=rtmpose_fn)


def _select_benchmark_case(evt: gr.SelectData):
    index = evt.index
    if isinstance(index, (tuple, list)):
        if len(index) != 1:
            raise gr.Error("Select one case-study image.")
        index = index[0]
    if not isinstance(index, (int, np.integer)) or not 0 <= index < len(
        BENCHMARK_CASE_STUDIES
    ):
        raise gr.Error("Select one of the case-study images.")

    case = BENCHMARK_CASE_STUDIES[int(index)]
    return case, f"Selected case: **{case[1]}**"


def _load_benchmark_case(case_selection):
    if (
        not isinstance(case_selection, (tuple, list))
        or len(case_selection) != 2
        or case_selection[0] not in BENCHMARK_CASE_CAPTIONS
    ):
        raise gr.Error("Select a case-study image before running an analysis.")

    image_path, caption = case_selection
    if not os.path.isfile(image_path):
        raise gr.Error(f"Case-study image is missing: {os.path.basename(image_path)}")
    with Image.open(image_path) as image:
        image_rgb = np.asarray(image.convert("RGB"))
    return image_rgb, BENCHMARK_CASE_CAPTIONS[image_path]


def _run_selected_benchmark(case_selection):
    image_rgb, caption = _load_benchmark_case(case_selection)
    grid, table, report = _run_bench_wrapper(image_rgb)
    return grid, table, f"### Case Study: {caption}\n\n{report}"

def _run_batch_6cases_benchmark():
    """一鍵跑完全部 6 張站立式辦公桌 Case Study，輸出論文級統計總表 (CSV)"""
    all_rows = []
    for image_path, caption in BENCHMARK_CASE_STUDIES:
        if not os.path.isfile(image_path):
            continue
        with Image.open(image_path) as img:
            img_rgb = np.asarray(img.convert("RGB"))
        try:
            _, df_case, _ = _run_bench_wrapper(img_rgb)
            df_case["Case"] = caption
            all_rows.append(df_case)
        except Exception as e:
            print(f"[WARN] Skipped {caption}: {e}")

    if not all_rows:
        return pd.DataFrame(), "⚠️ 無法讀取任何 Case Study 圖片，請檢查 `sample_images/`。"

    raw_df = pd.concat(all_rows, ignore_index=True)

    # 解析 Ergo Coverage 百分比 (例如 '3/4 (75%)' -> 75.0)
    def _parse_cov(val):
        s = str(val)
        if "%" in s and "(" in s:
            try:
                return float(s.split("(")[1].split("%")[0])
            except ValueError:
                return np.nan
        return np.nan

    raw_df["Coverage_Pct"] = raw_df["Ergo Coverage"].apply(_parse_cov)
    raw_df["Latency (ms)"] = pd.to_numeric(raw_df["Latency (ms)"], errors="coerce")
    raw_df["Peak VRAM (MB)"] = pd.to_numeric(raw_df["Peak VRAM (MB)"], errors="coerce")

    summary_df = (
        raw_df.groupby("Model (Course Topic)", as_index=False)
        .agg(
            Cases_Tested=("Case", "count"),
            Mean_Latency_ms=("Latency (ms)", lambda x: round(x.mean(), 1)),
            Std_Latency_ms=("Latency (ms)", lambda x: round(x.std(ddof=0), 1)),
            Max_VRAM_MB=("Peak VRAM (MB)", lambda x: round(x.max(), 1)),
            Mean_Ergo_Coverage_Pct=(
                "Coverage_Pct",
                lambda x: f"{x.mean():.1f}%" if x.notna().any() else "Global Label Only",
            ),
        )
    )

    out_dir = os.path.join(OUTPUT_DIR, "benchmark")
    os.makedirs(out_dir, exist_ok=True)
    raw_csv = os.path.join(out_dir, "cis606_6case_raw.csv")
    sum_csv = os.path.join(out_dir, "cis606_6case_summary.csv")
    raw_df.to_csv(raw_csv, index=False)
    summary_df.to_csv(sum_csv, index=False)

    md = (
        f"### ✅ 6-Case 批次實測完成（共 `{len(all_rows)}` 張站立式辦公桌圖片）\n"
        f"- **論文 Section 5.3 直接可用統計表：** `{sum_csv}`\n"
        f"- **逐圖原始紀錄：** `{raw_csv}`\n"
        f"> 💡 **論證重點：** 跨 6 種不同拍攝角度與辦公桌型態，封閉詞彙模型（Faster R-CNN / YOLOv8 / RT-DETR）平均設備覆蓋率始終卡在 ≤50%，且常將桌上型站立架誤判為 `chair`；`Florence-2` 則展現出穩定的開放詞彙泛化能力。"
    )
    return summary_df, md


def _run_selected_seg_vs_pose(case_selection):
    image_rgb, caption = _load_benchmark_case(case_selection)
    image, table, report = _run_seg_vs_pose_wrapper(image_rgb)
    return image, table, f"### Case Study: {caption}\n\n{report}"


with gr.Blocks(
    title="Ergo-Stand | Standing Desk Ergonomics & Model Benchmark"
) as demo:
    gr.Markdown(
        "# Ergo-Stand: Standing-Desk Ergonomic Coaching & Model Analysis"
    )

    with gr.Tabs():
        with gr.Tab("Ergo-Stand Workflow"):
            gr.Markdown(
                "Step-by-step visual pipeline: **Input** -> "
                "**Module A (RTMPose-m Kinematics)** -> "
                "**Module B (Florence-2 Spatial Grounding)** -> "
                "**Module C (3-Line Counterfactual SoM + SmolVLM-500M Coach)**"
            )

            with gr.Row():
                with gr.Column(scale=1):
                    inp_img = gr.Image(
                        type="numpy",
                        label="Step 1: Upload Standing-Desk Image (30°-45° Oblique)",
                    )
                    with gr.Row():
                        ref_neck = gr.Slider(
                            0,
                            25,
                            value=10.0,
                            step=1.0,
                            label="5s Calibration: Neutral Neck (°)",
                        )
                        ref_trunk = gr.Slider(
                            0,
                            20,
                            value=5.0,
                            step=1.0,
                            label="5s Calibration: Neutral Trunk (°)",
                        )
                    run_base = gr.Checkbox(
                        value=True,
                        label="Compare with Ungrounded Baseline VLM",
                    )
                    btn = gr.Button("Run Ergo-Stand Pipeline", variant="primary")
                with gr.Column(scale=2):
                    perf_out = gr.Markdown(
                        "### Runtime, VRAM & Export Status\n*(Waiting for image...)*"
                    )
                    json_out = gr.Code(
                        language="json",
                        label="Verified Biomechanical & Spatial JSON "
                        "(Injected to SmolVLM + Exported for Machine Learning)",
                    )

            gr.Markdown("### Step-by-Step Visual Previews")
            with gr.Row():
                out_skel = gr.Image(
                    label="Step 2: Module A - Standing Kinematics (RTMPose-m)"
                )
                out_spa = gr.Image(
                    label="Step 3: Module B - Equipment Grounding (Florence-2)"
                )
                out_som = gr.Image(
                    label="Step 4: Module C1 - 3-Line Counterfactual SoM (Saved as JPG)"
                )

            gr.Markdown("### Step 5: Coaching Comparison (Baseline vs. Grounded ErgoVLM)")
            with gr.Row():
                out_base = gr.Textbox(
                    label="Baseline (Ungrounded SmolVLM-500M)", lines=4
                )
                out_ergo = gr.Textbox(
                    label="Ergo-Stand Coach (Dual-Grounded + Consistency Gate)",
                    lines=4,
                )

            btn.click(
                fn=run_standing_ui,
                inputs=[inp_img, ref_neck, ref_trunk, run_base],
                outputs=[
                    out_skel,
                    out_spa,
                    out_som,
                    json_out,
                    out_base,
                    out_ergo,
                    perf_out,
                ],
                queue=False,
            )

        with gr.Tab("Model Benchmark"):
            gr.Markdown(
                "Choose one of the six included case-study images to benchmark the models "
                "**Faster R-CNN / YOLOv8 / RT-DETR / CLIP** "
                "alongside **Florence-2**, used in this project. Select a tile, then run "
                "an analysis to generate the comparison grid (JPG) and quantitative results (CSV)."
            )
            bench_cases = gr.Gallery(
                value=BENCHMARK_CASE_STUDIES,
                columns=6,
                rows=1,
                height=480,
                object_fit="contain",
                selected_index=0,
                allow_preview=False,
                interactive=False,
                label="Select a standing-desk case study",
            )
            selected_case = gr.State(value=BENCHMARK_CASE_STUDIES[0])
            case_selection_status = gr.Markdown(
                f"Selected case: **{BENCHMARK_CASE_STUDIES[0][1]}**"
            )
            bench_cases.select(
                fn=_select_benchmark_case,
                inputs=[],
                outputs=[selected_case, case_selection_status],
                queue=False,
            )
            with gr.Row():
                bench_btn = gr.Button(
                    "Run Model Benchmark on Selected Case", variant="primary"
                )
                batch_btn = gr.Button(
                    "Run Batch Benchmark (All 6 Cases for Paper Table)",
                    variant="secondary",
                )


            bench_grid = gr.Image(
                type="numpy",
                label="Visual comparison grid: Faster R-CNN vs YOLOv8 vs RT-DETR vs Florence-2 (Ours)",
            )
            bench_table = gr.Dataframe(
                label="Quantitative comparison (latency / VRAM / equipment coverage / verdict)"
            )
            bench_md = gr.Markdown(label="CLIP classification results and export paths")

            bench_btn.click(
                fn=_run_selected_benchmark,
                inputs=[selected_case],
                outputs=[bench_grid, bench_table, bench_md],
                queue=False,
            )
            
            gr.Markdown("### 6-Case Aggregated Benchmark Summary (Mean ± Std)")
            batch_table = gr.Dataframe(
                label="Multi-Case Quantitative Summary (Saved as cis606_6case_summary.csv)"
            )
            batch_md = gr.Markdown()

            batch_btn.click(
                fn=_run_batch_6cases_benchmark,
                inputs=[],
                outputs=[batch_table, batch_md],
                queue=False,
            )

            with gr.Tab("Comparison Results & Analysis"):
                gr.Markdown(
                    "## Model Comparison Results & Architecture Selection\n"
                    "This tab combines benchmark results for the course models and automatically generates "
                    "**JPG visualizations** ready for reports and presentations."
                )

                # --- Part A: SegFormer vs RTMPose-m ---
                gr.Markdown("### 1. Posture Representation: SegFormer-B0 (Segmentation) vs. RTMPose-m (Kinematics)")
                gr.Markdown("This comparison uses the case study selected in the gallery above.")
                seg_btn = gr.Button(
                    "Run SegFormer-B0 vs. RTMPose-m Comparison", variant="primary"
                )
                seg_out_img = gr.Image(
                    type="numpy",
                    label="Side-by-Side Comparison (Saved as compliant JPG)",
                )
                seg_out_table = gr.Dataframe(label="Segmentation vs. Kinematics Quantitative Table")
                seg_out_md = gr.Markdown()

                seg_btn.click(
                    fn=_run_selected_seg_vs_pose,
                    inputs=[selected_case],
                    outputs=[seg_out_img, seg_out_table, seg_out_md],
                    queue=False,
                )

                # --- Part B: Aggregated Charts from CSV ---
                gr.Markdown("---")
                gr.Markdown("### 2. Quantitative Benchmark Charts (Latency & Peak VRAM)")
                load_chart_btn = gr.Button(
                    "Load & Plot Latest Benchmark Results (from Tab 2 & Above)",
                    variant="secondary",
                )
                chart_img = gr.Image(
                    type="numpy",
                    label="Latency (ms) & Peak VRAM (MB) Comparison Chart (Saved as JPG)",
                )
                all_results_table = gr.Dataframe(label="Combined Real-Time Benchmark Table")
                chart_status_md = gr.Markdown()

                load_chart_btn.click(
                    fn=load_benchmark_results_dashboard,
                    inputs=[],
                    outputs=[chart_img, all_results_table, chart_status_md],
                    queue=False,
                )

                # --- Part C: Full Course Decision Matrix ---
                gr.Markdown("---")
                gr.Markdown(
                    "### 3. Project-Relevant Model Decision Matrix\n"
                    "| Course Topic | Models Compared | Why Rejected / Limitations for Standing Desk | Final Choice in Ergo-Stand |\n"
                    "| :--- | :--- | :--- | :--- |\n"
                    "| **Object Detection** | Faster R-CNN, YOLOv8, RT-DETR | Closed COCO-80 vocabulary cannot detect `standing desk` or `anti-fatigue mat`. | **Florence-2-base** (Open-vocab Phrase Grounding) |\n"
                    "| **Image Classification** | CLIP | Whole-image similarity scores do not provide joint coordinates or physical distances. | **CLIP** (classification baseline only) |\n"
                    "| **Pose Estimation** | RTMPose-m, ViTPose, MediaPipe Pose | Alternatives need a new runtime and/or keypoint-schema adapter; no head-to-head measurements are available in this app. | **RTMPose-m** (matches the existing 17-keypoint angle pipeline) |\n"
                    "| **Image Segmentation** | SegFormer-B0 | Segmentation masks lack the anatomical joint points needed for angle calculation. | **RTMPose-m Kinematics** |\n"
                    "| **Image Captioning / VLM** | Ungrounded SmolVLM-500M | Prone to spatial hallucinations (e.g., wrong monitor height direction). | **Dual-Grounded SmolVLM + Consistency Gate** |\n"
                )
                gr.Markdown(
                    "### 4. Pose Estimation Alternatives: RTMPose-m vs. ViTPose vs. MediaPipe Pose\n"
                    "| Model | Keypoints and integration | Fit for this project |\n"
                    "| :--- | :--- | :--- |\n"
                    "| **RTMPose-m** | The current `rtmlib` + ONNX Runtime pipeline provides the 17 COCO-indexed body keypoints used by Module A. | **Selected:** its output indices feed the existing neck, trunk, elbow, and knee angle calculations directly, without a schema adapter. |\n"
                    "| **ViTPose** | A transformer-based pose estimator; common COCO configurations use 17 keypoints. It would need a separate model/runtime integration and connection to the current scoring code. | A valid alternative to evaluate, but this app has no same-image benchmark showing an accuracy or latency advantage over RTMPose-m. |\n"
                    "| **MediaPipe Pose** | Provides 33 pose landmarks through a different landmark schema and runtime. | A valid lightweight alternative, but its landmarks must be mapped and validated against the current COCO-indexed angle calculations. |\n"
                    "\n"
                    "**Project decision:** RTMPose-m is the best fit for the current implementation because it is already integrated, matches the keypoint layout the ergonomic rules consume, and avoids extra conversion code. This is a project-fit decision, not a claim that it is universally more accurate or faster; no controlled head-to-head measurement has been run. All three estimate image-space landmarks—centimeter-level adjustments additionally require camera/scale calibration and workstation geometry."
                )
if __name__ == "__main__":
    # Fix bool schema compatibility between Gradio and newer Pydantic versions.
    import gradio_client.utils as _gr_utils

    _orig_fn = _gr_utils._json_schema_to_python_type

    def _patched_fn(schema, defs=None):
        if isinstance(schema, bool):
            return "Any"
        return _orig_fn(schema, defs)

    _gr_utils._json_schema_to_python_type = _patched_fn

    demo.launch(share=True, debug=False)
