import json
import html
import os
import re
import threading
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
from ergo_agent_ml import (
    AnthropometricProfileAgent,
    run_ai_planning_agent,
    run_supervised_ml_benchmark,
    run_unsupervised_posture_discovery,
)


# ==============================================================================
# 0. Global environment settings (standing desk only)
# ==============================================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

OUTPUT_DIR = "./ergovlm_standing_outputs"
IMG_OUT_DIR = os.path.join(OUTPUT_DIR, "jpg_results")
CSV_TRAINING_PATH = os.path.join(OUTPUT_DIR, "ergo_standing_for_training.csv")
ACCENT_BROWN_BGR = (60, 94, 139)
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
        os.path.join(SAMPLE_IMAGE_DIR, "thestandingdesk-OdDrvqtSCao-unsplash.jpg"),
        "Case 4 - Full-Body Standing Typing",
    ),
    (
        os.path.join(
            SAMPLE_IMAGE_DIR,
            "thestandingdesk-cgD-TtiJvRY-unsplash.jpg",
        ),
        "Case 5 - Full-Body Standing Desk (Oblique)",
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
            cv2.line(skel_vis, ipts[a], ipts[b], ACCENT_BROWN_BGR, 5)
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
            "keypoint_confidence": {
                "ear": float(sc[idx[0]]),
                "wrist": float(sc[idx[3]]),
                "eye": float(sc[idx[7]]),
            },
        }
        return kin_data, skel_vis


# ==============================================================================
# 2. Module B: standing-desk spatial grounding (Florence-2-base)
# ==============================================================================
def _select_active_display(displays, wrist_xy):
    if not displays:
        return None
    if wrist_xy is None:
        return displays[0]

    wrist_x, wrist_y = float(wrist_xy[0]), float(wrist_xy[1])
    return min(
        displays,
        key=lambda display: (
            0.5 * (display[0][0] + display[0][2]) - wrist_x
        )
        ** 2
        + (
            0.5 * (display[0][1] + display[0][3]) - wrist_y
        )
        ** 2,
    )


class StandingSpatialModuleB:
    def __init__(self, model_id="microsoft/Florence-2-base"):
        self.model_id = model_id
        self.processor = None
        self.model = None
        self._load_lock = threading.Lock()

    def _ensure_loaded(self):
        if self.processor is not None and self.model is not None:
            return self.processor, self.model

        with self._load_lock:
            if self.processor is None or self.model is None:
                processor = AutoProcessor.from_pretrained(
                    self.model_id, trust_remote_code=True
                )
                model = AutoModelForCausalLM.from_pretrained(
                    self.model_id, torch_dtype=DTYPE, trust_remote_code=True
                ).to(DEVICE).eval()
                self.processor, self.model = processor, model

        return self.processor, self.model

    @torch.no_grad()
    def ground_standing_desk(self, bgr_img, kin_data):
        processor, model = self._ensure_loaded()
        pil_img = Image.fromarray(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB))
        task_prompt = "<CAPTION_TO_PHRASE_GROUNDING>"
        text_input = (
            "person. monitor screen. laptop. standing desk converter. "
            "wooden desk riser. desk. keyboard."
        )
        inputs = processor(
            text=task_prompt + text_input,
            images=pil_img,
            return_tensors="pt",
        ).to(DEVICE)
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=DTYPE)

        gen_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=256,
            num_beams=3,
        )
        gen_text = processor.batch_decode(
            gen_ids, skip_special_tokens=False
        )[0]
        parsed = processor.post_process_generation(
            gen_text,
            task=task_prompt,
            image_size=(pil_img.width, pil_img.height),
        )
        grounding = parsed.get(task_prompt, {"bboxes": [], "labels": []})

        eye_y = float(kin_data["key_joints"]["eye"][1])
        ear_y = float(kin_data["key_joints"]["ear"][1])
        elbow_y = kin_data["key_joints"]["elbow"][1]
        img_h = pil_img.height
        eye_conf = kin_data.get("keypoint_confidence", {}).get("eye", 0.0)
        if eye_conf >= 0.5:
            ref_eye_y = eye_y
            view_note = ""
        else:
            ref_eye_y = ear_y
            view_note = "rear-oblique (eye level estimated from ear)"

        monitor_status, desk_status, mat_detected = "not_detected", "not_detected", False
        spatial_vis = bgr_img.copy()
        filtered_boxes, filtered_labels = [], []
        displays = []
        image_area = max(pil_img.width * pil_img.height, 1)

        for box, lbl in zip(grounding["bboxes"], grounding["labels"]):
            x1, y1, x2, y2 = map(int, box)
            box_area_ratio = max(0, x2 - x1) * max(0, y2 - y1) / image_area
            if box_area_ratio < 0.005 or box_area_ratio > 0.85:
                continue
            if (
                lbl.strip().lower() in {"monitor screen", "laptop", "keyboard"}
                and box_area_ratio > 0.45
            ):
                continue
            filtered_boxes.append([x1, y1, x2, y2])
            filtered_labels.append(lbl)
            lbl_l = lbl.lower()
            cv2.rectangle(spatial_vis, (x1, y1), (x2, y2), ACCENT_BROWN_BGR, 2)
            cv2.putText(
                spatial_vis,
                f"[{lbl[:1].upper()}{len(filtered_labels)}] {lbl}",
                (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                ACCENT_BROWN_BGR,
                2,
            )

            if any(
                term in lbl_l for term in ("monitor", "laptop", "screen", "display")
            ):
                display_tag = f"[{lbl[:1].upper()}{len(filtered_labels)}] {lbl}"
                displays.append(([x1, y1, x2, y2], lbl, display_tag))
            elif "desk" in lbl_l or "keyboard" in lbl_l:
                d_off = (y1 - elbow_y) / max(img_h, 1)
                desk_status = (
                    "too_low" if d_off > 0.08 else ("too_high" if d_off < -0.08 else "optimal")
                )
            elif "mat" in lbl_l:
                mat_detected = True

        wrist_xy = kin_data["key_joints"].get("wrist")
        active_display = _select_active_display(displays, wrist_xy)
        if active_display is None:
            active_display_box, active_display_label, active_display_tag = (
                None,
                None,
                None,
            )
        else:
            active_display_box, active_display_label, active_display_tag = active_display

        display_top_y = active_display_box[1] if active_display_box else None
        screen_too_low = (
            display_top_y is not None
            and display_top_y - ref_eye_y > 0.05 * img_h
        )
        if display_top_y is not None:
            offset = (display_top_y - ref_eye_y) / max(img_h, 1)
            monitor_status = (
                "too_low" if offset > 0.08 else ("too_high" if offset < -0.08 else "optimal")
            )

        return {
            "bboxes": filtered_boxes,
            "labels": filtered_labels,
            "monitor_alignment": monitor_status,
            "standing_desk_height": desk_status,
            "anti_fatigue_mat": "present" if mat_detected else "not_detected",
            "display_top_y": display_top_y,
            "eye_y": eye_y,
            "ref_eye_y": ref_eye_y,
            "view_note": view_note,
            "image_height": img_h,
            "screen_too_low": screen_too_low,
            "display_count": len(displays),
            "active_display_label": active_display_label,
            "active_display_tag": active_display_tag,
        }, spatial_vis


# ==============================================================================
# 3. Module C1: standing counterfactual Set-of-Mark overlay
# ==============================================================================
def _draw_text_with_background(
    image, text, origin, color, font_scale=0.55, thickness=2
):
    height, width = image.shape[:2]
    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    padding = 4
    x = max(
        0,
        min(int(origin[0]), max(0, width - text_width - padding * 2)),
    )
    y = max(
        text_height + padding,
        min(int(origin[1]), height - baseline - padding),
    )
    x0, y0 = max(0, x - padding), max(0, y - text_height - padding)
    x1 = min(width, x + text_width + padding)
    y1 = min(height, y + baseline + padding)
    roi = image[y0:y1, x0:x1]
    dark = np.full_like(roi, (18, 18, 18))
    cv2.addWeighted(dark, 0.72, roi, 0.28, 0, roi)
    cv2.putText(
        image,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
    )


def draw_standing_counterfactual_som(
    bgr_img, kin_data, spatial_data, anthropometric_profile=None
):
    vis = bgr_img.copy()
    h, w = vis.shape[:2]
    equipment_labels = []

    for i, (box, lbl) in enumerate(
        zip(spatial_data["bboxes"], spatial_data["labels"])
    ):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), ACCENT_BROWN_BGR, 2)
        equipment_labels.append(
            (f"[{lbl[:1].upper()}{i + 1}] {lbl}", (x1, max(y1 - 8, 48)))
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

    def _dashed_h(y):
        for x in range(0, w, 20):
            cv2.line(vis, (x, y), (min(x + 10, w), y), (0, 255, 0), 3)

    target_2_line_y = pts["elbow"][1]
    if anthropometric_profile is not None:
        target_2_line_y = int(
            round(anthropometric_profile["adaptive_target_2_elbow_y"])
        )
    target_2_line_y = min(h - 1, max(0, target_2_line_y))
    _dashed_h(pts["eye"][1])
    _dashed_h(target_2_line_y)

    plumb_x = pts["hip"][0]
    for y in range(
        max(0, pts["ear"][1] - 30),
        min(h, pts["hip"][1] + 120),
        20,
    ):
        cv2.line(vis, (plumb_x, y), (plumb_x, min(y + 10, h)), (0, 255, 0), 3)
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

    for label, origin in equipment_labels:
        _draw_text_with_background(vis, label, origin, ACCENT_BROWN_BGR)

    target_1_y = min(h - 8, max(52, pts["eye"][1] - 8))
    target_2_y = min(h - 8, max(80, target_2_line_y - 8))
    if target_2_y - target_1_y < 24:
        target_2_y = min(h - 8, target_1_y + 24)
        if target_2_y - target_1_y < 24:
            target_1_y = max(52, target_2_y - 24)
    _draw_text_with_background(vis, "Target 1", (12, target_1_y), (0, 255, 0))
    _draw_text_with_background(vis, "Target 2", (12, target_2_y), (0, 255, 0))

    (target_3_width, _), _ = cv2.getTextSize(
        "Target 3", cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
    )
    target_3_x = min(max(plumb_x + 8, 12), w - target_3_width - 8)
    _draw_text_with_background(
        vis,
        "Target 3",
        (target_3_x, max(52, pts["ear"][1] - 8)),
        (0, 255, 0),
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


def consistency_gate_and_coach(
    vlm_text: str, kin: dict, equip_tags: list[str]
) -> tuple[str, str]:
    """Reject hallucinations and non-actionable text; ground fallback in project metrics."""
    text_clean = (vlm_text or "").strip()
    lower = text_clean.lower()

    forbidden = ["chair", "seat", "sit ", "sitting", "lumbar pillow", "backrest"]
    has_sitting_hallucination = any(word in lower for word in forbidden) or bool(
        re.search(r"\bsit\b", lower)
    )

    action_verbs = [
        "raise",
        "lower",
        "adjust",
        "move",
        "keep",
        "maintain",
        "soften",
        "shift",
        "elevate",
        "place",
        "bring",
    ]
    has_action = any(verb in lower for verb in action_verbs)
    is_too_short = len(text_clean) < 60
    is_banner_echo = lower.startswith("standing desk |") or bool(
        re.fullmatch(r"(\[[A-Z]\d+\][^\n,.]*[,.\s]*)+", text_clean)
    )
    display_top_y = kin.get("display_top_y")
    eye_y = kin.get("ref_eye_y", kin.get("eye_y"))
    image_height = kin.get("image_height")
    view_note = kin.get("view_note", "")
    tags = [str(tag).strip().lower() for tag in (equip_tags or []) if str(tag).strip()]
    display_tags = [
        tag
        for tag in tags
        if any(term in tag for term in ("monitor", "screen", "laptop", "display"))
    ]
    display_count = int(kin.get("display_count", len(display_tags)))
    active_display_label = str(kin.get("active_display_label") or "").lower()
    active_display_name = (
        "laptop" if "laptop" in active_display_label else "monitor"
    )
    eye_note = (
        " (rear-oblique view: eye level estimated from ear landmark)"
        if view_note
        else ""
    )
    screen_too_low = (
        display_top_y is not None
        and eye_y is not None
        and image_height is not None
        and float(display_top_y) > float(eye_y) + 0.05 * float(image_height)
    )
    display_raise_phrases = (
        "raise the monitor",
        "raise your monitor",
        "raise the laptop",
        "raise your laptop",
        "raise the display",
        "raise your display",
        "raise the screen",
        "raise your screen",
        "elevate the monitor",
        "elevate the laptop",
        "elevate the display",
        "elevate the screen",
        "move the display higher",
        "move the screen higher",
        "shift primary viewing",
        "raise the active laptop",
        "raise the active monitor",
    )
    recommends_display_raise = any(phrase in lower for phrase in display_raise_phrases)
    if screen_too_low and display_count >= 2:
        recommends_display_raise = (
            "shift primary viewing" in lower
            or f"raise the active {active_display_name}" in lower
        )

    flags = []
    if has_sitting_hallucination:
        flags.append("SITTING_HALLUCINATION")
    if is_too_short:
        flags.append("TOO_SHORT")
    if not has_action:
        flags.append("NO_ACTION_VERB")
    if is_banner_echo:
        flags.append("OCR_BANNER_ECHO")
    if screen_too_low and not recommends_display_raise:
        flags.append("DISPLAY_TOO_LOW_UNADDRESSED")

    if kin.get("monitor_alignment") == "too_low" and (
        "lower the monitor" in lower or "monitor is too high" in lower
    ):
        flags.append("MONITOR_CONTRADICTION")
    if kin.get("standing_desk_height") == "too_low" and (
        "lower the desk" in lower or "desk is too high" in lower
    ):
        flags.append("DESK_HEIGHT_CONTRADICTION")
    neck = float(kin.get("neck_angle_deg", kin.get("neck_flexion_deg", 0.0)))
    joints = kin.get("key_joints", {})
    wrist = joints.get("wrist")
    elbow = joints.get("elbow")
    wrist_y = float(wrist[1]) if wrist is not None else None
    elbow_y = float(elbow[1]) if elbow is not None else None
    wrists_above_elbows = (
        wrist_y is not None and elbow_y is not None and wrist_y < elbow_y
    )
    if neck > 20 and ("good neck posture" in lower or "neutral neck" in lower):
        flags.append("NECK_HALLUCINATION")
    lower_surface_phrases = (
        "lower the desk",
        "lower the work surface",
        "lower the standing desk",
        "lower the desk surface",
    )
    if wrists_above_elbows and not any(
        phrase in lower for phrase in lower_surface_phrases
    ):
        flags.append("WRISTS_ABOVE_ELBOWS_UNADDRESSED")

    if not flags:
        if screen_too_low:
            return "PASS (DISPLAY_TOO_LOW_ACKNOWLEDGED)", text_clean
        return "PASS", text_clean

    rula = int(kin.get("rula_score", 1))
    reba = int(kin.get("reba_score", 1))
    trunk = float(kin.get("trunk_angle_deg", 0.0))
    knee_status = kin.get("knee_status", "occluded_by_desk")
    hip_shift = kin.get("weight_shift", kin.get("hip_shift_status", "balanced"))
    has_display = any(
        any(term in tag for term in ("monitor", "screen", "laptop", "display"))
        for tag in tags
    )
    has_keyboard = any("keyboard" in tag for tag in tags)
    has_work_surface = any(
        any(term in tag for term in ("desk", "keyboard", "work surface"))
        for tag in tags
    )
    has_mat = any("mat" in tag for tag in tags)
    grounded_items = []
    if has_display:
        grounded_items.append("display")
    if has_work_surface:
        grounded_items.append("desk/keyboard")
    if has_mat:
        grounded_items.append("anti-fatigue mat")
    equipment_text = ", ".join(grounded_items) if grounded_items else "none detected"

    tips = []
    if display_count >= 2 and screen_too_low:
        tips.append(
            f"1. Shift primary viewing to an eye-level monitor, if present, or raise "
            f"the active {active_display_name}{eye_note}: Multiple displays were "
            f"detected and the active screen sits below eye level "
            f"(neck angle: {neck:.1f}°)."
        )
    elif neck > 20:
        if has_display:
            display_tip = (
                f"1. Raise the grounded laptop/monitor to Target 1 (Eye-Level); "
                f"measured neck angle is {neck:.1f}°{eye_note}."
            )
            if has_keyboard:
                display_tip += " Use an external keyboard separately."
            tips.append(display_tip)
        else:
            tips.append(
                f"1. Adjust your viewing position to reduce the measured {neck:.1f}° "
                "neck angle; keep the screen near eye level."
            )
    elif screen_too_low and has_display:
        display_tip = (
            "1. Raise the grounded laptop/monitor to Target 1 (Eye-Level); "
            f"its top edge is more than 5% of the image height below your eye level{eye_note}."
        )
        if has_keyboard:
            display_tip += " Use an external keyboard separately."
        tips.append(display_tip)
    elif neck > 10:
        if has_display:
            tips.append(
                f"1. Slightly raise the grounded display toward eye level; measured neck "
                f"angle is {neck:.1f}°."
            )
        else:
            tips.append(
                f"1. Adjust your viewing direction toward eye level; measured neck angle "
                f"is {neck:.1f}°."
            )
    elif has_display:
        tips.append(
            f"1. Keep the grounded display top near eye level; measured neck angle is {neck:.1f}°."
        )
    else:
        tips.append(
            f"1. Keep your head near neutral; measured neck angle is {neck:.1f}°."
        )

    desk_status = kin.get("standing_desk_height", "not_detected")
    if wrists_above_elbows:
        work_surface = (
            "the grounded work surface"
            if has_work_surface
            else "the work surface, if present"
        )
        tips.append(
            f"2. Lower {work_surface}; Module A measured the wrist above the elbow."
        )
    elif desk_status == "too_low" and has_work_surface:
        tips.append(
            "2. Raise the grounded work surface toward elbow height so your forearms "
            "can rest near horizontal."
        )
    elif desk_status == "too_high" and has_work_surface:
        tips.append(
            "2. Lower the grounded work surface toward elbow height to relax your shoulders."
        )
    elif rula >= 3 and has_work_surface:
        tips.append(
            "2. Adjust the grounded work surface so elbows stay near 90° and wrists remain neutral."
        )
    elif rula >= 3:
        tips.append(
            "2. Keep elbows near 90° and wrists neutral; adjust the work-surface height "
            "if it is outside the camera view."
        )
    elif has_work_surface:
        tips.append(
            "2. Keep the grounded desk/keyboard near elbow height; the current RULA score is "
            f"{rula}/7."
        )
    else:
        tips.append(
            f"2. Keep elbows near 90° and wrists neutral; current upper-limb RULA score is {rula}/7."
        )

    if knee_status == "locked_hyperextended":
        mat_advice = (
            " Use the grounded anti-fatigue mat if available."
            if has_mat
            else " Shift weight periodically between both feet."
        )
        tips.append(
            "3. Soften locked knees with a small bend to reduce static loading."
            + mat_advice
        )
    elif hip_shift != "balanced":
        tips.append(
            "3. Shift weight evenly across both feet; Module A detected an asymmetric "
            "hip/weight shift."
        )
    elif reba >= 3:
        tips.append(
            "3. Keep ears, shoulders, hips, and ankles aligned over the plumb line, "
            "and alternate stance periodically."
        )

    if has_sitting_hallucination:
        reason = "Sitting Hallucination Caught"
    elif is_too_short or not has_action or is_banner_echo:
        reason = "OCR-Echo/Non-Actionable Output Caught"
    else:
        reason = "Consistency Contradiction Caught"
    header = (
        f"Grounded Coaching Plan ({reason}; project heuristic, not a clinical assessment)\n"
        f"Neck: {neck:.1f}° | Trunk: {trunk:.1f}° | RULA: {rula}/7 | REBA: {reba}/15\n"
        f"Module B grounded equipment: {equipment_text}"
        + (f"\nView note: {view_note}" if view_note else "")
    )
    return f"FALLBACK ({', '.join(flags)})", header + "\n" + "\n".join(tips)


def _build_risk_status_html(metrics: dict) -> str:
    rula = int(metrics.get("rula_score", 1))
    reba = int(metrics.get("reba_score", 1))
    if rula >= 5 or reba >= 5:
        risk_label, background, foreground = "HIGH RISK", "#7f1d1d", "#fecaca"
    elif 3 <= rula <= 4:
        risk_label, background, foreground = (
            "MODERATE RISK",
            "#6F4E37",
            "#F5F0E6",
        )
    else:
        risk_label, background, foreground = "LOW RISK", "#14532d", "#bbf7d0"

    view = "Rear-Oblique" if metrics.get("view_note") else "Side"
    legs = (
        "Full-Body"
        if metrics.get("knee_status") != "occluded_by_desk"
        else "Occluded"
    )
    active_display = metrics.get("active_display_tag") or "Not detected"
    gate_status = str(metrics.get("consistency_gate") or "FALLBACK")
    gate = "PASS" if gate_status.startswith("PASS") else "FALLBACK"
    chip_style = (
        "padding:5px 9px;border-radius:999px;background:#1f2937;"
        "color:#f3f4f6;font-size:12px"
    )
    chips = [
        f"View: {view}",
        f"Legs: {legs}",
        f"Active Display: {active_display}",
        f"Consistency Gate: {gate}",
    ]
    return (
        '<div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;'
        'margin:0 0 8px 0">'
        f'<span style="padding:6px 11px;border-radius:999px;'
        f'background:{background};color:{foreground};font-weight:700;'
        f'font-size:12px">{risk_label} · RULA {rula}/7 · REBA {reba}/15</span>'
        + "".join(
            f'<span style="{chip_style}">{html.escape(chip)}</span>'
            for chip in chips
        )
        + "</div>"
    )


# ==============================================================================
# 5. Load models and build the Gradio step-preview interface
# ==============================================================================
print(
    "[INIT] Loading RTMPose-m and SmolVLM-500M; "
    "Florence-2-base will load on first Module B request..."
)
MOD_A = StandingKinematicModuleA()
MOD_B = StandingSpatialModuleB()
MOD_C = StandingCoachModuleC()
print("[INIT] Core models loaded. Florence-2-base is deferred.")


def run_standing_ui(input_rgb, ref_neck, ref_trunk, run_baseline, progress=None):
    if input_rgb is None:
        return None, None, None, "Please upload a standing-desk image.", "", "", ""

    bgr = cv2.cvtColor(input_rgb, cv2.COLOR_RGB2BGR)
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    if progress is not None:
        progress(0.05, desc="Analyzing posture with RTMPose-m")
    kin, skel_bgr = MOD_A.analyze(
        bgr, ref_neck=ref_neck, ref_trunk=ref_trunk
    )
    if kin is None:
        return None, None, None, "No person detected in image.", "", "", ""

    anthropometric_profile = AnthropometricProfileAgent.compute_body_proportions(
        kin["key_joints"]
    )

    if progress is not None:
        progress(0.25, desc="Grounding equipment with Florence-2")
    spa, spa_bgr = MOD_B.ground_standing_desk(bgr, kin)
    som_bgr = draw_standing_counterfactual_som(
        bgr, kin, spa, anthropometric_profile=anthropometric_profile
    )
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
        "cormic_ratio": anthropometric_profile["cormic_ratio"],
        "arm_trunk_ratio": anthropometric_profile["arm_trunk_ratio"],
        "body_somatotype": anthropometric_profile["body_somatotype"],
        "desk_offset_factor": anthropometric_profile["desk_offset_factor"],
        "adaptive_target_2_elbow_y": anthropometric_profile[
            "adaptive_target_2_elbow_y"
        ],
        "monitor_alignment": spa["monitor_alignment"],
        "standing_desk_height": spa["standing_desk_height"],
        "anti_fatigue_mat": spa["anti_fatigue_mat"],
        "grounded_equipment": spa["labels"],
        "active_display": spa["active_display_label"],
        "active_display_tag": spa["active_display_tag"],
        "display_count": spa["display_count"],
        "screen_too_low": spa["screen_too_low"],
        "view_note": spa["view_note"],
    }

    pil_orig = Image.fromarray(input_rgb)
    pil_som = Image.fromarray(cv2.cvtColor(som_bgr, cv2.COLOR_BGR2RGB))
    if progress is not None:
        progress(0.55, desc="Generating ungrounded SmolVLM response")
    baseline_text = (
        MOD_C.generate_advice(pil_orig, structured_json=None)
        if run_baseline
        else "(Skipped)"
    )
    if progress is not None:
        progress(0.75, desc="Generating grounded SmolVLM response")
    ergovlm_text = MOD_C.generate_advice(pil_som, structured_json=ergo_json)
    gate_status, ergovlm_text = consistency_gate_and_coach(
        ergovlm_text, {**kin, **spa}, spa.get("labels", [])
    )
    ergo_json["consistency_gate"] = gate_status
    is_consistent = gate_status.startswith("PASS")

    latency_ms = round((time.time() - t0) * 1000, 1)
    peak_vram = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        if DEVICE == "cuda"
        else 0.0
    )

    row = {
        **ergo_json,
        "consistent": is_consistent,
        "latency_ms": latency_ms,
        "peak_vram_gb": peak_vram,
        "jpg_file": jpg_path,
    }
    df_new = pd.DataFrame([row])
    df_new.to_csv(
        CSV_TRAINING_PATH,
        mode="a",
        header=not os.path.exists(CSV_TRAINING_PATH),
        index=False,
    )

    perf_md = (
        f"**Device:** `{DEVICE}` | **Latency:** `{latency_ms} ms` | "
        f"**Peak VRAM:** `{peak_vram} GB`  \n"
        f"**Consistency Gate:** `{gate_status}`  \n"
        f"**Saved compliant JPG:** `{jpg_path}` | "
        f"**Machine Learning CSV:** `{CSV_TRAINING_PATH}`"
    )
    if progress is not None:
        progress(1.0, desc="Coaching comparison complete")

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
    grid, table, report, jpg_path = _run_bench_wrapper(image_rgb)
    return grid, table, f"### Case Study: {caption}\n\n{report}", jpg_path

def _run_batch_6cases_benchmark(progress=gr.Progress(track_tqdm=False)):
    """Run six vision and ergonomic telemetry cases and export a summary CSV."""
    all_rows = []
    failures = []
    required_columns = {
        "Model",
        "Latency (ms)",
        "Peak VRAM (MB)",
        "Ergo Coverage",
    }

    for index, (image_path, caption) in enumerate(BENCHMARK_CASE_STUDIES):
        progress(index / len(BENCHMARK_CASE_STUDIES), desc=f"Running {caption}")
        if not os.path.isfile(image_path):
            failures.append(f"- {caption}: image file not found (`{image_path}`).")
            continue
        try:
            with Image.open(image_path) as img:
                img_rgb = np.asarray(img.convert("RGB"))
            _, df_case, _, _ = _run_bench_wrapper(img_rgb)
            if df_case is None or df_case.empty:
                raise ValueError("the benchmark returned no model results")
            missing_columns = required_columns.difference(df_case.columns)
            if missing_columns:
                raise ValueError(
                    "the benchmark result is missing columns: "
                    + ", ".join(sorted(missing_columns))
                )
            case_df = df_case.copy()
            case_df["Case"] = caption
            all_rows.append(case_df)
        except Exception as exc:
            failures.append(f"- {caption}: {type(exc).__name__}: {exc}")

    if not all_rows:
        md = "No Module B benchmark results were produced; no summary CSV was written."
        if failures:
            md += "\n\n**Case failures:**\n" + "\n".join(failures)
        progress(1.0, desc="Batch benchmark complete")
        return md, None

    raw_df = pd.concat(all_rows, ignore_index=True)

    # Parse Ergo Coverage values such as '3/4 (75%)' into 75.0.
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
        raw_df.groupby("Model", as_index=False)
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
    raw_csv = os.path.join(out_dir, "six_case_raw.csv")
    sum_csv = os.path.join(out_dir, "six_case_summary.csv")
    raw_df.to_csv(raw_csv, index=False)
    summary_df.to_csv(sum_csv, index=False)

    md = (
        f"### Module B batch benchmark completed ({len(all_rows)} case(s))\n"
        f"- **Benchmark summary table:** `{sum_csv}`\n"
        f"- **Per-image raw records:** `{raw_csv}`\n"
        f"> **Summary:** Mean and standard deviation are calculated from the "
        f"{len(all_rows)} completed case(s); VRAM reports the maximum observed per model."
    )
    if failures:
        md += "\n\n**Cases not included in the summary:**\n" + "\n".join(failures)
    progress(1.0, desc="Batch benchmark complete")
    return md, sum_csv


def _run_selected_seg_vs_pose(case_selection):
    image_rgb, caption = _load_benchmark_case(case_selection)
    image, table, report, jpg_path = _run_seg_vs_pose_wrapper(image_rgb)
    return image, table, f"### Case Study: {caption}\n\n{report}", jpg_path


def _run_selected_coaching_comparison(
    case_selection, progress=gr.Progress(track_tqdm=False)
):
    image_rgb, caption = _load_benchmark_case(case_selection)
    (
        _,
        spatial_image,
        som_image,
        json_or_error,
        baseline_text,
        grounded_text,
        perf_md,
    ) = run_standing_ui(image_rgb, 10.0, 5.0, True, progress=progress)
    if spatial_image is None or som_image is None:
        raise gr.Error(json_or_error or "The Module C comparison could not be completed.")
    risk_status_html = _build_risk_status_html(json.loads(json_or_error))
    return (
        f"### Case Study: {caption}",
        spatial_image,
        som_image,
        baseline_text,
        risk_status_html,
        grounded_text,
        perf_md,
    )


APP_CSS = """
body,
.gradio-container {
    background-color: #F5F0E6 !important;
}

footer svg,
.gradio-container img[alt="logo"],
footer img[alt="logo"] {
    display: none !important;
}

.gradio-container button[aria-label="Reset to default value"] {
    display: none !important;
}

#benchmark-case-gallery,
#benchmark-case-gallery .gallery-container,
#benchmark-case-gallery .grid-wrap,
#benchmark-case-gallery .grid-container {
    height: auto !important;
    min-height: 0 !important;
}

#benchmark-case-gallery .grid-container {
    grid-template-rows: max-content !important;
}
"""


with gr.Blocks(
    title="Ergo-Stand | Standing Desk Ergonomics & Model Benchmark",
    css=APP_CSS,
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
                    gr.Markdown(
                        "### Step 1: Upload Standing-Desk Image (30°-45° Oblique)"
                    )
                    inp_img = gr.Image(
                        type="numpy",
                        label="Step 1: Upload Standing-Desk Image (30°-45° Oblique)",
                        show_label=False,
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
                with gr.Column():
                    gr.Markdown(
                        "**Step 2: Module A - Standing Kinematics (RTMPose-m)**"
                    )
                    out_skel = gr.Image(
                        label="Step 2: Module A - Standing Kinematics (RTMPose-m)",
                        show_label=False,
                    )
                with gr.Column():
                    gr.Markdown(
                        "**Step 3: Module B - Equipment Grounding (Florence-2)**"
                    )
                    out_spa = gr.Image(
                        label="Step 3: Module B - Equipment Grounding (Florence-2)",
                        show_label=False,
                    )
                with gr.Column():
                    gr.Markdown(
                        "**Step 4: Module C1 - 3-Line Counterfactual SoM (Saved as JPG)**"
                    )
                    out_som = gr.Image(
                        label="Step 4: Module C1 - 3-Line Counterfactual SoM (Saved as JPG)",
                        show_label=False,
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
                queue=True,
            )

        with gr.Tab("Model Benchmark"):
            gr.Markdown(
                "## Three-Module Model Benchmark\n"
                "| Module | Pipeline role | Main comparison |\n"
                "| :--- | :--- | :--- |\n"
                "| **A. Posture Kinematics** | Estimate body keypoints and ergonomic angles. | RTMPose-m vs. SegFormer-B0; pose-model alternatives. |\n"
                "| **B. Equipment Grounding** | Locate standing-desk equipment and compare visual model families. | Florence-2 vs. Faster R-CNN / YOLOv8 / RT-DETR. |\n"
                "| **C. Grounded Coaching** | Turn measured posture and equipment into checked advice. | Ungrounded vs. grounded SmolVLM-500M. |"
            )
            gr.Markdown("### Select a standing-desk case study")
            bench_cases = gr.Gallery(
                value=BENCHMARK_CASE_STUDIES,
                columns=6,
                rows=1,
                height="auto",
                object_fit="contain",
                selected_index=0,
                allow_preview=False,
                interactive=False,
                elem_id="benchmark-case-gallery",
                label="Select a standing-desk case study",
                show_label=False,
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
            with gr.Tabs():
                with gr.Tab("Module A: Posture Kinematics"):
                    gr.Markdown(
                        "### Module A: Posture Kinematics\n"
                        "The live comparison runs **SegFormer-B0** and **RTMPose-m** "
                        "on the selected case. ViTPose and MediaPipe Pose are integration "
                        "alternatives only; this app has no measured head-to-head results for them."
                    )
                    seg_btn = gr.Button(
                        "Compare SegFormer-B0 vs. RTMPose-m", variant="primary"
                    )
                    gr.Markdown(
                        "#### Segmentation mask vs. pose keypoints\n"
                        "**Comparison image:** JPG, <= 1920 x 1080"
                    )
                    seg_out_img = gr.Image(
                        type="numpy",
                        format="webp",
                        label="Segmentation mask vs. pose keypoints (JPG)",
                        show_label=False,
                        show_download_button=False,
                    )
                    seg_download = gr.DownloadButton(
                        "Download comparison JPG (<= 1920 x 1080)"
                    )
                    seg_out_table = gr.Dataframe(
                        label="Module A metrics: latency, VRAM, joint angles, RULA / REBA"
                    )
                    seg_out_md = gr.Markdown()

                    seg_btn.click(
                        fn=_run_selected_seg_vs_pose,
                        inputs=[selected_case],
                        outputs=[seg_out_img, seg_out_table, seg_out_md, seg_download],
                        queue=False,
                    )

                    gr.Markdown(
                        "### Pose-estimator selection\n"
                        "| Model | Integration and output | Project fit |\n"
                        "| :--- | :--- | :--- |\n"
                        "| **RTMPose-m** | Existing `rtmlib` + ONNX Runtime pipeline; 17 COCO-indexed keypoints. | **Selected:** directly feeds the current neck, trunk, elbow, and knee angle calculations. |\n"
                        "| **SegFormer-B0** | Produces person and desk segmentation masks. | Comparison baseline only; masks do not provide anatomical joint coordinates. |"
                    )

                with gr.Tab("Module B: Equipment Grounding"):
                    gr.Markdown(
                        "### Module B: Equipment Grounding\n"
                        "Compare Florence-2 open-vocabulary grounding with closed-vocabulary "
                        "detectors using equipment coverage, latency, and VRAM."
                    )
                    bench_btn = gr.Button(
                        "Compare Module B Models on Selected Case", variant="primary"
                    )
                    gr.Markdown(
                        "#### Faster R-CNN vs. YOLOv8 vs. RT-DETR vs. Florence-2\n"
                        "**Comparison image:** JPG, <= 1920 x 1080"
                    )
                    bench_grid = gr.Image(
                        type="numpy",
                        format="webp",
                        label="Module B visual comparison grid",
                        show_label=False,
                        show_download_button=False,
                    )
                    bench_download = gr.DownloadButton(
                        "Download comparison JPG (<= 1920 x 1080)"
                    )
                    bench_table = gr.Dataframe(
                        label="Module B metrics: latency, VRAM, equipment coverage, verdict"
                    )
                    bench_md = gr.Markdown(
                        label="Module B model rationale and export paths"
                    )

                    bench_btn.click(
                        fn=_run_selected_benchmark,
                        inputs=[selected_case],
                        outputs=[bench_grid, bench_table, bench_md, bench_download],
                        queue=False,
                    )

                    batch_btn = gr.Button(
                        "Run Module B Batch Benchmark (All 6 Cases)",
                        variant="secondary",
                    )
                    batch_md = gr.Markdown()
                    batch_csv = gr.DownloadButton(
                        "Download Module B summary CSV"
                    )

                    batch_btn.click(
                        fn=_run_batch_6cases_benchmark,
                        inputs=[],
                        outputs=[batch_md, batch_csv],
                        queue=True,
                    )

                with gr.Tab("Module C: Grounded Coaching"):
                    gr.Markdown(
                        "### Module C: Grounded Coaching\n"
                        "This comparison uses the same SmolVLM-500M model in two conditions: "
                        "an ungrounded baseline from the original image, and a grounded coach "
                        "given Module A measurements plus Module B equipment grounding and "
                        "the Set-of-Mark overlay. A consistency gate checks the grounded advice."
                    )
                    coaching_btn = gr.Button(
                        "Compare Ungrounded and Grounded Coaching",
                        variant="primary",
                    )
                    coaching_case_md = gr.Markdown()
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("#### Module B evidence: equipment grounding")
                            coaching_spatial_img = gr.Image(
                                type="numpy",
                                label="Florence-2 equipment grounding evidence",
                                show_label=False,
                            )
                        with gr.Column():
                            gr.Markdown("#### Module C input: measured posture overlay")
                            coaching_som_img = gr.Image(
                                type="numpy",
                                label="Set-of-Mark posture overlay",
                                show_label=False,
                            )
                    gr.Markdown(
                        "**Counterfactual Targets:** `Target 1` = Ideal Eye-Level "
                        "(Monitor Top) · `Target 2` = Ideal Standing-Desk Surface "
                        "(90° Elbow) · `Target 3` = Vertical "
                        "Ear–Shoulder–Hip–Ankle Plumb Line."
                    )
                    with gr.Row():
                        baseline_out = gr.Textbox(
                            label="Ungrounded SmolVLM-500M baseline",
                            lines=5,
                            interactive=False,
                        )
                        with gr.Column():
                            coaching_risk_status = gr.HTML()
                            grounded_out = gr.Textbox(
                                label="Grounded Ergo-Stand coach",
                                lines=5,
                                interactive=False,
                            )
                    coaching_perf_md = gr.Markdown()

                    coaching_btn.click(
                        fn=_run_selected_coaching_comparison,
                        inputs=[selected_case],
                        outputs=[
                            coaching_case_md,
                            coaching_spatial_img,
                            coaching_som_img,
                            baseline_out,
                            coaching_risk_status,
                            grounded_out,
                            coaching_perf_md,
                        ],
                        queue=True,
                    )
            gr.Markdown("---")
            gr.Markdown("## Cross-Module Comparison Summary")
            gr.Markdown(
                "The chart below combines saved quantitative measurements from Modules A "
                "and B. Module C end-to-end latency and VRAM are shown with its coaching result."
            )
            load_chart_btn = gr.Button(
                "Load Module A/B Latency and VRAM Results",
                variant="secondary",
            )
            gr.Markdown("#### Module A/B latency (ms) and peak VRAM (MB)")
            chart_img = gr.Image(
                type="numpy",
                label="Module A/B latency and VRAM chart (JPG)",
                show_label=False,
            )
            all_results_table = gr.Dataframe(
                label="Module A/B quantitative benchmark results"
            )
            chart_status_md = gr.Markdown()

            load_chart_btn.click(
                fn=load_benchmark_results_dashboard,
                inputs=[],
                outputs=[chart_img, all_results_table, chart_status_md],
                queue=False,
            )

            gr.Markdown(
                "### Three-Module Model Decision Matrix\n"
                "| Module | Selected model(s) | Comparison and decision |\n"
                "| :--- | :--- | :--- |\n"
                "| **A. Posture Kinematics** | **RTMPose-m** | Compared with SegFormer-B0; ViTPose and MediaPipe Pose remain integration alternatives without measured head-to-head results. |\n"
                "| **B. Equipment Grounding** | **Florence-2-base** | Compared with Faster R-CNN, YOLOv8, and RT-DETR for open-vocabulary equipment coverage. |\n"
                "| **C. Grounded Coaching** | **SmolVLM-500M + consistency gate** | Compared with ungrounded SmolVLM using the same model; structured measurements and spatial evidence ground its advice. |"
            )

        with gr.Tab("ErgoAgent (AI & ML)"):
            gr.Markdown(
                "## ErgoAgent: Hybrid AI & Machine Learning Coaching Engine\n"
                "Extends Ergo-Stand's telemetry (`ergo_standing_for_training.csv`) with "
                "**Unsupervised Learning (PCA + K-Means)**, **Supervised Learning Benchmark "
                "(Logistic Regression, k-NN, SVM, Random Forest)**, and **AI Logic & Utility-Based Planning**."
            )
            with gr.Tabs():
                with gr.Tab("1. Unsupervised Discovery (PCA + K-Means)"):
                    gr.Markdown(
                        "### Unsupervised Posture Archetype Discovery\n"
                        "Applies **PCA** dimensionality reduction and **K-Means** clustering "
                        "to discover standing fatigue and posture archetypes."
                    )
                    k_slider = gr.Slider(
                        2, 5, value=3, step=1, label="Number of Clusters (k)"
                    )
                    unsup_btn = gr.Button(
                        "Run PCA + K-Means Posture Discovery", variant="primary"
                    )
                    unsup_img = gr.Image(
                        type="numpy",
                        label="PCA + K-Means Cluster Scatter Plot (JPG)",
                        show_label=False,
                    )
                    unsup_dl = gr.DownloadButton("Download Cluster Plot JPG")
                    unsup_df = gr.Dataframe(label="Cluster Biomechanical Profiles")
                    unsup_md = gr.Markdown()

                    unsup_btn.click(
                        fn=run_unsupervised_posture_discovery,
                        inputs=[k_slider],
                        outputs=[unsup_img, unsup_df, unsup_md, unsup_dl],
                        queue=False,
                    )

                with gr.Tab("2. Supervised ML Benchmark (LR / k-NN / SVM / RF)"):
                    gr.Markdown(
                        "### Supervised Ergonomic Risk Prediction (5-Fold Stratified CV)\n"
                        "Compares **k-NN (k=1 vs k=5)** overfit gaps and **SVM (Linear vs RBF)** "
                        "false-alarm rates, alongside **Logistic Regression** and "
                        "**Random Forest (Ensemble)** on standing-desk biomechanical telemetry."
                    )
                    sup_btn = gr.Button(
                        "Run 5-Fold Supervised ML Benchmark", variant="primary"
                    )
                    sup_img = gr.Image(
                        type="numpy",
                        label="Supervised CV Performance & Confusion Matrix (JPG)",
                        show_label=False,
                    )
                    sup_dl = gr.DownloadButton("Download ML Benchmark Chart JPG")
                    sup_df = gr.Dataframe(
                        label="5-Fold CV, Train/CV Gap, Risk Metrics & Latency"
                    )
                    sup_md = gr.Markdown()

                    sup_btn.click(
                        fn=run_supervised_ml_benchmark,
                        inputs=[],
                        outputs=[sup_img, sup_df, sup_md, sup_dl],
                        queue=False,
                    )

                with gr.Tab("3. AI Logic & Planning Coaching Agent"):
                    gr.Markdown(
                        "### Autonomous Intervention Planner (Logic Rules + Utility Search + Timing Control)\n"
                        "Adjust posture state and **Timing Control** parameters (Persistence Window, Cooldown, Focus Mode) "
                        "to simulate **Tier 1 / Tier 2 / Tier 3** non-intrusive user notifications."
                    )
                    with gr.Row():
                        ag_neck = gr.Slider(0, 60, value=32.0, step=1.0, label="Neck Flexion Angle (deg)")
                        ag_trunk = gr.Slider(0, 35, value=14.0, step=1.0, label="Trunk Flexion Angle (deg)")
                        ag_elbow = gr.Slider(60, 130, value=108.0, step=1.0, label="Elbow Angle (deg)")
                        ag_mins = gr.Slider(0, 120, value=35.0, step=5.0, label="Continuous Standing (min)")
                    with gr.Row():
                        ag_knee = gr.Checkbox(value=True, label="Locked Knees (>175 deg)")
                        ag_asym = gr.Checkbox(value=True, label="Asymmetric Hip Weight Shift")
                        ag_low_scr = gr.Checkbox(value=True, label="Active Display Too Low (>5% below eye)")
                    with gr.Row():
                        ag_dur_sec = gr.Slider(0, 120, value=45.0, step=5.0, label="Hazard Persistence Duration (sec)")
                        ag_cooldown = gr.Slider(0, 30, value=15.0, step=1.0, label="Minutes Since Last Reminder (Cooldown >= 10m)")
                        ag_focus = gr.Checkbox(value=False, label="Focus / Meeting Mode (Defer or Silence Alerts)")
                    plan_btn = gr.Button(
                        "Simulate Timing Gate & Generate AI Coaching Plan", variant="primary"
                    )
                    plan_notif_html = gr.HTML(label="Simulated Tiered User Notification")
                    plan_df = gr.Dataframe(label="Prioritized Intervention Plan (Best-First Utility Search)")
                    plan_md = gr.Markdown()

                    plan_btn.click(
                        fn=run_ai_planning_agent,
                        inputs=[
                            ag_neck, ag_trunk, ag_elbow, ag_knee, ag_asym,
                            ag_low_scr, ag_mins, ag_dur_sec, ag_cooldown, ag_focus,
                        ],
                        outputs=[plan_notif_html, plan_df, plan_md],
                        queue=False,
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

    demo.queue(default_concurrency_limit=1).launch(share=True, debug=False)
