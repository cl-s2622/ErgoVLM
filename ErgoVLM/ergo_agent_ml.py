import os
import time
import heapq
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    accuracy_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


AGENT_OUT_DIR = "./ergovlm_standing_outputs/ergo_agent_ml"
os.makedirs(AGENT_OUT_DIR, exist_ok=True)

FEATURE_COLS = [
    "neck_angle_deg",
    "trunk_angle_deg",
    "elbow_angle_deg",
    "knee_locked",
    "asymmetric_shift",
    "screen_too_low_num",
    "session_minutes",
]

RISK_LABELS = ["LOW", "MODERATE", "HIGH"]


class AnthropometricProfileAgent:
    """
    Computes personalized body proportions and adaptive ergonomic targets
    based on Winter's biomechanical anthropometry standards.
    """

    @staticmethod
    def compute_body_proportions(keypoints_dict):
        """
        Input: keypoints_dict containing 'ear', 'shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle', 'eye'
        Output: Normalized anthropometric ratios and custom ergonomic targets
        """
        pts = keypoints_dict
        p_shoulder = np.array(pts["shoulder"])
        p_elbow = np.array(pts["elbow"])
        p_wrist = np.array(pts["wrist"])
        p_hip = np.array(pts["hip"])
        p_knee = np.array(pts["knee"])
        p_ankle = np.array(pts["ankle"])
        p_eye = np.array(pts["eye"])

        l_trunk = np.linalg.norm(p_shoulder - p_hip)
        l_upper_arm = np.linalg.norm(p_shoulder - p_elbow)
        l_forearm = np.linalg.norm(p_elbow - p_wrist)

        has_legs = p_knee[0] > 0 and p_ankle[0] > 0
        l_thigh = np.linalg.norm(p_hip - p_knee) if has_legs else l_trunk * 0.88
        l_shank = np.linalg.norm(p_knee - p_ankle) if has_legs else l_trunk * 0.82

        total_leg = l_thigh + l_shank
        cormic_ratio = round(float(l_trunk / max(total_leg, 1.0)), 3)
        arm_trunk_ratio = round(
            float((l_upper_arm + l_forearm) / max(l_trunk, 1.0)), 3
        )

        if cormic_ratio > 0.53:
            body_type = "Long-Torso / Short-Legs (High Center of Mass)"
            desk_offset_factor = 1.05
        elif cormic_ratio < 0.46:
            body_type = "Long-Legs / Short-Torso"
            desk_offset_factor = 0.95
        else:
            body_type = "Harmonic Proportional Stature"
            desk_offset_factor = 1.00

        ideal_desk_y = p_shoulder[1] + (
            l_upper_arm * 1.02 * desk_offset_factor
        )
        ideal_eye_y = p_eye[1]

        return {
            "cormic_ratio": cormic_ratio,
            "arm_trunk_ratio": arm_trunk_ratio,
            "body_somatotype": body_type,
            "desk_offset_factor": desk_offset_factor,
            "adaptive_target_1_eye_y": round(float(ideal_eye_y), 1),
            "adaptive_target_2_elbow_y": round(float(ideal_desk_y), 1),
            "trunk_pixel_height": round(float(l_trunk), 1),
        }


def _risk_from_rula_reba(rula: float, reba: float) -> str:
    if rula >= 5 or reba >= 5:
        return "HIGH"
    if rula >= 3 or reba >= 3:
        return "MODERATE"
    return "LOW"


def load_or_build_ergo_dataset(
    csv_path="./ergovlm_standing_outputs/ergo_standing_for_training.csv",
    min_samples=180,
    seed=607,
):
    """
    Load real telemetry exported by Ergo-Stand. If fewer than `min_samples` rows exist,
    augment with biomechanically grounded standing-desk session samples so that
    Unsupervised (PCA/K-Means) and Supervised (5-Fold CV) experiments run reliably.
    """
    real_rows = []
    if os.path.exists(csv_path):
        try:
            df_real = pd.read_csv(csv_path)
            for _, r in df_real.iterrows():
                rula = float(r.get("rula_score", 2))
                reba = float(r.get("reba_score", 2))
                real_rows.append(
                    {
                        "neck_angle_deg": float(r.get("neck_angle_deg", 12.0)),
                        "trunk_angle_deg": float(r.get("trunk_angle_deg", 6.0)),
                        "elbow_angle_deg": float(r.get("elbow_angle_deg", 92.0)),
                        "knee_locked": 1
                        if str(r.get("knee_status", "")) == "locked_hyperextended"
                        else 0,
                        "asymmetric_shift": 1
                        if str(r.get("weight_shift", "balanced")) != "balanced"
                        else 0,
                        "screen_too_low_num": 1 if bool(r.get("screen_too_low", False)) else 0,
                        "session_minutes": float(r.get("session_minutes", 25.0)),
                        "rula_score": rula,
                        "reba_score": reba,
                        "risk_tier": _risk_from_rula_reba(rula, reba),
                        "source": "real_ergostand",
                    }
                )
        except Exception:
            real_rows = []

    rng = np.random.default_rng(seed)
    n_synth = max(0, min_samples - len(real_rows))
    synth_rows = []
    archetypes = ["optimal", "cervical_drift", "lower_limb_fatigue"]

    for i in range(n_synth):
        arch = archetypes[i % 3]
        if arch == "optimal":
            neck = float(np.clip(rng.normal(7.0, 3.0), 0.5, 16.0))
            trunk = float(np.clip(rng.normal(5.0, 2.2), 0.5, 12.0))
            elbow = float(np.clip(rng.normal(92.0, 6.0), 78.0, 108.0))
            knee_locked = int(rng.random() < 0.05)
            asym = int(rng.random() < 0.08)
            low_scr = int(rng.random() < 0.15)
            mins = float(np.clip(rng.normal(18.0, 8.0), 2.0, 40.0))
        elif arch == "cervical_drift":
            neck = float(np.clip(rng.normal(28.0, 8.0), 14.0, 56.0))
            trunk = float(np.clip(rng.normal(12.0, 4.0), 4.0, 24.0))
            elbow = float(np.clip(rng.normal(102.0, 10.0), 72.0, 125.0))
            knee_locked = int(rng.random() < 0.25)
            asym = int(rng.random() < 0.25)
            low_scr = int(rng.random() < 0.85)
            mins = float(np.clip(rng.normal(42.0, 12.0), 15.0, 75.0))
        else:
            neck = float(np.clip(rng.normal(22.0, 9.0), 8.0, 48.0))
            trunk = float(np.clip(rng.normal(16.0, 5.0), 6.0, 30.0))
            elbow = float(np.clip(rng.normal(86.0, 12.0), 65.0, 120.0))
            knee_locked = int(rng.random() < 0.78)
            asym = int(rng.random() < 0.75)
            low_scr = int(rng.random() < 0.55)
            mins = float(np.clip(rng.normal(60.0, 15.0), 25.0, 95.0))

        rula = (
            1
            + (2 if neck > 20 else (1 if neck > 10 else 0))
            + (2 if trunk > 20 else (1 if trunk > 10 else 0))
            + (1 if (elbow < 80 or elbow > 110) else 0)
        )
        reba = rula + (2 if asym else 0) + (1 if knee_locked else 0)
        rula = min(rula, 7)
        reba = min(reba, 15)

        synth_rows.append(
            {
                "neck_angle_deg": round(neck, 2),
                "trunk_angle_deg": round(trunk, 2),
                "elbow_angle_deg": round(elbow, 2),
                "knee_locked": knee_locked,
                "asymmetric_shift": asym,
                "screen_too_low_num": low_scr,
                "session_minutes": round(mins, 1),
                "rula_score": rula,
                "reba_score": reba,
                "risk_tier": _risk_from_rula_reba(rula, reba),
                "source": "synthetic_augmented",
            }
        )

    df = pd.DataFrame(real_rows + synth_rows)
    return df, len(real_rows), len(synth_rows)


# ==============================================================================
# Module A: Unsupervised Learning (PCA + K-Means Posture Discovery)
# ==============================================================================
def run_unsupervised_posture_discovery(
    n_clusters=3,
    csv_path="./ergovlm_standing_outputs/ergo_standing_for_training.csv",
):
    df, n_real, n_synth = load_or_build_ergo_dataset(csv_path=csv_path)
    X = df[FEATURE_COLS].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2, random_state=607)
    X_pca = pca.fit_transform(X_scaled)
    var_ratio = pca.explained_variance_ratio_

    k = int(np.clip(n_clusters, 2, 5))
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=607)
    clusters = kmeans.fit_predict(X_scaled)
    sil = round(float(silhouette_score(X_scaled, clusters)), 3)

    df["Cluster"] = clusters
    profile_df = (
        df.groupby("Cluster", as_index=False)
        .agg(
            Samples=("neck_angle_deg", "count"),
            Mean_Neck_Deg=("neck_angle_deg", lambda s: round(s.mean(), 1)),
            Mean_Trunk_Deg=("trunk_angle_deg", lambda s: round(s.mean(), 1)),
            Mean_Session_Min=("session_minutes", lambda s: round(s.mean(), 1)),
            Locked_Knee_Rate=("knee_locked", lambda s: f"{s.mean()*100:.0f}%"),
            Asym_Shift_Rate=("asymmetric_shift", lambda s: f"{s.mean()*100:.0f}%"),
            High_Risk_Rate=(
                "risk_tier",
                lambda s: f"{(s == 'HIGH').mean()*100:.0f}%",
            ),
        )
    )

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=130)
    palette = ["#10b981", "#f59e0b", "#ef4444", "#3b82f6", "#8b5cf6"]
    for c_id in range(k):
        mask = clusters == c_id
        ax.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            c=palette[c_id % len(palette)],
            label=f"Cluster {c_id} (n={mask.sum()})",
            alpha=0.78,
            edgecolors="white",
            linewidth=0.5,
            s=52,
        )
    centers_pca = pca.transform(kmeans.cluster_centers_)
    ax.scatter(
        centers_pca[:, 0],
        centers_pca[:, 1],
        c="#111827",
        marker="X",
        s=180,
        label="K-Means Centroids",
    )
    ax.set_title(
        f"ErgoAgent Unsupervised Posture Discovery (PCA + K-Means, k={k}, Silhouette={sil})",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel(f"PC1 ({var_ratio[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({var_ratio[1]*100:.1f}% variance)")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(alpha=0.25)
    plt.tight_layout()

    jpg_path = os.path.join(AGENT_OUT_DIR, "unsupervised_pca_kmeans.jpg")
    fig.savefig(jpg_path, format="jpg", pil_kwargs={"quality": 90})
    plt.close(fig)

    csv_out = os.path.join(AGENT_OUT_DIR, "cluster_profiles.csv")
    profile_df.to_csv(csv_out, index=False)

    img_rgb = cv2.cvtColor(cv2.imread(jpg_path), cv2.COLOR_BGR2RGB)
    summary_md = (
        f"### Unsupervised Posture Pattern Discovery\n"
        f"- **Dataset:** `{len(df)}` standing-desk records (`{n_real}` real Ergo-Stand logs + `{n_synth}` biomechanically grounded samples).\n"
        f"- **Dimensionality Reduction (PCA):** PC1 + PC2 explain **`{(var_ratio[0]+var_ratio[1])*100:.1f}%`** of total posture variance.\n"
        f"- **Clustering (K-Means, k={k}):** Silhouette Score = **`{sil}`**.\n"
        f"- **Saved JPG:** `{jpg_path}` | **Cluster CSV:** `{csv_out}`"
    )
    return img_rgb, profile_df, summary_md, os.path.abspath(jpg_path)


# ==============================================================================
# Module B: Supervised Learning & Reminder-Satisfaction Benchmark
# ==============================================================================
def run_supervised_ml_benchmark(
    csv_path="./ergovlm_standing_outputs/ergo_standing_for_training.csv",
):
    df, n_real, n_synth = load_or_build_ergo_dataset(csv_path=csv_path)
    X = df[FEATURE_COLS].values
    y = df["risk_tier"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=607),
        "SVM (Linear Kernel)": SVC(kernel="linear", C=1.5, random_state=607),
        "SVM (RBF Kernel)": SVC(kernel="rbf", C=1.5, random_state=607),
        "Random Forest (Ensemble)": RandomForestClassifier(
            n_estimators=120, max_depth=8, random_state=607
        ),
        "k-NN (k=1)": KNeighborsClassifier(n_neighbors=1),
        "k-NN (k=5)": KNeighborsClassifier(n_neighbors=5),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=607)
    rows = []
    best_model_name = None
    best_rem_f1 = -1.0
    best_preds = None
    rf_importances = None
    lr_coefficients = None
    lr_classes = None

    for name, clf in models.items():
        preds = cross_val_predict(clf, X_scaled, y, cv=skf)
        cm = confusion_matrix(y, preds, labels=RISK_LABELS)

        clf.fit(X_scaled, y)
        train_accuracy = round(
            float(accuracy_score(y, clf.predict(X_scaled))) * 100, 2
        )
        t_inf = time.perf_counter()
        for _ in range(50):
            _ = clf.predict(X_scaled[:1])
        single_inf_ms = round((time.perf_counter() - t_inf) / 50 * 1000, 3)

        acc = round(float(accuracy_score(y, preds)) * 100, 2)
        macro_f1 = round(float(f1_score(y, preds, average="macro")) * 100, 2)

        # Reminder-satisfaction metrics:
        # Safety: HIGH-risk recall & critical miss (HIGH predicted as LOW)
        high_recall = round(float(cm[2, 2] / max(cm[2].sum(), 1)) * 100, 2)
        crit_miss = int(cm[2, 0])
        # UX / Alert Fatigue: False Alarm Rate on LOW-risk neutral posture
        false_alarm_rate = round(
            float((cm[0, 1] + cm[0, 2]) / max(cm[0].sum(), 1)) * 100, 2
        )
        # Binary Reminder Trigger: LOW (0) vs MODERATE/HIGH (1)
        y_bin = (y != "LOW").astype(int)
        p_bin = (preds != "LOW").astype(int)
        rem_f1 = round(float(f1_score(y_bin, p_bin)) * 100, 2)

        if rem_f1 > best_rem_f1:
            best_rem_f1 = rem_f1
            best_model_name = name
            best_preds = preds

        if name.startswith("Random Forest"):
            rf_importances = clf.feature_importances_
        elif name == "Logistic Regression":
            lr_coefficients = clf.coef_.copy()
            lr_classes = clf.classes_.copy()

        rows.append(
            {
                "ML Model": name,
                "Accuracy (%)": acc,
                "Train Accuracy (%)": train_accuracy,
                "Train-CV Accuracy Gap (pp)": round(train_accuracy - acc, 2),
                "Macro-F1 (%)": macro_f1,
                "HIGH-Risk Recall (%)": high_recall,
                "Critical Miss (HIGH->LOW)": crit_miss,
                "False Alarm Rate (%)": false_alarm_rate,
                "Reminder Trigger F1 (%)": rem_f1,
                "Inference (ms)": single_inf_ms,
            }
        )

    res_df = pd.DataFrame(rows).sort_values("Reminder Trigger F1 (%)", ascending=False)
    csv_out = os.path.join(AGENT_OUT_DIR, "supervised_ml_benchmark.csv")
    res_df.to_csv(csv_out, index=False)

    # 3-panel compliant JPG chart (<= 1920x1080)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=120)
    short_names = [
        m.replace(" (Ensemble)", "")
        .replace(" (Linear Kernel)", " (Linear)")
        .replace(" (RBF Kernel)", " (RBF)")
        for m in res_df["ML Model"]
    ]
    x_pos = np.arange(len(res_df))
    w = 0.26

    # Panel 1: Reminder Satisfaction Comparison (Safety vs UX vs Trigger F1)
    axes[0].bar(x_pos - w, res_df["Reminder Trigger F1 (%)"], width=w, label="Reminder F1", color="#10b981")
    axes[0].bar(x_pos, res_df["HIGH-Risk Recall (%)"], width=w, label="HIGH-Risk Recall", color="#3b82f6")
    axes[0].bar(x_pos + w, 100 - res_df["False Alarm Rate (%)"], width=w, label="No-False-Alarm", color="#f59e0b")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(short_names, rotation=18, ha="right", fontsize=8.5)
    axes[0].set_ylim(75, 103)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("User Reminder Satisfaction", fontweight="bold")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: Alert Fatigue (False Alarm Rate) — Lower is Better
    bar_colors = ["#10b981" if v <= 2.5 else ("#f59e0b" if v <= 4.5 else "#ef4444") for v in res_df["False Alarm Rate (%)"]]
    axes[1].bar(x_pos, res_df["False Alarm Rate (%)"], color=bar_colors, width=0.5)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(short_names, rotation=18, ha="right", fontsize=8.5)
    axes[1].set_ylabel("False Alarm Rate (%)")
    axes[1].set_title("Alert Fatigue (Lower = Better UX)", fontweight="bold")
    for i, v in enumerate(res_df["False Alarm Rate (%)"]):
        axes[1].text(i, v + 0.18, f"{v:.2f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_ylim(0, max(res_df["False Alarm Rate (%)"].max() + 1.5, 7.5))
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: Confusion Matrix of Best Reminder Model
    cm_best = confusion_matrix(y, best_preds, labels=RISK_LABELS)
    axes[2].imshow(cm_best, cmap="Blues")
    axes[2].set_xticks(range(len(RISK_LABELS)))
    axes[2].set_yticks(range(len(RISK_LABELS)))
    axes[2].set_xticklabels(RISK_LABELS)
    axes[2].set_yticklabels(RISK_LABELS)
    axes[2].set_xlabel("Predicted Risk Tier")
    axes[2].set_ylabel("True Risk Tier")
    axes[2].set_title(f"Best Reminder Model:\n{best_model_name}", fontweight="bold")
    for i in range(len(RISK_LABELS)):
        for j in range(len(RISK_LABELS)):
            axes[2].text(
                j,
                i,
                str(cm_best[i, j]),
                ha="center",
                va="center",
                color="white" if cm_best[i, j] > cm_best.max() / 2 else "black",
                fontweight="bold",
            )

    plt.tight_layout()
    jpg_path = os.path.join(AGENT_OUT_DIR, "supervised_ml_benchmark.jpg")
    fig.savefig(jpg_path, format="jpg", pil_kwargs={"quality": 90})
    plt.close(fig)

    top_feat_text = ""
    if rf_importances is not None:
        top_idx = np.argsort(rf_importances)[::-1][:3]
        top_feat_text = ", ".join(
            f"`{FEATURE_COLS[i]}` ({rf_importances[i]*100:.1f}%)" for i in top_idx
        )

    lr_top_feat_text = ""
    if lr_coefficients is not None and lr_classes is not None:
        mean_abs_coefficients = np.mean(np.abs(lr_coefficients), axis=0)
        top_idx = np.argsort(mean_abs_coefficients)[::-1][:3]
        lr_top_feat_text = "; ".join(
            f"`{FEATURE_COLS[i]}` (mean |coef| {mean_abs_coefficients[i]:.3f}; "
            + ", ".join(
                f"{class_name}: {lr_coefficients[class_idx, i]:+.3f}"
                for class_idx, class_name in enumerate(lr_classes)
            )
            + ")"
            for i in top_idx
        )

    metrics_by_model = res_df.set_index("ML Model")
    knn_1 = metrics_by_model.loc["k-NN (k=1)"]
    knn_5 = metrics_by_model.loc["k-NN (k=5)"]
    knn_gap_note = (
        "The larger k=1 train-to-CV gap is consistent with greater noise sensitivity "
        "and overfitting from relying on a single neighbor."
        if knn_1["Train-CV Accuracy Gap (pp)"] > knn_5["Train-CV Accuracy Gap (pp)"]
        else "This run does not show a larger k=1 train-to-CV gap than k=5."
    )
    svm_linear_far = metrics_by_model.loc[
        "SVM (Linear Kernel)", "False Alarm Rate (%)"
    ]
    svm_rbf_far = metrics_by_model.loc["SVM (RBF Kernel)", "False Alarm Rate (%)"]
    svm_far_delta = svm_rbf_far - svm_linear_far
    if svm_far_delta > 0:
        svm_far_note = (
            f"Linear has **`{svm_far_delta:.2f} pp`** fewer false alarms in this run, "
            "supporting lower observed alert-fatigue risk."
        )
    elif svm_far_delta < 0:
        svm_far_note = (
            f"Linear has **`{abs(svm_far_delta):.2f} pp`** more false alarms in this run; "
            "the expected reduction is not observed."
        )
    else:
        svm_far_note = "Both kernels have the same false alarm rate."

    best_row = metrics_by_model.loc[best_model_name]
    img_rgb = cv2.cvtColor(cv2.imread(jpg_path), cv2.COLOR_BGR2RGB)
    summary_md = (
        f"### Supervised Reminder-Satisfaction Benchmark\n"
        f"- **Selected Real-Time Reminder Engine:** **`{best_model_name}`** "
        f"(Reminder Trigger F1: **`{best_rem_f1}%`**, Critical Miss `HIGH->LOW`: "
        f"**`{int(best_row['Critical Miss (HIGH->LOW)'])}`**).\n"
        f"- **k-NN Overfitting Check (5-Fold CV):** k=1: train accuracy "
        f"`{knn_1['Train Accuracy (%)']}%`, CV accuracy `{knn_1['Accuracy (%)']}%`, "
        f"gap `{knn_1['Train-CV Accuracy Gap (pp)']} pp`; "
        f"k=5: train accuracy `{knn_5['Train Accuracy (%)']}%`, "
        f"CV accuracy `{knn_5['Accuracy (%)']}%`, "
        f"gap `{knn_5['Train-CV Accuracy Gap (pp)']} pp`. {knn_gap_note}\n"
        f"- **SVM Kernel / Alert-Fatigue Comparison:** Linear false alarm rate "
        f"`{svm_linear_far}%` vs RBF `{svm_rbf_far}%`; {svm_far_note}\n"
        f"- **Interpretability — Logistic Regression:** Top 3 standardized-feature "
        f"coefficients (ranked by mean absolute coefficient; signed by class): "
        f"{lr_top_feat_text}.\n"
        f"- **Explainability — Random Forest:** Top 3 global feature importances: "
        f"{top_feat_text}.\n"
        f"- **Saved JPG:** `{jpg_path}` | **Benchmark CSV:** `{csv_out}`"
    )
    return img_rgb, res_df, summary_md, os.path.abspath(jpg_path)


# ==============================================================================
# Module C: AI Logic, Search, Timing Control & Tiered Notification Agent
# ==============================================================================
def run_ai_planning_agent(
    neck_deg: float,
    trunk_deg: float,
    elbow_deg: float,
    knee_locked: bool,
    asymmetric_shift: bool,
    screen_too_low: bool,
    session_minutes: float,
    hazard_duration_sec: float = 45.0,
    mins_since_last_alert: float = 15.0,
    focus_mode: bool = False,
):
    """
    Hybrid AI Agent combining:
    1. First-Order Logic Rules (deterministic hazard detection & safety guardrails)
    2. Utility-Based Best-First Search / Planning (prioritizes highest risk-reduction
       interventions per unit of user disruption)
    3. Temporal Timing Control Gate (Persistence Window, Cooldown, Focus-Mode Deferral)
       & Tiered Non-Intrusive Notification Strategy (Tier 1 / Tier 2 / Tier 3)
    """
    fired_rules = []
    candidate_actions = []

    # Estimate RULA / REBA risk tier for timing & notification tiering
    rula = (
        1
        + (2 if neck_deg > 20 else (1 if neck_deg > 10 else 0))
        + (2 if trunk_deg > 20 else (1 if trunk_deg > 10 else 0))
        + (1 if (elbow_deg < 80 or elbow_deg > 110) else 0)
    )
    reba = rula + (2 if asymmetric_shift else 0) + (1 if knee_locked else 0)
    risk_tier = _risk_from_rula_reba(min(rula, 7), min(reba, 15))

    if neck_deg > 20 or screen_too_low:
        fired_rules.append("RULE_1: (neck_deg > 20 OR screen_too_low) => CERVICAL_FLEXION_HAZARD")
        utility = (neck_deg * 1.4) + (25.0 if screen_too_low else 0.0)
        candidate_actions.append(
            (
                -utility,
                15,
                "Raise Active Display to Target 1 (Eye-Level)",
                f"Neck flexion is {neck_deg:.1f} deg; aligning screen top with eye level reduces cervical spine load.",
                "High (-2 RULA)",
            )
        )

    if elbow_deg < 80 or elbow_deg > 110:
        fired_rules.append("RULE_2: (elbow_deg < 80 OR elbow_deg > 110) => WORK_SURFACE_MISALIGNMENT")
        utility = abs(elbow_deg - 90.0) * 1.8
        direction = "Lower" if elbow_deg < 80 else "Raise"
        candidate_actions.append(
            (
                -utility,
                20,
                f"{direction} Standing-Desk Surface to 90 deg Elbow Height",
                f"Measured elbow angle is {elbow_deg:.1f} deg; calibrating desk plane restores neutral wrist posture.",
                "Moderate (-1 RULA)",
            )
        )

    if knee_locked:
        fired_rules.append("RULE_3: (knee_angle > 175) => POSTERIOR_KNEE_HYPEREXTENSION")
        candidate_actions.append(
            (
                -42.0,
                5,
                "Soften Locked Knees (Micro-Bend Stance)",
                "Posterior knee locking impedes venous return; a slight bend engages quadriceps safely.",
                "Moderate (-1 REBA)",
            )
        )

    if asymmetric_shift:
        fired_rules.append("RULE_4: (hip_tilt > threshold) => ASYMMETRIC_PELVIC_LOADING")
        candidate_actions.append(
            (
                -48.0,
                5,
                "Re-Center Weight Evenly Across Both Feet",
                "Asymmetric hip tilt creates unilateral lumbar shear; distribute load 50/50.",
                "High (-2 REBA)",
            )
        )

    if session_minutes >= 45:
        fired_rules.append("RULE_5: (session_minutes >= 45) => STATIC_STANDING_FATIGUE_THRESHOLD")
        candidate_actions.append(
            (
                -(session_minutes * 0.9),
                120,
                "Schedule 2-Minute Mobility Micro-Break",
                f"Continuous standing duration reached {session_minutes:.0f} min; brief walking restores circulation.",
                "Preventive (Fatigue Reset)",
            )
        )

    heapq.heapify(candidate_actions)
    plan_rows = []
    step_num = 1
    while candidate_actions:
        neg_u, effort_s, action, rationale, impact = heapq.heappop(candidate_actions)
        plan_rows.append(
            {
                "Priority": f"Step {step_num}",
                "Planned Intervention": action,
                "Utility Score": round(-neg_u, 1),
                "Est. Time (s)": effort_s,
                "Expected Impact": impact,
                "Biomechanical Rationale": rationale,
            }
        )
        step_num += 1

    if not plan_rows:
        fired_rules.append("RULE_0: ALL_METRICS_NEUTRAL => MAINTAIN_STANDING_POSTURE")
        plan_rows.append(
            {
                "Priority": "Step 1",
                "Planned Intervention": "Maintain Current Neutral Standing Posture",
                "Utility Score": 10.0,
                "Est. Time (s)": 0,
                "Expected Impact": "Optimal (Maintain)",
                "Biomechanical Rationale": "All measured angles and session duration are within ergonomic targets.",
            }
        )

    # Step 3: Temporal Timing Control Gate & Tiered Notification Decision
    top_action = plan_rows[0]["Planned Intervention"]
    cooldown_min = 10.0

    if risk_tier == "LOW" and session_minutes < 45:
        tier_badge = "NO ALERT (NEUTRAL POSTURE)"
        bg, fg, border = "#14532d", "#bbf7d0", "#22c55e"
        modality = "Desktop Tray Icon: Green (Silent)"
        timing_note = "Posture is neutral and standing duration is below 45 min. No interruption needed."
        fired_rules.append("TIMING_GATE: PASS_SILENT (No hazard detected)")
    elif mins_since_last_alert < cooldown_min:
        tier_badge = f"SUPPRESSED — COOLDOWN ACTIVE ({mins_since_last_alert:.0f}/{cooldown_min:.0f} min)"
        bg, fg, border = "#1f2937", "#e5e7eb", "#6b7280"
        modality = "Suppressed (Alert-Fatigue Prevention)"
        timing_note = (
            f"Last reminder was {mins_since_last_alert:.0f} min ago (< {cooldown_min:.0f} min cooldown). "
            "Logged silently to prevent alert fatigue."
        )
        fired_rules.append("TIMING_GATE: SUPPRESS_COOLDOWN (Prevent alert fatigue)")
    elif session_minutes >= 45:
        if focus_mode:
            tier_badge = "TIER 3 DEFERRED — FOCUS / MEETING MODE"
            bg, fg, border = "#312e81", "#e0e7ff", "#818cf8"
            modality = "Silent Amber Tray Pulse (Micro-break deferred +10 min)"
            timing_note = (
                f"Standing duration reached {session_minutes:.0f} min, but Focus/Meeting Mode is ON. "
                "Deferring 2-min break prompt to avoid interrupting workflow."
            )
            fired_rules.append("TIMING_GATE: DEFER_TIER_3 (Focus/Meeting Mode active)")
        else:
            tier_badge = "TIER 3 — ACTIVE MICRO-BREAK REMINDER"
            bg, fg, border = "#7f1d1d", "#fecaca", "#ef4444"
            modality = "2-Min Break Countdown Card + Optional Gentle Chime / Local TTS"
            timing_note = (
                f"Continuous standing reached {session_minutes:.0f} min (>= 45 min) and cooldown cleared. "
                f"Primary action: {top_action}."
            )
            fired_rules.append("TIMING_GATE: TRIGGER_TIER_3 (Static fatigue threshold reached)")
    elif risk_tier == "HIGH":
        if hazard_duration_sec < 30:
            tier_badge = f"SUPPRESSED — TRANSIENT MOVEMENT ({hazard_duration_sec:.0f}s < 30s)"
            bg, fg, border = "#1f2937", "#e5e7eb", "#6b7280"
            modality = "Suppressed (Waiting for 30s Persistence Window)"
            timing_note = (
                "HIGH-risk posture lasted under 30s (e.g., reaching for water or phone). "
                "Holding reminder until sustained."
            )
            fired_rules.append("TIMING_GATE: SUPPRESS_TRANSIENT (< 30s HIGH persistence)")
        elif focus_mode:
            tier_badge = "TIER 2 DOWNGRADED → SILENT AMBIENT CUE (FOCUS MODE)"
            bg, fg, border = "#312e81", "#e0e7ff", "#818cf8"
            modality = "Silent Corner Badge Only (No Pop-up / No Sound)"
            timing_note = (
                f"Sustained HIGH risk ({hazard_duration_sec:.0f}s), downgraded to silent visual cue "
                f"due to Focus Mode. Top fix: {top_action}."
            )
            fired_rules.append("TIMING_GATE: DOWNGRADE_TIER_2 (Focus Mode active)")
        else:
            tier_badge = "TIER 2 — ACTIONABLE VISUAL COACH CARD"
            bg, fg, border = "#991b1b", "#fee2e2", "#f87171"
            modality = "Side Coaching Card + 3-Line SoM Thumbnail [Done | Snooze 10m]"
            timing_note = (
                f"HIGH risk persisted for {hazard_duration_sec:.0f}s (>= 30s) and cooldown cleared. "
                f"Delivering Step 1: {top_action}."
            )
            fired_rules.append("TIMING_GATE: TRIGGER_TIER_2 (Sustained HIGH risk >= 30s)")
    else:  # MODERATE
        if hazard_duration_sec < 60:
            tier_badge = f"SUPPRESSED — TRANSIENT DRIFT ({hazard_duration_sec:.0f}s < 60s)"
            bg, fg, border = "#1f2937", "#e5e7eb", "#6b7280"
            modality = "Suppressed (Waiting for 60s Persistence Window)"
            timing_note = (
                "MODERATE posture drift lasted under 60s. Holding reminder to avoid false interruptions."
            )
            fired_rules.append("TIMING_GATE: SUPPRESS_TRANSIENT (< 60s MODERATE persistence)")
        else:
            tier_badge = "TIER 1 — AMBIENT NON-INTRUSIVE CUE"
            bg, fg, border = "#78350f", "#fde68a", "#f59e0b"
            modality = "Silent 3s OS Toast + Yellow Tray Icon (Flow-Preserving)"
            timing_note = (
                f"MODERATE drift persisted for {hazard_duration_sec:.0f}s (>= 60s). "
                f"Delivering gentle cue: {top_action}."
            )
            fired_rules.append("TIMING_GATE: TRIGGER_TIER_1 (Sustained MODERATE drift >= 60s)")

    # Build a realistic simulated desktop home screen for the plugin preview.
    tray_dot = "#22c55e"
    tray_text = "ErgoAgent: Neutral"
    edge_glow = "none"
    overlay_html = ""
    active_app_title = (
        "Zoom Meeting — Q4 Product Review (Screen Sharing)"
        if focus_mode
        else "VS Code — project_report.tex (Active Work)"
    )

    if "NO ALERT" in tier_badge:
        tray_dot = "#22c55e"
        tray_text = "ErgoAgent: Optimal"
        overlay_html = ""
    elif "SUPPRESSED" in tier_badge:
        tray_dot = "#9ca3af"
        tray_text = "ErgoAgent: Suppressed"
        overlay_html = (
            '<div style="position:absolute;top:40px;right:14px;background:rgba(31,41,55,0.88);'
            'color:#d1d5db;padding:6px 12px;border-radius:999px;font-size:11.5px;'
            'border:1px solid #4b5563;backdrop-filter:blur(6px)">'
            f'🔇 {tier_badge}</div>'
        )
    elif "TIER 1" in tier_badge:
        tray_dot = "#f59e0b"
        tray_text = "ErgoAgent: Mild Drift"
        edge_glow = "inset 0 0 24px rgba(245, 158, 11, 0.55)"
        overlay_html = (
            '<div style="position:absolute;top:40px;right:14px;background:rgba(120,53,15,0.92);'
            'color:#fde68a;padding:8px 14px;border-radius:10px;font-size:12px;'
            'border:1px solid #f59e0b;box-shadow:0 4px 12px rgba(0,0,0,0.35)">'
            '<b>🟡 Tier 1 Ambient Cue</b> · Silent 3s Toast<br>'
            f'<span style="font-size:11.5px">Gentle check: {top_action}</span></div>'
        )
    elif "TIER 2 DOWNGRADED" in tier_badge or "TIER 3 DEFERRED" in tier_badge:
        tray_dot = "#818cf8"
        tray_text = "ErgoAgent: Focus Deferred"
        overlay_html = (
            '<div style="position:absolute;top:40px;right:14px;background:rgba(49,46,129,0.92);'
            'color:#e0e7ff;padding:8px 14px;border-radius:10px;font-size:12px;'
            'border:1px solid #818cf8;box-shadow:0 4px 12px rgba(0,0,0,0.35)">'
            f'<b>🌙 {tier_badge}</b><br>'
            '<span style="font-size:11.5px">Silent tray pulse only — active meeting undisturbed.</span></div>'
        )
    elif "TIER 2" in tier_badge:
        tray_dot = "#ef4444"
        tray_text = "ErgoAgent: Action Needed"
        edge_glow = "inset 0 0 18px rgba(239, 68, 68, 0.35)"
        icon_hint = (
            "⬆️ Raise Display"
            if "Display" in top_action
            else ("🦵 Soften Knees" if "Knees" in top_action else "⚖️ Balance Stance")
        )
        overlay_html = (
            '<div style="position:absolute;top:42px;right:16px;width:270px;background:rgba(17,24,39,0.94);'
            'color:#f9fafb;padding:12px 14px;border-radius:12px;border:1px solid #ef4444;'
            'box-shadow:0 10px 25px rgba(0,0,0,0.45);backdrop-filter:blur(8px)">'
            '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">'
            '<span style="font-size:11px;font-weight:700;color:#fca5a5;letter-spacing:0.5px">TIER 2 · GLANCEABLE CARD</span>'
            '<span style="font-size:11px;color:#9ca3af">15s fix</span></div>'
            f'<div style="font-size:15px;font-weight:700;margin-bottom:4px">{icon_hint}</div>'
            f'<div style="font-size:11.5px;color:#d1d5db;margin-bottom:10px">{top_action}</div>'
            '<div style="display:flex;gap:6px">'
            '<span style="background:#10b981;color:#052e16;padding:4px 9px;border-radius:6px;font-size:11px;font-weight:700">✓ Done</span>'
            '<span style="background:#374151;color:#e5e7eb;padding:4px 9px;border-radius:6px;font-size:11px">View SoM</span>'
            '<span style="background:#374151;color:#e5e7eb;padding:4px 9px;border-radius:6px;font-size:11px">Snooze 10m</span>'
            '</div></div>'
        )
    else:
        tray_dot = "#ef4444"
        tray_text = "ErgoAgent: Break Due"
        edge_glow = "inset 0 0 22px rgba(239, 68, 68, 0.45)"
        overlay_html = (
            '<div style="position:absolute;bottom:18px;right:16px;width:285px;background:rgba(127,29,29,0.95);'
            'color:#fef2f2;padding:14px 16px;border-radius:12px;border:1px solid #f87171;'
            'box-shadow:0 12px 28px rgba(0,0,0,0.5)">'
            '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">'
            '<span style="font-size:11px;font-weight:700;color:#fecaca">TIER 3 · ACTIVE MICRO-BREAK</span>'
            '<span style="font-size:11px;background:rgba(0,0,0,0.3);padding:2px 6px;border-radius:4px">🔊 Soft Chime</span></div>'
            '<div style="font-size:18px;font-weight:800;margin-bottom:4px">🚶 02:00 Mobility Reset</div>'
            f'<div style="font-size:11.5px;color:#fee2e2;margin-bottom:10px">Standing for {session_minutes:.0f} min. Walk briefly to restore lower-limb circulation.</div>'
            '<div style="display:flex;gap:6px">'
            '<span style="background:#fef2f2;color:#7f1d1d;padding:4px 10px;border-radius:6px;font-size:11px;font-weight:700">Start 2m Timer</span>'
            '<span style="background:rgba(0,0,0,0.35);color:#fee2e2;padding:4px 10px;border-radius:6px;font-size:11px">Defer +10m</span>'
            '</div></div>'
        )

    notif_html = (
        f'<div style="font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;'
        f'color:{fg} !important;margin-bottom:12px">'
        f'<div style="border-left:5px solid {border};background:{bg};color:{fg} !important;'
        f'padding:10px 14px;border-radius:8px;margin-bottom:10px">'
        f'<div style="font-weight:700;font-size:13.5px;color:{fg} !important">'
        f'Decision: {tier_badge}</div>'
        f'<div style="font-size:12px;margin-top:2px;color:{fg} !important">'
        f'<b style="color:{fg} !important">Modality:</b> {modality} · '
        f'<b style="color:{fg} !important">Rationale:</b> {timing_note}</div>'
        '</div>'
        f'<div style="position:relative;height:255px;border-radius:12px;overflow:hidden;'
        f'background:linear-gradient(135deg,#0f172a 0%,#1e293b 55%,#334155 100%);'
        f'border:1px solid #475569;box-shadow:{edge_glow}, 0 8px 20px rgba(0,0,0,0.25)">'
        '<div style="height:28px;background:rgba(15,23,42,0.92);color:#e2e8f0;display:flex;'
        'justify-content:space-between;align-items:center;padding:0 12px;font-size:11.5px;border-bottom:1px solid #334155">'
        '<div><b>Workspace</b> &nbsp; File &nbsp; Edit &nbsp; View &nbsp; Window</div>'
        f'<div style="display:flex;align-items:center;gap:10px">'
        f'<span style="display:inline-flex;align-items:center;gap:5px;background:rgba(255,255,255,0.08);padding:2px 8px;border-radius:999px">'
        f'<span style="width:8px;height:8px;border-radius:50%;background:{tray_dot};display:inline-block"></span>'
        f'{tray_text}</span>'
        '<span>14:35</span></div></div>'
        '<div style="margin:18px 22px;width:62%;height:175px;background:#0b1120;border-radius:8px;'
        'border:1px solid #334155;box-shadow:0 6px 18px rgba(0,0,0,0.4);overflow:hidden">'
        '<div style="height:24px;background:#1e293b;padding:0 10px;display:flex;align-items:center;gap:6px;font-size:11px;color:#94a3b8">'
        '<span style="width:8px;height:8px;border-radius:50%;background:#ef4444"></span>'
        '<span style="width:8px;height:8px;border-radius:50%;background:#f59e0b"></span>'
        '<span style="width:8px;height:8px;border-radius:50%;background:#22c55e"></span>'
        f'<span style="margin-left:6px">{active_app_title}</span></div>'
        '<div style="padding:12px;font-family:monospace;font-size:11.5px;color:#94a3b8;line-height:1.55">'
        '<span style="color:#38bdf8">\\section</span>{Introduction}<br>'
        'Standing workstations are widely adopted in modern hybrid offices...<br>'
        '<span style="color:#4ade80">% User actively typing in Flow State (zero window obstruction)</span><br>'
        'ErgoAgent monitors posture locally with 0 cloud telemetry...<span style="color:#f8fafc">|</span>'
        '</div></div>'
        f'{overlay_html}'
        '</div>'
        '<div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px;'
        'padding:8px 12px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;font-size:12px;color:#334155">'
        '<div><b>ErgoAgent Desktop Plugin (Prototype Preview)</b> · Calm Technology Tray Client (Local-Only)</div>'
        '<div style="display:flex;gap:8px">'
        '<span style="background:#0f172a;color:#f8fafc;padding:4px 10px;border-radius:6px;font-size:11.5px;font-weight:600">macOS Menu Bar (.dmg)</span>'
        '<span style="background:#1d4ed8;color:#f8fafc;padding:4px 10px;border-radius:6px;font-size:11.5px;font-weight:600">Windows Tray (.exe)</span>'
        '</div></div></div>'
    )

    plan_df = pd.DataFrame(plan_rows)
    rules_md = (
        "### AI Logic Inference, Timing Gate & Privacy Guardrails\n"
        f"**Computed Risk Tier:** `{risk_tier}` (RULA `{min(rula, 7)}/7`, REBA `{min(reba, 15)}/15`)  \n"
        "**Triggered First-Order Logic & Timing Rules:**\n"
        + "\n".join(f"- `{r}`" for r in fired_rules)
        + "\n\n**Ethical & Privacy Verification:**\n"
        "- **Local-First Execution:** 100% on-device inference; zero raw video or biometric frames transmitted to cloud.\n"
        "- **Non-Diagnostic Scope:** Screening heuristic only; users with persistent pain should consult a licensed physiotherapist."
    )
    return notif_html, plan_df, rules_md
