#!/usr/bin/env python3
"""
active_explorer_angle_vggt.py

Same as active_explorer_angle_subset.py but adds VGGT+SAM2+CLIP 3D scene
graph at every step. The scene graph reports bboxes for target and distractor.
Gemini receives the scene graph + history images + current image.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

import torch
import open_clip
from PIL import Image

from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

try:
    from google import genai
    from google.genai import types as genai_types
except Exception:
    genai = None
    genai_types = None

import yaml
import cv2

import omnigibson as og
from omnigibson.macros import gm

gm.ENABLE_FLATCACHE        = False
gm.USE_GPU_DYNAMICS        = False
gm.ENABLE_OBJECT_STATES    = True
gm.ENABLE_TRANSITION_RULES = False

# ── Config ─────────────────────────────────────────────────────────────────────
DEFAULT_SUBSET_FILE   = "../angle_confusion_subset.json"
DEFAULT_RENDERS_ROOT  = "../renders_angle_confusion_v2"
DEFAULT_RESULTS_ROOT  = "../results_active_angle_vggt"
DEFAULT_OUTPUT_ROOT   = "../active_output_angle_vggt"
DEFAULT_RESULT_FILE   = "active_angle_answer.json"
DEFAULT_LOG_FILE      = "exploration_log.json"

DEFAULT_OPENAI_MODEL  = "gpt-5"
DEFAULT_GEMINI_MODEL  = "gemini-3.1-pro-preview"

MOVE_STEP             = 0.25
TURN_STEP             = 15.0
MAX_STEPS             = 30
CONFIDENCE_THRESHOLD  = 0.8
IMAGE_HISTORY_LIMIT   = 5

CAMERA_ACTIONS = (
    "move_forward", "move_backward", "move_left", "move_right",
    "move_up", "move_down",
    "turn_left", "turn_right", "turn_up", "turn_down",
)

# ── VGGT / SAM2 / CLIP ────────────────────────────────────────────────────────
DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"
SAM2_CHECKPOINT = "checkpoints/sam2.1_hiera_large.pt"
SAM2_CONFIG     = "configs/sam2.1/sam2.1_hiera_l.yaml"
FEATURE_MODEL   = "clip-l14"
MAX_AREA_RATIO  = 0.15
VGGT_WINDOW     = 6

IGNORE_LABELS = [
    "furniture", "floor", "ceiling", "wall", "toilet",
    "table", "bed", "background", "wall post", "column",
]

# ── Lazy-loaded models ────────────────────────────────────────────────────────
_vggt_model = None
_sam2_gen   = None
_clip_model = None
_clip_pre   = None
_clip_tok   = None


def get_vggt():
    global _vggt_model
    if _vggt_model is None:
        print("[VGGT] Loading model ...")
        _vggt_model = VGGT.from_pretrained("facebook/vggt-1b").to(DEVICE).eval()
    return _vggt_model


def get_sam2():
    global _sam2_gen
    if _sam2_gen is None:
        print("[SAM2] Loading model ...")
        sam2_model = build_sam2(SAM2_CONFIG, SAM2_CHECKPOINT, device=DEVICE)
        _sam2_gen  = SAM2AutomaticMaskGenerator(
            model=sam2_model, points_per_side=32, points_per_batch=64,
            pred_iou_thresh=0.86, stability_score_thresh=0.92,
            box_nms_thresh=0.7, crop_n_layers=0, min_mask_region_area=500,
        )
    return _sam2_gen


def get_clip():
    global _clip_model, _clip_pre, _clip_tok
    if _clip_model is None:
        arch_map = {"clip-b32": ("ViT-B-32", "openai"), "clip-l14": ("ViT-L-14", "openai")}
        arch, pretrained = arch_map[FEATURE_MODEL]
        print(f"[CLIP] Loading {arch} ...")
        _clip_model, _, _clip_pre = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
        _clip_model = _clip_model.to(DEVICE).eval()
        _clip_tok   = open_clip.get_tokenizer(arch)
    return _clip_model, _clip_pre, _clip_tok


# ── 3D pipeline ───────────────────────────────────────────────────────────────

def run_vggt(image_paths):
    global _vggt_model
    torch.cuda.empty_cache()
    model = get_vggt()
    images_tensor = load_and_preprocess_images(image_paths)
    images_np = (images_tensor.permute(0, 2, 3, 1).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    images_tensor = images_tensor.unsqueeze(0).to(DEVICE)
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
            outputs = model(images_tensor)
    except RuntimeError:
        _vggt_model = None
        torch.cuda.empty_cache()
        raise
    depth_key  = next((k for k in outputs if "depth" in k.lower()), None)
    points_key = next((k for k in outputs if "point" in k.lower()), None)
    depth  = outputs[depth_key][0].cpu().numpy()
    points = outputs[points_key][0].cpu().numpy()
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    return points, depth, images_np


def _embed_local(clip_model, preprocess, image_np, mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    crop = image_np[y1:y2+1, x1:x2+1].copy()
    crop[~mask[y1:y2+1, x1:x2+1]] = 128
    t = preprocess(Image.fromarray(crop)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        f = clip_model.encode_image(t)
        f = f / f.norm(dim=-1, keepdim=True)
    return f[0].cpu().float().numpy()


def label_masks(clip_model, preprocess, tokenizer, images_np, all_masks, all_queries):
    texts  = [f"a photo of a {q}" for q in all_queries]
    tokens = tokenizer(texts).to(DEVICE)
    with torch.no_grad():
        tf = clip_model.encode_text(tokens)
        tf = tf / tf.norm(dim=-1, keepdim=True)
    text_feats = tf.cpu().float().numpy()
    labeled = []
    for img, masks in zip(images_np, all_masks):
        H, W = img.shape[:2]
        total = H * W
        img_labeled = []
        for m in masks:
            if m["area"] / total > MAX_AREA_RATIO:
                continue
            emb = _embed_local(clip_model, preprocess, img, m["segmentation"])
            if emb is None:
                continue
            sims = text_feats @ emb
            best = int(np.argmax(sims))
            img_labeled.append({
                "segmentation": m["segmentation"],
                "label"       : all_queries[best],
                "score"       : float(sims[best]),
                "area"        : m["area"],
            })
        labeled.append(img_labeled)
    return labeled


def lift_to_3d(labeled_masks, points_3d, depth, depth_min=0.1, voxel_size=0.02):
    vox_votes  = defaultdict(lambda: defaultdict(float))
    vox_center = {}
    for i, masks in enumerate(labeled_masks):
        pts_i = points_3d[i]
        dep_i = depth[i]
        for m in masks:
            seg   = m["segmentation"]
            label = m["label"]
            iou   = float(m.get("score", 0.5))
            valid = seg & (dep_i > depth_min)
            if not valid.any():
                continue
            world_pts = pts_i[valid]
            depths_k  = dep_i[valid]
            vox_idx   = np.floor(world_pts / voxel_size).astype(np.int32)
            for k in range(len(world_pts)):
                key = (int(vox_idx[k,0]), int(vox_idx[k,1]), int(vox_idx[k,2]))
                w   = iou / (depths_k[k] + 1e-6)
                vox_votes[key][label] += w
                if key not in vox_center:
                    vox_center[key] = world_pts[k]
    label_points = defaultdict(list)
    for key, votes in vox_votes.items():
        label_points[max(votes, key=votes.__getitem__)].append(vox_center[key])
    return {k: np.array(v) for k, v in label_points.items()}


def compute_aabb(pts, outlier_pct=2.0):
    lo = np.percentile(pts, outlier_pct,     axis=0)
    hi = np.percentile(pts, 100-outlier_pct, axis=0)
    return {"min": lo.tolist(), "max": hi.tolist(),
            "center": ((lo+hi)/2).tolist(), "size": (hi-lo).tolist()}


def build_scene_graph(target, distractor, label_points):
    graph = {"objects": {}, "found": [], "missing": []}
    for obj in [target, distractor]:
        pts = label_points.get(obj)
        if pts is None or len(pts) < 5:
            graph["missing"].append(obj)
            continue
        graph["objects"][obj] = compute_aabb(pts)
        graph["found"].append(obj)
    return graph


def scene_graph_to_text(graph, target, distractor):
    lines = [f"3D Scene Graph (VGGT+SAM2+CLIP, last {VGGT_WINDOW} views):"]
    for obj, bbox in graph["objects"].items():
        c  = [round(x, 3) for x in bbox["center"]]
        s  = [round(x, 3) for x in bbox["size"]]
        mn = [round(x, 3) for x in bbox["min"]]
        mx = [round(x, 3) for x in bbox["max"]]
        lines.append(f"  {obj}: center={c}, size={s}, min={mn}, max={mx}")
    if graph["missing"]:
        lines.append(f"Not detected: {graph['missing']}")
    lines.append(
        f"Use the bounding box size and shape to distinguish '{target}' from '{distractor}'. "
        f"Objects with different sizes or aspect ratios in 3D are likely different categories."
    )
    return "\n".join(lines)


def build_3d_scene_graph(image_paths, target, distractor):
    all_queries = [target, distractor] + IGNORE_LABELS
    try:
        points_3d, depth, images_np = run_vggt(image_paths)
        gen       = get_sam2()
        all_masks = [gen.generate(img) for img in images_np]
        clip_m, clip_p, clip_t = get_clip()
        labeled      = label_masks(clip_m, clip_p, clip_t, images_np, all_masks, all_queries)
        label_points = lift_to_3d(labeled, points_3d, depth)
        graph        = build_scene_graph(target, distractor, label_points)
    except Exception as e:
        print(f"  [3D] pipeline error: {e}")
        graph = {"objects": {}, "found": [], "missing": [target, distractor]}
    return graph, scene_graph_to_text(graph, target, distractor)


# ── Helpers ────────────────────────────────────────────────────────────────────

def normalize_category(name: Any) -> str:
    return str(name or "").strip().lower().replace(" ", "_")


def get_provider_api_key(provider: str) -> Optional[str]:
    if provider == "openai":
        return os.environ.get("OPENAI_API_KEY", "")
    return os.environ.get("GEMINI_API_KEY") or ""


def build_client(provider: str) -> Any:
    api_key = get_provider_api_key(provider)
    if provider == "openai":
        return OpenAI(api_key=api_key)
    return genai.Client(api_key=api_key)


def save_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def parse_fenced_json(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL)
        if match:
            return match.group(1).strip()
    return text


def extract_gemini_text(response: Any) -> str:
    text = getattr(response, "text", None)
    if text:
        return text.strip()
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        parts = getattr(candidates[0].content, "parts", None) or []
        collected = [getattr(p, "text", None) for p in parts if getattr(p, "text", None)]
        if collected:
            return "".join(collected).strip()
    raise ValueError("Gemini response did not contain text output.")


# ── Camera ─────────────────────────────────────────────────────────────────────

def rotate_vec(v: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(quat_xyzw).apply(v)


def apply_action(pos, quat, action):
    pos = pos.copy(); quat = quat.copy()
    right   = rotate_vec(np.array([1.0, 0.0, 0.0]), quat)
    up      = rotate_vec(np.array([0.0, 0.0, 1.0]), quat)
    forward = np.cross(right, up)

    def flat(v):
        v = v.copy(); v[2] = 0.0
        n = np.linalg.norm(v)
        return v / n if n > 1e-9 else v

    if   action == "move_forward":  pos -= flat(forward) * MOVE_STEP
    elif action == "move_backward": pos += flat(forward) * MOVE_STEP
    elif action == "move_right":    pos += flat(right)   * MOVE_STEP
    elif action == "move_left":     pos -= flat(right)   * MOVE_STEP
    elif action == "move_up":       pos[2] += MOVE_STEP
    elif action == "move_down":     pos[2] = max(0.01, pos[2] - MOVE_STEP)
    elif action == "turn_left":
        quat = (Rotation.from_rotvec([0, 0,  np.radians(TURN_STEP)]) * Rotation.from_quat(quat)).as_quat()
    elif action == "turn_right":
        quat = (Rotation.from_rotvec([0, 0, -np.radians(TURN_STEP)]) * Rotation.from_quat(quat)).as_quat()
    elif action == "turn_up":
        axis = rotate_vec(np.array([1.0, 0.0, 0.0]), quat)
        quat = (Rotation.from_rotvec(axis *  np.radians(TURN_STEP)) * Rotation.from_quat(quat)).as_quat()
    elif action == "turn_down":
        axis = rotate_vec(np.array([1.0, 0.0, 0.0]), quat)
        quat = (Rotation.from_rotvec(axis * -np.radians(TURN_STEP)) * Rotation.from_quat(quat)).as_quat()
    return pos, quat


def set_camera(pos, quat):
    og.sim._viewer_camera.set_position_orientation(position=pos, orientation=quat)
    for _ in range(10):
        og.sim.render()


def capture_image(output_path):
    for _ in range(10):
        og.sim.render()
    rgb = og.sim._viewer_camera.get_obs()[0]["rgb"].cpu().numpy()[:, :, :3].astype(np.uint8)
    cv2.imwrite(output_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return output_path


def visibility_check(names):
    try:
        for _ in range(30):
            og.sim.step()
        raw = og.sim._viewer_camera._annotators["seg_instance"].get_data()
        visible_str = " ".join(raw["info"].get("idToLabels", {}).values())
        return {n: (n in visible_str) for n in names}
    except Exception:
        return {n: None for n in names}


# ── Scene setup ────────────────────────────────────────────────────────────────

def build_env_config(meta, robot):
    config_filename = os.path.join(og.example_config_path, f"{robot.lower()}_primitives.yaml")
    config = yaml.safe_load(open(config_filename))
    config["scene"]["scene_model"] = meta["scene"]
    config["scene"]["not_load_object_categories"] = ["ceilings", "carpet", "walls"]
    config["scene"]["load_room_instances"] = [meta["room"]]
    config["robots"][0]["name"] = "demo"
    target = meta["objects"]["target"]
    config["objects"] = [{
        "type": "DatasetObject", "name": "target_obj",
        "category": target.get("requested_category") or target["category"],
        "model": target["model"],
        "position": target["position"],
        "orientation": target["quaternion_xyzw"],
        "scale": target.get("scale", [1, 1, 1]),
    }]
    return config


# ── Prompt ─────────────────────────────────────────────────────────────────────

def build_action_schema(choices):
    return {
        "type": "object",
        "properties": {
            "action":        {"type": "string", "enum": list(CAMERA_ACTIONS)},
            "choice_letter": {"type": "string", "enum": [c["letter"] for c in choices]},
            "choice_text":   {"type": "string", "enum": [c["display"] for c in choices]},
            "reasoning":     {"type": "string"},
            "confidence":    {"type": "number"},
        },
        "required": ["action", "choice_letter", "choice_text", "reasoning", "confidence"],
        "additionalProperties": False,
    }


def build_system_prompt(choices, threshold, is_final_step):
    choice_lines = "\n".join(f"{c['letter']}. {c['display']}" for c in choices)
    return "\n".join([
        "You are an embodied visual recognition agent controlling a camera in a 3D indoor scene.",
        "TASK: Identify the category of the target object near the center of the initial view.",
        "This is a viewpoint-disambiguation task: actively explore different viewpoints of the same object.",
        "Keep tracking that same central object region across steps.",
        "",
        "You will receive up to 5 recent past views and then the CURRENT view (always last),",
        "followed by a 3D scene graph with bounding boxes for the target and distractor.",
        "Use the scene graph bbox size and shape to help distinguish the two categories.",
        "",
        "Output EXACTLY one valid JSON object and nothing else:",
        "{",
        '  "action": "<action_name>",',
        '  "choice_letter": "<A or B>",',
        '  "choice_text": "<selected option text>",',
        '  "reasoning": "<one short sentence>",',
        '  "confidence": <float 0.0-1.0>',
        "}",
        "",
        "Answer choices:",
        choice_lines,
        "",
        "Available camera actions:",
        "  move_forward, move_backward, move_left, move_right",
        "  move_up, move_down",
        "  turn_left, turn_right, turn_up, turn_down",
        "",
        "Rules:",
        "  - Output ONLY valid JSON, nothing else.",
        "  - Always include all five fields.",
        "  - Pick exactly one of A or B.",
        f"  - If confidence reaches or exceeds {threshold:.2f}, the episode may stop.",
        "  - Prefer small turns and lateral moves to inspect multiple sides of the object.",
        "  - Keep the target object in frame; if it leaves, recover it immediately.",
        "  - Use the 3D scene graph bounding boxes to help distinguish categories.",
        *([
            "  - You may say 'not sure' if genuinely uncertain. Continue exploring.",
        ] if not is_final_step else [
            "  - FINAL STEP. You MUST commit to one of A or B. Do NOT say 'not sure'.",
        ]),
    ])


# ── Multimodal message builder ─────────────────────────────────────────────────

def build_messages(current_image_path, history, step, scene_graph_text):
    openai_content = []
    gemini_parts   = []

    if history:
        summary = "Full action/answer history so far:\n" + "\n".join(
            f"Step {h['step']}: action={h.get('action','?')} pred={h.get('predicted_category','?')} "
            f"conf={float(h.get('confidence',0)):.2f} — {h.get('reasoning','')}"
            for h in history
        )
        openai_content.append({"type": "text", "text": summary})
        gemini_parts.append(summary)

    img_dir = str(Path(current_image_path).parent)
    for h in history[-IMAGE_HISTORY_LIMIT:]:
        past = os.path.join(img_dir, h["image"])
        if not os.path.exists(past):
            continue
        label = f"[Past view — step {h['step']}]"
        openai_content.append({"type": "text", "text": label})
        openai_content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + encode_image(past)}})
        gemini_parts.append(label)
        gemini_parts.append(genai_types.Part.from_bytes(data=Path(past).read_bytes(), mime_type="image/png"))

    label = f"[CURRENT VIEW — step {step}]"
    openai_content.append({"type": "text", "text": label})
    openai_content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + encode_image(current_image_path)}})
    gemini_parts.append(label)
    gemini_parts.append(genai_types.Part.from_bytes(data=Path(current_image_path).read_bytes(), mime_type="image/png"))

    # append scene graph after current image
    openai_content.append({"type": "text", "text": scene_graph_text})
    gemini_parts.append(scene_graph_text)

    return openai_content, gemini_parts


# ── Model query ────────────────────────────────────────────────────────────────

def parse_result(parsed, choices, target_category):
    by_letter = {c["letter"].upper(): c for c in choices}
    letter = str(parsed.get("choice_letter", "")).strip().upper()
    text   = normalize_category(parsed.get("choice_text", ""))
    predicted = None
    if letter in by_letter:
        predicted = by_letter[letter]["category"]
    elif text:
        for c in choices:
            if text == normalize_category(c["display"]) or text == c["category"]:
                predicted = c["category"]
                break
    parsed["predicted_category"] = predicted
    parsed["correct"] = (
        None if (predicted is None or predicted == "not_sure")
        else predicted == target_category
    )
    try:
        parsed["confidence"] = float(max(0.0, min(1.0, float(parsed.get("confidence", 0.0)))))
    except Exception:
        parsed["confidence"] = 0.0
    if str(parsed.get("action", "")) not in CAMERA_ACTIONS:
        parsed["invalid_action"] = parsed.get("action")
        parsed["action"] = "move_forward"
    return parsed


def query_openai(client, model, current_image_path, history, choices, target_category,
                 step, threshold, is_final_step, scene_graph_text):
    system = build_system_prompt(choices, threshold, is_final_step)
    openai_content, _ = build_messages(current_image_path, history, step, scene_graph_text)
    final_note = " FINAL step: commit to A or B." if is_final_step else ""
    openai_content.append({"type": "text", "text": f"Step {step}. Choose your action and answer.{final_note}"})
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": openai_content}],
        max_completion_tokens=12000,
    )
    raw = parse_fenced_json(response.choices[0].message.content.strip())
    print(f"  [llm raw] {raw}", flush=True)
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list) and parsed: parsed = parsed[0]
        if not isinstance(parsed, dict): parsed = {"raw_response": raw}
    except json.JSONDecodeError:
        parsed = {"raw_response": raw}
    parsed["raw_response"] = raw
    return parse_result(parsed, choices, target_category)


def query_gemini(client, model, current_image_path, history, choices, target_category,
                 step, threshold, is_final_step, scene_graph_text):
    system = build_system_prompt(choices, threshold, is_final_step)
    _, gemini_parts = build_messages(current_image_path, history, step, scene_graph_text)
    final_note = " FINAL step: commit to A or B." if is_final_step else ""
    gemini_parts.append(f"Step {step}. Choose your action and answer.{final_note}")
    choices_for_step = [c for c in choices if c["category"] != "not_sure"] if is_final_step else choices
    response = client.models.generate_content(
        model=model,
        contents=gemini_parts,
        config={
            "system_instruction": system,
            "response_mime_type": "application/json",
            "response_json_schema": build_action_schema(choices_for_step),
            "max_output_tokens": 20000,
        },
    )
    raw = extract_gemini_text(response)
    print(f"  [llm raw] {raw}", flush=True)
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list) and parsed: parsed = parsed[0]
        if not isinstance(parsed, dict): parsed = {"raw_response": raw}
    except json.JSONDecodeError:
        parsed = {"raw_response": raw}
    parsed["raw_response"] = raw
    return parse_result(parsed, choices, target_category)


def query_with_retries(provider, client, model, current_image_path, history, choices,
                       target_category, step, threshold, max_retries, retry_sleep_sec,
                       is_final_step, scene_graph_text):
    last = None
    for attempt in range(max_retries + 1):
        if provider == "gemini":
            parsed = query_gemini(client, model, current_image_path, history, choices,
                                  target_category, step, threshold, is_final_step, scene_graph_text)
        else:
            parsed = query_openai(client, model, current_image_path, history, choices,
                                  target_category, step, threshold, is_final_step, scene_graph_text)
        parsed["attempt_count"] = attempt + 1
        if parsed.get("predicted_category") is not None and parsed.get("action") in CAMERA_ACTIONS:
            return parsed
        parsed["retry_reason"] = "invalid_or_unmappable_output"
        last = parsed
        if attempt < max_retries:
            time.sleep(retry_sleep_sec)
    if last is None:
        last = {"raw_response": None, "predicted_category": None, "correct": None,
                "action": "move_forward", "confidence": 0.0, "attempt_count": max_retries + 1}
    last["retry_exhausted"] = True
    return last


def resolve_final_prediction(history):
    for entry in reversed(history):
        pred = entry.get("predicted_category")
        if pred and pred != "not_sure":
            return pred, entry["step"], "most_recent_valid_prediction"
    return None, None, "no_valid_prediction"


# ── Main processing ────────────────────────────────────────────────────────────

def process_entry(entry, args, client):
    key      = entry["key"]
    scene    = entry["scene"]
    room_run = entry["room_run"]
    target_category  = entry["target_category"]
    distractor       = entry["distractor_category"]
    base_choices     = entry["choices"]

    target_display     = target_category.replace("_", " ")
    distractor_display = distractor.replace("_", " ")

    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    not_sure_letter = letters[len(base_choices)]
    choices_with_ns = base_choices + [{"letter": not_sure_letter, "category": "not_sure", "display": "not sure"}]

    run_dir   = Path(args.renders_root) / scene / room_run
    meta_path = run_dir / "metadata.json"
    if not meta_path.exists():
        return {"status": "missing_metadata", "key": key}

    with open(meta_path) as f:
        meta = json.load(f)

    init_view_name = entry.get("init_view_name")
    if not init_view_name or init_view_name not in meta["views"]:
        return {"status": "missing_init_view", "key": key}
    init_view = meta["views"][init_view_name]
    pos  = np.array(init_view["position"],        dtype=float)
    quat = np.array(init_view["quaternion_xyzw"], dtype=float)

    out_dir     = Path(args.results_root) / scene / room_run
    result_path = out_dir / args.result_filename
    log_path    = out_dir / args.log_filename
    frames_dir  = Path(args.output_root) / scene / room_run

    if args.skip_existing and result_path.exists():
        print(f"  [skip] {key}", flush=True)
        return {"status": "skipped_existing"}

    os.makedirs(frames_dir, exist_ok=True)

    env = None
    history      = []
    final_answer = None
    captured_images = []

    try:
        config = build_env_config(meta, args.robot)
        env = og.Environment(configs=config)
        for modality in ["seg_semantic", "seg_instance", "seg_instance_id"]:
            og.sim._viewer_camera.add_modality(modality)
        for _ in range(60):
            og.sim.step()
        set_camera(pos, quat)

        for step in range(1, args.max_steps + 1):
            img_path = str(frames_dir / f"step_{step:03d}.png")
            capture_image(img_path)
            captured_images.append(img_path)
            live_vis = visibility_check(("target_obj",))
            is_final_step = (step == args.max_steps)

            # VGGT scene graph from last VGGT_WINDOW images
            recent = captured_images[-VGGT_WINDOW:]
            print(f"\n[Step {step}/{args.max_steps}]  rebuilding 3D from {len(recent)} image(s) ...")
            try:
                graph, graph_text = build_3d_scene_graph(recent, target_display, distractor_display)
            except Exception as e:
                print(f"  [3D] error: {e}")
                graph      = {"objects": {}, "found": [], "missing": [target_display, distractor_display]}
                graph_text = scene_graph_to_text(graph, target_display, distractor_display)

            print(f"  [graph] found={graph['found']} missing={graph['missing']}")

            result = query_with_retries(
                provider=args.provider, client=client, model=args.model,
                current_image_path=img_path, history=history,
                choices=choices_with_ns if not is_final_step else base_choices,
                target_category=target_category,
                step=step, threshold=args.threshold,
                max_retries=args.max_retries, retry_sleep_sec=args.retry_sleep_sec,
                is_final_step=is_final_step, scene_graph_text=graph_text,
            )

            action     = result.get("action", "move_forward")
            confidence = float(result.get("confidence", 0.0))
            predicted  = result.get("predicted_category")

            history.append({
                "step": step, "action": action,
                "choice_letter":      result.get("choice_letter"),
                "choice_text":        result.get("choice_text"),
                "predicted_category": predicted,
                "confidence":         confidence,
                "reasoning":          result.get("reasoning", ""),
                "correct":            result.get("correct"),
                "image":              os.path.basename(img_path),
                "camera":             {"position": pos.tolist(), "quaternion_xyzw": quat.tolist()},
                "live_visibility":    live_vis,
                "raw_response":       result.get("raw_response"),
                "attempt_count":      result.get("attempt_count"),
                "retry_exhausted":    bool(result.get("retry_exhausted", False)),
                "invalid_action":     result.get("invalid_action"),
                "scene_graph":        graph,
            })

            print(
                f"  [step {step:03d}] action={action!r} pred={predicted!r} "
                f"conf={confidence:.2f} correct={result.get('correct')} — {result.get('reasoning','')}",
                flush=True,
            )

            if confidence >= args.threshold or is_final_step:
                final_pred, source_step, answer_source = resolve_final_prediction(history)
                final_answer = {
                    "predicted_category":  final_pred,
                    "target_category":     target_category,
                    "distractor_category": distractor,
                    "correct":    final_pred == target_category if final_pred else None,
                    "confidence": confidence,
                    "reasoning":  history[source_step-1].get("reasoning", "") if source_step else "",
                    "choice_letter": history[-1].get("choice_letter"),
                    "choice_text":   history[-1].get("choice_text"),
                    "steps":         step,
                    "answer_source": answer_source,
                    "stopped_by": (
                        f"confidence {confidence:.2f} >= {args.threshold:.2f}"
                        if confidence >= args.threshold else "max_steps_reached"
                    ),
                }
                print(f"\n{'='*60}\n  FINAL: pred={final_pred!r} target={target_category!r} "
                      f"correct={final_answer['correct']} steps={step}\n{'='*60}", flush=True)
                break

            pos, quat = apply_action(pos, quat, action)
            set_camera(pos, quat)
            if args.step_sleep_sec > 0:
                time.sleep(args.step_sleep_sec)

        save_json(str(log_path), {
            "key": key, "scene": scene, "room_run": room_run,
            "target_category": target_category, "distractor_category": distractor,
            "choices": base_choices, "init_view": init_view_name,
            "threshold": args.threshold, "max_steps": args.max_steps,
            "history": history, "final_answer": final_answer,
        })

        result_payload = {
            "key": key, "scene": scene, "room_run": room_run,
            "target_category": target_category, "distractor_category": distractor,
            "choices": base_choices, "provider": args.provider, "model": args.model,
            "predicted_category": final_answer.get("predicted_category") if final_answer else None,
            "correct":            final_answer.get("correct")            if final_answer else None,
            "confidence":         final_answer.get("confidence")         if final_answer else None,
            "reasoning":          final_answer.get("reasoning")          if final_answer else None,
            "choice_letter":      final_answer.get("choice_letter")      if final_answer else None,
            "steps":              final_answer.get("steps")              if final_answer else None,
            "stopped_by":         final_answer.get("stopped_by")         if final_answer else None,
            "log": str(log_path), "frames_dir": str(frames_dir),
        }
        save_json(str(result_path), result_payload)
        return {"status": "queried", "key": key, "correct": result_payload.get("correct")}

    finally:
        if env is not None:
            og.shutdown()


# ── CLI ────────────────────────────────────────────────────────────────────────

def build_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset_file",     type=str,   default=DEFAULT_SUBSET_FILE)
    parser.add_argument("--subset_idx",      type=int,   default=None)
    parser.add_argument("--renders_root",    type=str,   default=DEFAULT_RENDERS_ROOT)
    parser.add_argument("--results_root",    type=str,   default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--output_root",     type=str,   default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--result_filename", type=str,   default=DEFAULT_RESULT_FILE)
    parser.add_argument("--log_filename",    type=str,   default=DEFAULT_LOG_FILE)
    parser.add_argument("--robot",           type=str,   default="R1")
    parser.add_argument("--provider",        type=str,   default="gemini", choices=["openai", "gemini"])
    parser.add_argument("--model",           type=str,   default=None)
    parser.add_argument("--max_steps",       type=int,   default=MAX_STEPS)
    parser.add_argument("--threshold",       type=float, default=CONFIDENCE_THRESHOLD)
    parser.add_argument("--max_retries",     type=int,   default=4)
    parser.add_argument("--retry_sleep_sec", type=float, default=1.0)
    parser.add_argument("--step_sleep_sec",  type=float, default=0.05)
    parser.add_argument("--skip_existing",   action="store_true")
    return parser


def main():
    args = build_arg_parser().parse_args()
    if args.model is None:
        args.model = DEFAULT_GEMINI_MODEL if args.provider == "gemini" else DEFAULT_OPENAI_MODEL

    with open(args.subset_file) as f:
        subset = json.load(f)
    print(f"Loaded {len(subset)} entries from {args.subset_file}")

    entries   = [subset[args.subset_idx]] if args.subset_idx is not None else subset
    start_idx = args.subset_idx if args.subset_idx is not None else 0

    client = build_client(args.provider)
    total = correct_count = 0

    for i, entry in enumerate(entries):
        idx = start_idx + i
        print(f"\n[{idx+1}/{len(subset)}] {entry['key']}  "
              f"target={entry['target_category']}  distractor={entry['distractor_category']}", flush=True)
        try:
            outcome = process_entry(entry, args, client)
            correct = outcome.get("correct")
            if correct is not None:
                total += 1
                correct_count += int(bool(correct))
                print(f"  running accuracy: {correct_count}/{total} = {correct_count/total*100:.1f}%", flush=True)
        except Exception as e:
            print(f"  [error] {e}", flush=True)
            try:
                og.shutdown()
            except Exception:
                pass

    if total:
        print(f"\nAll done. Final accuracy: {correct_count}/{total} = {correct_count/total*100:.1f}%")
    else:
        print("\nAll done. No scoreable results.")


if __name__ == "__main__":
    main()