
import os
import re
import sys
import ast
import glob
import json
import math
import time
import base64
import shutil
import argparse
import tempfile
import subprocess
from pathlib import Path

import numpy as np
import cv2
from scipy.spatial.transform import Rotation

# ══════════════════════════════════════════════════════════════════════════════
# 1. CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
HERE = Path(__file__).resolve().parent                  # where this script + the Blender harness live
ROOT = Path(os.environ.get("BEHAVIOR_1K_ROOT", Path.home() / "BEHAVIOR" / "BEHAVIOR-1K"))   # data + outputs

# experiment
CATEGORIES = {"size": ("size_subset_167.json", "renders_size", "size", None)}   # gt per entry
VIEWS_FILE           = ROOT / "both_visible_views.json"
RESULTS_DIR          = ROOT / "results_size_final_gpt_astra_blender3d"
FRAMES_ROOT          = ROOT / "active_output_size_final_gpt_astra_blender3d"
RESULT_FILE          = "gpt3d_size_answer.json"
MAX_STEPS            = 30
CONFIDENCE_THRESHOLD = 0.8
ROBOT                = "R1"
MOVE_STEP            = 0.5          # m
TURN_STEP            = 15.0         # deg
SETTLE_STEPS         = 50           # physics steps after loading (as in the VGGT size explorer)
ROBOT_EYE_SIZE       = 512          # robot eye camera resolution (match batch_size.py)
MAX_NAV_ATTEMPTS     = 50           # pick-up: robot placement attempts
AG_JOINT_PRIM        = None         # pick-up: handle of the grasp joint

# model (codex exec on a ChatGPT login)
MODEL            = "gpt-6-astra"
RECON_EFFORT     = "high"
DECISION_EFFORT  = "medium"
CALL_TIMEOUT     = 900              # s per codex exec
CALL_ATTEMPTS    = 2
API_ENV_VARS     = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "CODEX_API_KEY", "OPENAI_ORG_ID", "OPENAI_ORGANIZATION")
CODEX_DISABLED   = ("shell_tool", "unified_exec", "apps", "plugins", "skill_search", "browser_use",
                    "computer_use", "view_image", "image_generation", "sleep_tool",
                    "unbounded_connection_retries")
TRANSPORT        = "api"            # "api" (OpenAI API key) or "codex" (codex exec on a ChatGPT login)
API_KEY_FILE     = Path.home() / ".secrets" / "openai_api_key"
API_BASE_URL     = "https://api.openai.com/v1"
JSON_TRAILER     = "Answer from the message and images only. Reply with exactly one JSON object and nothing else."

# reconstruction
RECON_ROUNDS     = 2                # write + 1 render-inspect-fix round
RECON_MAX_IMAGES = 8                # image 1 + 7 most recent
RENDER_SIZE      = (640, 360)
BLENDER_TIMEOUT  = 240              # s per script execution
HARNESS          = str(HERE / "blender_recon_harness.py")

FATAL_EXIT_CODE  = 3                # login / binary problem -> stop the batch
og = None                           # omnigibson, imported only inside an entry process

# ══════════════════════════════════════════════════════════════════════════════
# 2. SIMULATOR: camera + actions
# ══════════════════════════════════════════════════════════════════════════════
def rotate_vec(v, quat_xyzw):
    return Rotation.from_quat(quat_xyzw).apply(v)

def apply_action(pos, quat, action):
    pos, quat = pos.copy(), quat.copy()
    right = rotate_vec(np.array([1.0, 0.0, 0.0]), quat)
    up = np.array([0.0, 0.0, 1.0])
    forward = np.cross(right, up)

    def flat(v):
        v = v.copy(); v[2] = 0.0
        n = np.linalg.norm(v)
        return v / n if n > 1e-9 else v

    if action == "move_forward":    pos -= flat(forward) * MOVE_STEP
    elif action == "move_backward": pos += flat(forward) * MOVE_STEP
    elif action == "move_right":    pos += flat(right) * MOVE_STEP
    elif action == "move_left":     pos -= flat(right) * MOVE_STEP
    elif action == "move_up":       pos[2] += MOVE_STEP
    elif action == "move_down":     pos[2] = max(0.01, pos[2] - MOVE_STEP)
    elif action in ("turn_left", "turn_right"):
        sign = 1 if action == "turn_left" else -1
        quat = (Rotation.from_rotvec([0, 0, sign * np.radians(TURN_STEP)]) * Rotation.from_quat(quat)).as_quat()
    elif action in ("turn_up", "turn_down"):
        sign = 1 if action == "turn_up" else -1
        axis = rotate_vec(np.array([1.0, 0.0, 0.0]), quat)
        quat = (Rotation.from_rotvec(axis * sign * np.radians(TURN_STEP)) * Rotation.from_quat(quat)).as_quat()
    return pos, quat

def set_camera(pos, quat):
    og.sim._viewer_camera.set_position_orientation(position=pos, orientation=quat)
    for _ in range(10): og.sim.render()

def capture_image(path):
    for _ in range(10): og.sim.render()
    rgb = og.sim._viewer_camera.get_obs()[0]["rgb"].cpu().numpy()[:, :, :3].astype(np.uint8)
    cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return path

def load_scene(scene_name, room_name, objects_meta, robot):
    """As in the vanilla size explorer: the 4 objects (scene-native ones skipped), 512x512 robot eye camera,
    50 settle steps, segmentation modalities on the viewer camera (+50 steps)."""
    import yaml
    config = yaml.safe_load(open(os.path.join(og.example_config_path, f"{robot.lower()}_primitives.yaml")))
    config["scene"]["scene_model"] = scene_name
    config["scene"]["not_load_object_categories"] = ["ceilings", "carpet", "walls"]
    config["scene"]["load_room_instances"] = [room_name]
    config["objects"] = []
    for name, m in objects_meta.items():
        if m.get("model") == "scene_native":
            continue
        cfg = {"type": "DatasetObject", "name": name, "category": m["category"], "model": m["model"],
               "position": m["position"], "orientation": m["quaternion_xyzw"]}
        s = m.get("scale", 1.0)
        if isinstance(s, (int, float)) and s != 1.0:
            cfg["scale"] = [s, s, s]
        elif isinstance(s, list):
            cfg["scale"] = s
        config["objects"].append(cfg)
    vs = config["robots"][0]["sensor_config"]["VisionSensor"]["sensor_kwargs"]
    vs["image_height"] = vs["image_width"] = ROBOT_EYE_SIZE
    env = og.Environment(configs=config)
    for _ in range(SETTLE_STEPS): og.sim.step()
    # segmentation modalities for the pick-up visibility check
    for modality in ["seg_semantic", "seg_instance", "seg_instance_id"]:
        og.sim._viewer_camera.add_modality(modality)
    for _ in range(50): og.sim.step()
    return env

# ══════════════════════════════════════════════════════════════════════════════
# 2b. ROBOT PICK-UP (as in active_explorer_gemini_size.py / active_explorer_vggt_size.py)
# ══════════════════════════════════════════════════════════════════════════════
def check_exist_in_frame(obj_names):
    """
    Check whether each object name appears in the seg_instance labels of the
    current viewer-camera frame (already rendered — no extra stepping needed).
    Returns dict {name: bool}.
    """
    raw_obs      = og.sim._viewer_camera._annotators["seg_instance"].get_data()
    id_to_labels = raw_obs["info"]["idToLabels"]
    visible_str  = " ".join(id_to_labels.values())
    result = {name: (name in visible_str) for name in obj_names}
    print(f"  [exist_check] {result}")
    return result

def mock_navigate(robot, obj, floor_obj, max_attempts=MAX_NAV_ATTEMPTS):
    from omnigibson.utils.transform_utils import quat2euler
    from omnigibson.utils.object_state_utils import sample_kinematics
    obj_pos, _ = obj.get_position_orientation()
    for attempt in range(max_attempts):
        if sample_kinematics("onTop", robot, floor_obj):
            robot_pos, robot_ori = robot.get_position_orientation()
            og.sim.step()
            distance = float(np.linalg.norm(
                np.array(robot_pos[:2]) - np.array(obj_pos[:2])))
            if distance < 2.0:
                direction     = np.array(obj_pos[:2]) - np.array(robot_pos[:2])
                desired_angle = np.arctan2(direction[1], direction[0])
                euler         = quat2euler(robot_ori)
                current_angle = float(euler[2])
                angle_diff    = abs(np.arctan2(
                    np.sin(desired_angle - current_angle),
                    np.cos(desired_angle - current_angle)))
                if angle_diff < np.pi / 2:
                    print(f"  [nav] reached {obj.name} after {attempt+1} attempts  "
                          f"dist={distance:.2f}m")
                    robot.reset()
                    for _ in range(100):
                        og.sim.step()
                    return True
    print(f"  [nav] FAILED to reach {obj.name}")
    return False

def mock_grasp(robot, obj):
    global AG_JOINT_PRIM
    from omnigibson.utils.usd_utils import create_joint
    grasp_point      = robot.get_eef_position(robot.default_arm)
    obj_pos, obj_ori = obj.get_position_orientation()
    distance = float(np.linalg.norm(
        np.array(grasp_point[:2]) - np.array(obj_pos[:2])))
    if distance > 2.0:
        print(f"  [grasp] FAILED: {obj.name} is {distance:.2f}m away")
        return False, None, None
    obj.visual_only = True
    obj.set_position_orientation(grasp_point, [0.0, 0.0, 0.0, 1.0])
    obj.keep_still()
    og.sim.step()
    joint_prim_path = f"{robot.eef_links[robot.default_arm].prim_path}/ag_constraint"
    AG_JOINT_PRIM = create_joint(
        prim_path=joint_prim_path,
        joint_type="FixedJoint",
        body0=robot.eef_links[robot.default_arm].prim_path,
        body1=obj.root_link.prim_path,
        enabled=True,
        exclude_from_articulation=True,
    )
    for _ in range(100):
        og.sim.step()
    return True, obj_pos, obj_ori

def mock_put_down(robot, obj, obj_pos, obj_ori):
    global AG_JOINT_PRIM
    from omnigibson.utils.usd_utils import delete_or_deactivate_prim
    delete_or_deactivate_prim(str(AG_JOINT_PRIM.GetPrimPath()))
    AG_JOINT_PRIM = None
    obj.set_position_orientation(obj_pos, obj_ori)
    obj.visual_only = False
    obj.keep_still()
    for _ in range(100):
        og.sim.step()
    return True

def capture_robot_eye(robot, run_dir, label):
    """Capture one image from the robot's eye camera."""
    eye_camera = ""
    for key in robot._sensors:
        if "eyes:Camera:0" in key:
            eye_camera = key
            break
    if not eye_camera:
        print("  [robot_eye] No eye camera found")
        return None
    image = robot._sensors[eye_camera].get_obs()[0]["rgb"].cpu().numpy()[:, :, :3].astype(np.uint8)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    fname = os.path.join(run_dir, f"robot_eye_{label}.png")
    cv2.imwrite(fname, image)
    print(f"  [robot_eye] Saved -> {fname}")
    return fname

def offset_robot_eye(robot):
    """Robot eye camera offset (match batch_size.py, as in the vanilla explorer)."""
    for key in robot._sensors:
        if "eyes:Camera:0" in key:
            position    = robot._sensors[key].get_position()
            position[2] -= 0.3
            position[0] += 0.05
            position[1] += 0.2
            robot._sensors[key].set_position(position)
            for _ in range(100):
                og.sim.step()

def do_pick_up(action, robot, floor_obj, handles, ref1_label, step, img_out_dir):
    """Vanilla pick-up step. Returns (action, is_pickup, robot_eye_path, info)."""
    pick_ref   = "ref1" if action == f"pick_up_obj_near_{ref1_label}" else "ref2"
    target_obj = handles["task_obj1"] if pick_ref == "ref1" else handles["task_obj2"]
    name_task  = handles["name_task1"] if pick_ref == "ref1" else handles["name_task2"]
    name_ref   = handles["name_ref1"] if pick_ref == "ref1" else handles["name_ref2"]

    # Validity: BOTH the target task object AND its paired ref must be visible
    vis = check_exist_in_frame([name_task, name_ref])
    task_visible = vis.get(name_task, False)
    ref_visible  = vis.get(name_ref,  False)
    info = {"requested": action, "task_visible": task_visible, "ref_visible": ref_visible}
    if not (task_visible and ref_visible):
        print(f"  [pick_up] INVALID — need both '{name_task}' and '{name_ref}' "
              f"visible (got task={task_visible}, ref={ref_visible}). "
              f"Converting to move_forward.")
        return "move_forward", False, None, {**info, "valid": False}

    print(f"  [pick_up] Valid — both '{name_task}' and '{name_ref}' visible.")
    robot_eye_path = None
    nav_ok = grasp_ok = False
    if robot is not None and floor_obj is not None:
        # Save robot pose before navigating so we can restore it after
        robot_pos_before, robot_ori_before = robot.get_position_orientation()
        nav_ok = mock_navigate(robot, target_obj, floor_obj)
        if nav_ok:
            grasp_ok, saved_obj_pos, saved_obj_ori = mock_grasp(robot, target_obj)
            if grasp_ok:
                # Capture ONE robot-eye view while holding the object
                robot_eye_path = capture_robot_eye(robot, str(img_out_dir), f"step_{step:03d}_{target_obj.name}")
                # Put object back to original position
                mock_put_down(robot, target_obj, saved_obj_pos, saved_obj_ori)
        # Teleport robot back to where it was before the pick_up
        robot.set_position_orientation(robot_pos_before, robot_ori_before)
        robot.keep_still()
        for _ in range(30):
            og.sim.step()
        print(f"  [pick_up] robot restored to pre-pickup pose. robot_eye={robot_eye_path}")
    return action, True, robot_eye_path, {**info, "valid": True, "navigated": bool(nav_ok),
                                          "grasped": bool(grasp_ok), "robot_eye_path": robot_eye_path}

# ══════════════════════════════════════════════════════════════════════════════
# 3. MODEL ACCESS: OpenAI API key (default) or one fresh `codex exec` per call on a ChatGPT login
# ══════════════════════════════════════════════════════════════════════════════
def find_codex(explicit=None):
    cands = [explicit, os.environ.get("CODEX_BIN"), shutil.which("codex")]
    cands += sorted(glob.glob(os.path.expanduser("~/.codex/packages/app-server-daemon/releases/*/bin/codex")),
                    reverse=True)
    for c in cands:
        if not c:
            continue
        try:
            r = subprocess.run([c, "--version"], capture_output=True, text=True, timeout=30)
            if r.returncode == 0:
                return c, r.stdout.strip()
        except Exception:
            pass
    print("ERROR: no working codex binary found (set --codex_bin or CODEX_BIN)", flush=True)
    sys.exit(FATAL_EXIT_CODE)

def subscription_env(codex_home):
    env = dict(os.environ)
    env["CODEX_HOME"] = codex_home
    for name in API_ENV_VARS:
        env.pop(name, None)
    return env

def check_login(codex_bin, env):
    r = subprocess.run([codex_bin, "login", "status"], env=env, capture_output=True, text=True, timeout=30)
    if r.returncode or "ChatGPT" not in (r.stdout + r.stderr):
        print(f"ERROR: codex is not logged in with ChatGPT for CODEX_HOME={env['CODEX_HOME']}.\n"
              f"Run:  CODEX_HOME={env['CODEX_HOME']} {codex_bin} login --device-auth", flush=True)
        sys.exit(FATAL_EXIT_CODE)

def image_part(path):
    with open(path, "rb") as f:
        return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(f.read()).decode()}}

def build_codex_call(messages, work, codex_bin, model, effort):
    """Chat messages -> (prompt, image paths, argv, last-message file). Each image leaves an
    '[Image k attached]' marker at its position; images are attached with -i in the same order."""
    blocks, images = [], []
    for m in messages:
        parts = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
        lines = []
        for p in parts:
            if p.get("type") == "image_url":
                head, b64 = p["image_url"]["url"].split(",", 1)
                path = os.path.join(work, f"{len(images):03d}.{'png' if 'png' in head else 'jpg'}")
                with open(path, "wb") as f:
                    f.write(base64.b64decode(b64))
                images.append(path)
                lines.append(f"[Image {len(images)} attached]")
            else:
                lines.append(p["text"])
        blocks.append(f"[{m['role'].upper()}]\n" + "\n".join(lines))
    prompt = "\n\n".join(blocks) + (
        f"\n\n[{len(images)} images are attached in the order given; Image k is the k-th attachment.] "
        "Answer from the message and images only; do not use tools, commands, files, web search, "
        "or other agents. Reply with exactly one JSON object and nothing else.")
    ws = os.path.join(work, "ws")
    os.makedirs(ws, exist_ok=True)
    last = os.path.join(work, "last_message.txt")
    cmd = [codex_bin, "exec", "-m", model, "--ignore-user-config", "--ignore-rules", "--ephemeral",
           "--skip-git-repo-check", "-s", "read-only", "-C", ws, "--json", "-o", last,
           "-c", 'model_provider="openai"', "-c", 'forced_login_method="chatgpt"', "-c", 'web_search="disabled"']
    for feature in CODEX_DISABLED:
        cmd += ["--disable", feature]
    if effort:
        cmd += ["-c", f'model_reasoning_effort="{effort}"']
    for path in images:
        cmd += ["-i", path]
    return prompt, images, cmd + ["-"], last

def chat_codex(messages, codex):
    """One fresh codex exec session -> (reply text, {usage, commands, seconds, images})."""
    err = None
    for attempt in range(1, CALL_ATTEMPTS + 1):
        work = tempfile.mkdtemp(prefix="codex_call_")
        try:
            prompt, images, cmd, last = build_codex_call(messages, work, codex["bin"], codex["model"], codex["effort"])
            t0 = time.time()
            proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                                  timeout=CALL_TIMEOUT, env=codex["env"])
            secs = round(time.time() - t0, 1)
            events = []
            for line in proc.stdout.splitlines():
                if line.strip().startswith("{"):
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
            usage, commands = {}, []
            for e in events:
                item = e.get("item") or {}
                if item.get("type") not in (None, "agent_message", "reasoning", "error"):
                    commands.append({k: item.get(k) for k in ("type", "command", "status")})
                if e.get("type") == "turn.completed":
                    u = e.get("usage") or {}
                    usage = {"in": u.get("input_tokens"), "out": u.get("output_tokens"),
                             "reasoning": u.get("reasoning_output_tokens"), "cached_in": u.get("cached_input_tokens")}
            text = open(last).read().strip() if os.path.exists(last) else ""
            if text.startswith("```"):
                text = text.strip("`").split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            if proc.returncode == 0 and text:
                return text, {"usage": usage, "commands": commands, "seconds": secs, "images": len(images)}
            failures = [e for e in events if e.get("type") in ("error", "turn.failed")]
            err = f"codex exec failed (exit {proc.returncode}): {str(failures)[-400:]} {proc.stderr[-300:]}"
            if any(w in err.lower() for w in ("login", "unauthorized", "401")):
                print(f"ERROR: {err}", flush=True)
                sys.exit(FATAL_EXIT_CODE)
        except subprocess.TimeoutExpired:
            err = f"codex exec timed out after {CALL_TIMEOUT}s"
        finally:
            shutil.rmtree(work, ignore_errors=True)
        print(f"  [codex attempt {attempt}/{CALL_ATTEMPTS}] {err}", flush=True)
        time.sleep(5)
    raise RuntimeError(err)

def api_client(key_file):
    """OpenAI client from the key file (preferred) or $OPENAI_API_KEY; always the official endpoint."""
    from openai import OpenAI
    p = Path(os.path.expanduser(key_file))
    key = (p.read_text().strip() if p.exists() else "") or os.environ.get("OPENAI_API_KEY", "")
    if not key:
        print(f"ERROR: no OpenAI API key (put it in {p}, chmod 600, or set OPENAI_API_KEY)", flush=True)
        sys.exit(FATAL_EXIT_CODE)
    return OpenAI(api_key=key, base_url=API_BASE_URL, timeout=CALL_TIMEOUT, max_retries=2)

def check_api(client):
    """Fail fast (exit 3) on a bad key, a missing model or an account without credits."""
    import openai
    try:
        client.models.retrieve(MODEL)
        client.responses.create(model=MODEL, input="Reply with: ok", reasoning={"effort": "low"}, max_output_tokens=256)
    except (openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError) as e:
        print(f"ERROR: OpenAI API key / model {MODEL} not usable: {str(e)[:300]}", flush=True)
        sys.exit(FATAL_EXIT_CODE)
    except openai.RateLimitError as e:
        if "insufficient_quota" in str(e) or "credit" in str(e):
            print(f"ERROR: the OpenAI API account has no credits: {str(e)[:300]}", flush=True)
            sys.exit(FATAL_EXIT_CODE)
    except openai.APIError as e:
        print(f"  [api] startup check: {type(e).__name__}: {str(e)[:200]} (continuing)", flush=True)

def chat_api(messages, cfg):
    """One independent Responses API request -> (reply text, {usage, commands, seconds, images}).
    Same chat messages as the codex path; images are sent inline in the order given."""
    import openai
    inp = []
    for m in messages:
        parts = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
        content = [{"type": "input_image", "image_url": p["image_url"]["url"], "detail": "high"}
                   if p.get("type") == "image_url" else {"type": "input_text", "text": p["text"]} for p in parts]
        inp.append({"role": m["role"], "content": content})
    inp[-1]["content"].append({"type": "input_text", "text": JSON_TRAILER})
    n_images = sum(1 for m in inp for p in m["content"] if p["type"] == "input_image")
    err = None
    for attempt in range(1, CALL_ATTEMPTS + 1):
        t0 = time.time()
        try:
            r = cfg["client"].responses.create(model=cfg["model"], input=inp, reasoning={"effort": cfg["effort"]})
            text = (r.output_text or "").strip()
            if text.startswith("```"):
                text = text.strip("`").split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            u = r.usage
            usage = {"in": getattr(u, "input_tokens", None), "out": getattr(u, "output_tokens", None),
                     "reasoning": getattr(getattr(u, "output_tokens_details", None), "reasoning_tokens", None),
                     "cached_in": getattr(getattr(u, "input_tokens_details", None), "cached_tokens", None)}
            if text:
                return text, {"usage": usage, "commands": [], "seconds": round(time.time() - t0, 1), "images": n_images}
            err = f"empty reply (status {getattr(r, 'status', '?')})"
        except (openai.AuthenticationError, openai.PermissionDeniedError) as e:
            print(f"ERROR: OpenAI API key rejected: {str(e)[:300]}", flush=True)
            sys.exit(FATAL_EXIT_CODE)
        except openai.RateLimitError as e:
            if "insufficient_quota" in str(e) or "credit" in str(e):
                print(f"ERROR: the OpenAI API account has no credits: {str(e)[:300]}", flush=True)
                sys.exit(FATAL_EXIT_CODE)
            err = f"rate limited: {str(e)[:200]}"
            time.sleep(30)
        except openai.APIError as e:
            err = f"{type(e).__name__}: {str(e)[:300]}"
        print(f"  [api attempt {attempt}/{CALL_ATTEMPTS}] {err}", flush=True)
        time.sleep(5)
    raise RuntimeError(err)

def chat_model(messages, cfg):
    return chat_api(messages, cfg) if cfg["transport"] == "api" else chat_codex(messages, cfg)

def setup_model(args):
    """Per-entry model access, checked before the scene loads -> (recon cfg, decision cfg, record fields)."""
    if TRANSPORT == "api":
        client = api_client(args.api_key_file)
        check_api(client)
        info = {"transport": "openai_api", "api_base_url": API_BASE_URL}
        make = lambda effort: {"transport": "api", "client": client, "model": MODEL, "effort": effort}
    else:
        codex_bin, codex_version = find_codex(args.codex_bin)
        env = subscription_env(os.path.expanduser(args.codex_home))
        check_login(codex_bin, env)
        info = {"transport": "codex", "codex_version": codex_version}
        make = lambda effort: {"transport": "codex", "bin": codex_bin, "model": MODEL, "effort": effort, "env": env}
    print(f"[gpt] transport={info['transport']}  model={MODEL}  recon_effort={RECON_EFFORT}  "
          f"decision_effort={DECISION_EFFORT}  recon_rounds={RECON_ROUNDS}", flush=True)
    return make(RECON_EFFORT), make(DECISION_EFFORT), info

def sum_usage(records):
    return {k: sum((r.get("usage") or {}).get(k) or 0 for r in records) for k in ("in", "out", "reasoning", "cached_in")}

# ══════════════════════════════════════════════════════════════════════════════
# 4. RECONSTRUCTION: Astra writes Blender code -> harness runs + renders -> Astra fixes
# ══════════════════════════════════════════════════════════════════════════════
def build_recon_system_prompt(target_objects, W, H):
    """Geometry only -- no task wording."""
    names = ", ".join(f'"{o}"' for o in target_objects)
    return (
        "You are a 3D reconstruction engineer. You reconstruct real scenes from photographs by "
        "writing Blender Python (bpy) code that rebuilds them as metric 3D geometry.\n\n"
        f"INPUT: photos of the same static indoor scene taken by one camera from different "
        f"viewpoints, in capture order. Every photo is {W}x{H} pixels.\n"
        f"Target objects: {names}.\n\n"
        "WRITE ONE COMPLETE Blender 5 Python script that reconstructs the scene:\n"
        "  - Units: meters. +Z is up and the floor is the plane z = 0. Put the camera of Image 1 "
        "at x = 0, y = 0 (at its true height) looking along +Y; +X is to the right in Image 1.\n"
        "  - Model the visible room layout (floor, walls, large fixtures and furniture) with "
        "primitives or bmesh geometry at their true sizes and positions.\n"
        "  - Model each target object as geometry of its real size at its real position, named "
        f"EXACTLY one of {names}. If you build an object from several parts, parent all parts to "
        "one Empty with that exact name (or join them into one mesh with that name).\n"
        "  - Create one camera per photo, named cam_1 ... cam_N (cam_k = the camera that took "
        "Image k), at the position and orientation the photo was taken from. Set "
        "cam.data.sensor_fit = 'HORIZONTAL' and cam.data.angle = the horizontal field of view in "
        "radians. Camera rotation convention: a camera looks along its local -Z with local +Y up.\n"
        "  - Give every object a material and set material.diffuse_color = (r, g, b, 1) to its "
        "real colour; the scene is rendered with solid shading using these colours.\n"
        "  - Infer metric scale from typical real-world sizes (objects, tiles, doors, fixtures).\n"
        "  - Every photo must be consistent with the scene: rendering cam_k should reproduce Image k.\n"
        "RULES FOR THE SCRIPT: it runs once in an EMPTY scene. Allowed imports: bpy, bmesh, "
        "mathutils, math, random. Do not clear the scene, render, save, read or write files, or use "
        "bpy.ops.wm / bpy.ops.render / bpy.app / bpy.utils; the harness renders cam_k and reads the "
        "geometry back after your script finishes.\n"
        "Only reconstruct geometry. Do not answer any other question about the scene.\n\n"
        "OUTPUT exactly one JSON object and nothing else:\n"
        '{"code": "<the complete Python script>", '
        '"notes": "<one or two sentences: how scale, layout and cameras were inferred>"}'
    )

def photo_content(image_paths):
    content = []
    for k, p in enumerate(image_paths, 1):
        content += [{"type": "text", "text": f"Image {k} (photo {k}):"}, image_part(p)]
    return content

def initial_content(image_paths, prev_code):
    n = len(image_paths)
    content = photo_content(image_paths)
    if prev_code:
        content.append({"type": "text", "text": (
            "Below is the Blender script you wrote earlier from a different set of photos of this "
            "same scene (Image 1 is the same photo, so the world frame is unchanged). The photos are "
            f"now numbered as listed above. Update the script with what these {n} photos show: keep "
            f"what is right, correct what is wrong, and make cam_1 ... cam_{n} match Image 1 ... "
            f"Image {n}. Return the complete script.\n```python\n{prev_code}\n```")})
    else:
        content.append({"type": "text", "text": (
            f"Write the Blender script that reconstructs this scene from these {n} photos, "
            f"with cameras cam_1 ... cam_{n}.")})
    return content

def readback_text(rb, target_objects, n):
    lines = []
    for t in target_objects:
        info = (rb.get("targets") or {}).get(t)
        if info and info.get("aabb"):
            b = info["aabb"]
            lines.append(f"  {t}: center={b['center']} size={b['size']} (parts: {info['parts']})")
        else:
            lines.append(f"  {t}: NOT FOUND (no object named exactly '{t}')")
    cams = rb.get("cameras") or {}
    for k in range(1, n + 1):
        c = cams.get(str(k))
        lines.append(f"  cam_{k}: " + (f"position={c['position']} yaw={c['yaw_deg']} pitch={c['pitch_deg']} "
                                        f"hfov={c['hfov_deg']}" if c else "MISSING"))
    return "\n".join(lines)

def fix_content(image_paths, prev_code, problem, rb, renders, target_objects):
    """Photos 1..N first, then the renders (Image N+1 ...), so attachment numbering stays true."""
    n = len(image_paths)
    content, shown = photo_content(image_paths), []
    for k in range(1, n + 1):
        r = renders.get(str(k))
        if r and os.path.exists(r):
            shown.append(k)
            content += [{"type": "text", "text": f"Image {n + len(shown)}: your current scene rendered from "
                                                 f"cam_{k} (compare with Image {k}):"}, image_part(r)]
    head = f"Your previous script:\n```python\n{prev_code}\n```\n" if prev_code else ""
    if problem:
        body = f"It could not be used:\n{problem}\nFix the problem and return the complete corrected script."
    else:
        missing = [k for k in range(1, n + 1) if k not in shown]
        body = ("It ran. Geometry read back from your scene:\n" + readback_text(rb, target_objects, n) + "\n"
                + (f"No render for cam {missing} (camera missing).\n" if missing else "")
                + "Inspect each render against its photo: camera viewpoint and field of view, room layout, "
                "and the position, size and colour of every object (especially the target objects). Correct "
                "every discrepancy you see and return the complete corrected script.")
    content.append({"type": "text", "text": head + body})
    return content

SAFE_IMPORTS    = {"bpy", "bmesh", "mathutils", "math", "random"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars",
                   "breakpoint", "input", "exit", "quit", "delattr", "memoryview"}
FORBIDDEN_ATTRS = {"wm", "script", "preferences", "app", "utils", "libraries", "handlers", "save",
                   "save_render", "save_as_mainfile", "save_mainfile", "filepath", "filepath_raw",
                   "quit_blender", "open_mainfile", "read_homefile", "read_factory_settings",
                   "export_scene", "import_scene", "driver_namespace"}

def extract_code(raw):
    """Reply -> (code, notes, error)."""
    if not raw:
        return None, None, "empty reply"
    for cand in (raw, raw[raw.find("{"): raw.rfind("}") + 1] if "{" in raw else ""):
        try:
            obj = json.loads(cand, strict=False)
            if isinstance(obj, dict) and isinstance(obj.get("code"), str) and obj["code"].strip():
                return obj["code"], obj.get("notes"), None
        except (json.JSONDecodeError, ValueError):
            pass
    m = re.search(r"```(?:python)?\s*\n(.*?)```", raw, re.S)
    if m and "bpy" in m.group(1):
        return m.group(1), None, None
    if "import bpy" in raw:
        return raw, None, None
    return None, None, "reply is not {\"code\": ..., \"notes\": ...} JSON with a Python script"

def check_code(code):
    """Static safety check of the generated script. Returns an error message or None."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e.msg} (line {e.lineno}): {(e.text or '').strip()[:120]}"
    for node in ast.walk(tree):
        bad = []
        if isinstance(node, ast.Import):
            bad = [a.name for a in node.names if a.name.split(".")[0] not in SAFE_IMPORTS]
        elif isinstance(node, ast.ImportFrom):
            bad = [node.module] if (node.module or "").split(".")[0] not in SAFE_IMPORTS or node.level else []
        if bad:
            return f"line {node.lineno}: import of {bad} is not allowed (only {sorted(SAFE_IMPORTS)})"
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            return f"line {node.lineno}: use of '{node.id}' is not allowed"
        if isinstance(node, ast.Attribute) and (node.attr in FORBIDDEN_ATTRS or node.attr.startswith("__")):
            return f"line {node.lineno}: attribute '.{node.attr}' is not allowed"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("getattr", "setattr", "hasattr"):
            a = node.args[1] if len(node.args) > 1 else None
            if not (isinstance(a, ast.Constant) and isinstance(a.value, str)
                    and a.value not in FORBIDDEN_ATTRS and not a.value.startswith("_")):
                return f"line {node.lineno}: {node.func.id} needs a constant, allowed attribute name"
    return None

def find_blender(explicit=None):
    for c in [explicit, shutil.which("blender"), "/snap/bin/blender", "/usr/bin/blender"]:
        if c and os.path.exists(c):
            return c
    print("ERROR: Blender not found (pass --blender_bin)", flush=True)
    sys.exit(FATAL_EXIT_CODE)

def run_blender(code, round_dir, n_cams, target_objects, blender_bin):
    """Run the script in headless Blender with a clean env (this process carries Isaac Sim's)."""
    round_dir.mkdir(parents=True, exist_ok=True)
    (round_dir / "scene.py").write_text(code)
    (round_dir / "cfg.json").write_text(json.dumps({"render_size": list(RENDER_SIZE), "n_cameras": n_cams,
                                                    "targets": target_objects}))
    env = {"HOME": os.path.expanduser("~"), "PATH": "/snap/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}
    cmd = [blender_bin, "-b", "--factory-startup", "-noaudio", "--python", HARNESS, "--",
           str(round_dir / "scene.py"), str(round_dir), str(round_dir / "cfg.json")]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, cwd=str(round_dir), env=env, capture_output=True, text=True, timeout=BLENDER_TIMEOUT)
        tail = (proc.stdout + proc.stderr)[-800:]
    except subprocess.TimeoutExpired:
        return {"exec_ok": False, "exec_error": f"the script did not finish within {BLENDER_TIMEOUT}s "
                f"(too much geometry or an endless loop)"}, round(time.time() - t0, 1)
    rb_path = round_dir / "readback.json"
    if not rb_path.exists():
        return {"exec_ok": False, "exec_error": f"Blender exited without a result:\n{tail}"}, round(time.time() - t0, 1)
    (round_dir / "cfg.json").unlink(missing_ok=True)
    return json.load(open(rb_path)), round(time.time() - t0, 1)

def reconstruct(image_paths, target_objects, codex, step_dir, prev_code, rounds, blender_bin, gt):
    """Write -> run -> render -> inspect -> fix. Returns (graph or None, final code or None, record)."""
    step_dir.mkdir(parents=True, exist_ok=True)
    first = cv2.imread(image_paths[0])
    H, W = first.shape[:2] if first is not None else (720, 1280)
    n = len(image_paths)
    system = build_recon_system_prompt(target_objects, W, H)
    recs, best, code, problem, rb = [], None, prev_code, None, {}
    attempted = False                          # has Astra returned a script this step?
    for r in range(1, rounds + 1):
        if not attempted:                      # round 1 (or round 1's call failed): write / update
            kind, content = ("update" if prev_code else "initial"), initial_content(image_paths, prev_code)
        else:                                  # render-inspect-fix
            kind = "fix"
            content = fix_content(image_paths, code, problem, rb, (rb.get("renders") or {}) if not problem else {},
                                  target_objects)
        rec = {"round": r, "kind": kind, "dir": str(step_dir / f"round_{r}")}
        recs.append(rec)
        t0 = time.time()
        try:
            raw, meta = chat_model([{"role": "system", "content": system}, {"role": "user", "content": content}], codex)
        except SystemExit:
            raise
        except Exception as e:
            rec["error"] = f"codex: {type(e).__name__}: {str(e)[:300]}"
            print(f"  [3D] round {r}/{rounds} ({kind}): {rec['error']}")
            continue
        attempted = True
        rec.update(raw=raw, usage=meta.get("usage"), gpt_seconds=meta.get("seconds"),
                   commands=meta.get("commands") or [], images_sent=meta.get("images"))
        new_code, notes, err = extract_code(raw)
        rec["notes"] = notes
        if err is None:
            err = rec["check_error"] = check_code(new_code)
        if err:
            problem, rb, code = err, {}, new_code or code
            rec["error"] = err
            print(f"  [3D] round {r}/{rounds} ({kind}): rejected: {err[:160]}  ({rec['gpt_seconds']}s)")
            if new_code:
                Path(rec["dir"]).mkdir(parents=True, exist_ok=True)
                (Path(rec["dir"]) / "scene.py").write_text(new_code)
            continue
        code = new_code
        rb, bsecs = run_blender(code, Path(rec["dir"]), n, target_objects, blender_bin)
        rec.update(blender_seconds=bsecs, readback=rb)
        if not rb.get("exec_ok"):
            problem = rec["error"] = rb.get("exec_error") or "Blender failed"
            print(f"  [3D] round {r}/{rounds} ({kind}): Blender error: {problem.splitlines()[-1][:160]}  "
                  f"(gpt {rec['gpt_seconds']}s, blender {bsecs}s)")
            continue
        problem = None
        graph = readback_to_graph(rb, target_objects)
        rec["scene_graph"], rec["recon_eval"] = graph, recon_eval(graph, gt)      # recon_eval: analysis only
        best = (graph, code, r)
        print(f"  [3D] round {r}/{rounds} ({kind}): ok  found={graph['found']}  cams={len(rb.get('cameras') or {})}/{n}  "
              f"renders={len(rb.get('renders') or {})}  (gpt {rec['gpt_seconds']}s, blender {bsecs}s, "
              f"{round(time.time() - t0, 1)}s)")
    record = {"n_images": n, "rounds": recs, "final_round": best[2] if best else None, "usage": sum_usage(recs),
              "seconds": round(sum((x.get("gpt_seconds") or 0) + (x.get("blender_seconds") or 0) for x in recs), 1),
              "commands": [c for x in recs for c in (x.get("commands") or [])],
              "errors": sum(1 for x in recs if x.get("error"))}
    return (best[0] if best else None), (best[1] if best else None), record

def save_step_summary(step_dir, step, views, target_objects, graph, graph_text, rec, fallback, gt, sim_poses):
    final = rec["final_round"]
    fdir = step_dir / f"round_{final}" if final else None
    with open(step_dir / "summary.json", "w") as f:
        json.dump({
            "step": step, "target_objects": target_objects, "model": MODEL, "effort": RECON_EFFORT,
            "method": "gpt_blender_code_reconstruction",
            "input_images": [{"image": k, "file": p} for k, p in enumerate(views, 1)],
            "final_round": final, "fallback": fallback,
            "final_files": ({"code": str(fdir / "scene.py"), "blend": str(fdir / "scene.blend"),
                             "glb": str(fdir / "scene.glb"), "topdown": str(fdir / "topdown.png"),
                             "renders": sorted(str(p) for p in fdir.glob("render_*.png"))} if fdir else None),
            "scene_graph": graph, "scene_graph_text": graph_text,
            "rounds": rec["rounds"], "usage": rec["usage"], "seconds": rec["seconds"], "commands": rec["commands"],
            "analysis_only": {"gt_side_lengths": gt, "recon_eval": recon_eval(graph, gt), "sim_camera_poses": sim_poses},
        }, f, indent=2)
    return str(step_dir / "summary.json")

def recon_subset(images, cap):
    if not cap or len(images) <= cap:
        return list(images)
    return [images[0]] + list(images[-(cap - 1):])

# ══════════════════════════════════════════════════════════════════════════════
# 5. SIZE TASK: scene graph (VGGT size format), decision, scoring
# ══════════════════════════════════════════════════════════════════════════════
def target_names(task_label, ref1_label, ref2_label):
    """Names given to the reconstruction: the two copies are told apart by their neighbour."""
    return [f"{task_label} near the {ref1_label}", f"{task_label} near the {ref2_label}", ref1_label, ref2_label]

def readback_to_graph(rb, target_objects):
    """Executed Blender scene -> boxes of all 4 objects + bounding-box volume of both copies."""
    graph = {"objects": {}, "found": [], "missing": []}
    for obj in target_objects:
        info = (rb.get("targets") or {}).get(obj)
        if info and info.get("aabb"):
            graph["objects"][obj] = dict(info["aabb"])
            graph["found"].append(obj)
        else:
            graph["missing"].append(obj)
    for copy in target_objects[:2]:
        if copy in graph["objects"]:
            s = graph["objects"][copy]["size"]
            graph["objects"][copy]["volume"] = round(float(s[0] * s[1] * s[2]), 6)
    return graph

def empty_graph(target_objects):
    return {"objects": {}, "found": [], "missing": list(target_objects)}

def scene_graph_to_text(graph, task_label, ref1_label, ref2_label):
    """VGGT size explorer's format (its header named VGGT+SAM2+CLIP)."""
    lines = ["3D Scene Graph (3D reconstruction of the views so far):"]
    for obj, bbox in graph["objects"].items():
        r = lambda v: [round(x, 3) for x in v]
        vol = bbox.get("volume")
        lines.append(f"  {obj}: center={r(bbox['center'])}, size={r(bbox['size'])}, min={r(bbox['min'])}, "
                     f"max={r(bbox['max'])}" + (f", volume={vol:.6f}" if vol is not None else ""))
    if graph["missing"]:
        lines.append(f"Objects not detected: {graph['missing']}")
    lines.append(f"NOTE: The scene has two copies of '{task_label}'. "
                 f"One is near the {ref1_label}, one is near the {ref2_label}. "
                 f"Use the reference object positions to determine which task object is which.")
    return "\n".join(lines)

def build_decision_prompt(task_label, ref1_label, ref2_label, threshold, force_answer=False):
    """The vanilla active size explorer's system prompt (active_explorer_gemini_size.py), verbatim,
    plus one paragraph describing the 3D scene graph."""
    base = (
        f"You are an embodied spatial reasoning expert. "
        f"TASK: You see two copies of a '{task_label}'. "
        f"One is near the {ref1_label} (call it 'the one near the {ref1_label}') and "
        f"one is near the {ref2_label} (call it 'the one near the {ref2_label}'). "
        f"Determine which copy is LARGER.\n\n"
        + SCENE_GRAPH_PARAGRAPH +
        "STRICT RULES:\n"
        "1. DO NOT jump to conclusions. Size judgments from a single viewpoint are "
        "   unreliable due to perspective distortion. Explore from multiple angles.\n"
        "2. ACTIVELY MOVE to get better views: use consecutive move_up + turn_down (not just once) for a top-down (sometimes you need multiple steps of this to get a better view) "
        "   perspective, move backward (important!) to compare and get better views, move sideways to compare sizes, approach each object closely to pick up etc.\n"
        "3. You may pick up a task object to inspect it closely from the robot's eye "
        "   camera. PICK-UP RULES:\n"
        f"   a. 'pick_up_obj_near_{ref1_label}' is ONLY valid if BOTH the {task_label} near "
        f"      the {ref1_label} AND the {ref1_label} itself are visible in the current frame.\n"
        f"   b. 'pick_up_obj_near_{ref2_label}' is ONLY valid if BOTH the {task_label} near "
        f"      the {ref2_label} AND the {ref2_label} itself are visible in the current frame.\n"
        "   c. If the required objects are not both visible, do NOT use pick_up — "
        "      move closer first until both appear in frame.\n"
        "   d. After pick_up you will receive one robot-eye view of the held object, "
        "      then the object is automatically returned to its original position.\n"
        "4. Only set a conclusive answer when you are EXTREMELY confident "
        f"   (confidence >= {threshold}). If in ANY doubt, answer 'not sure' and keep exploring.\n"
        "5. Do NOT conclude from just 1-2 views. Verify from at least 3 distinct viewpoints.\n"
        "6. Sometimes one move_up + turn_down action might not bring the desired view. You can repeat these actions several times to disclose more. The same applies to other actions. You need to move up more to get a more global picture.\n"
        "7. JSON ONLY — output EXACTLY:\n"
        '   {"action": "<name>", "reasoning": "<str>", '
        '"answer": "<answer or not sure>", "confidence": <float>}\n'
        f"   where answer must be one of: "
        f"'near the {ref1_label}', 'near the {ref2_label}', or 'not sure'.\n"
        f"Confidence threshold to conclude: {threshold}.\n"
        "Available movement actions: move_forward, move_backward, move_left, move_right, "
        "move_up, move_down, turn_left, turn_right, turn_up, turn_down.\n"
        f"Available pick-up actions: pick_up_obj_near_{ref1_label}, pick_up_obj_near_{ref2_label}.\n"
    )
    if force_answer:
        base += (
            f"\n\nFINAL STEP: This is your last observation. "
            f"You MUST commit to a definitive answer now. "
            f"'not sure' is NOT allowed. "
            f"Answer either 'near the {ref1_label}' or 'near the {ref2_label}'. "
            f"Choose whichever is more likely based on everything you have seen."
        )
    return base

# the only addition to the vanilla system prompt
SCENE_GRAPH_PARAGRAPH = (
    "You will also receive a 3D scene graph built from a 3D reconstruction of all images captured so far. "
    "It gives bounding boxes (center, size, min, max) of the detected objects and the bounding-box volume "
    "of each copy of the task object; use the reference object positions to tell which copy is which. "
    "The reconstruction has noise, so reason through the noise.\n\n"
)

def query_decision(codex, img_out_dir, current_img_path, task_label, ref1_label, ref2_label, step, history,
                   threshold, scene_graph_text, force_answer=False):
    """The vanilla explorer's content (every earlier view, its robot-eye view if any, its note; the current
    view; the question) with the scene-graph text placed before the question."""
    content = []
    # Include ALL history images (and robot-eye images when present)
    for h in history:
        past_img = Path(img_out_dir) / h["image"]
        if past_img.exists():
            content.append(image_part(str(past_img)))
        note = (
            f"Step {h['step']} — action: {h['action']}. "
            f"Answer so far: {h['answer']}. "
            f"Confidence: {h['confidence']:.2f}. "
            f"Reasoning: {h['reasoning']}"
        )
        # Attach robot-eye image if this step had a pick_up
        robot_eye_path = h.get("robot_eye_path")
        if robot_eye_path and Path(robot_eye_path).exists():
            content.append(image_part(str(robot_eye_path)))
            note += " [robot-eye view of held object shown above]"
        content.append({"type": "text", "text": note})

    # Current frame
    content.append(image_part(current_img_path))
    content.append({"type": "text", "text": scene_graph_text})

    if force_answer:
        question = (
            f"FINAL STEP (Step {step}). "
            f"You MUST now give a definitive answer: which '{task_label}' is larger — "
            f"the one near the {ref1_label} or the one near the {ref2_label}? "
            f"'not sure' is NOT allowed. Pick the most likely one."
        )
    else:
        question = (
            f"CURRENT VIEW (Step {step}). "
            f"Which '{task_label}' is larger — the one near the {ref1_label} "
            f"or the one near the {ref2_label}? "
            f"Remember: do NOT conclude unless confidence >= {threshold} and you "
            f"have verified from multiple viewpoints. "
            f"To inspect an object, use pick_up_obj_near_{ref1_label} or pick_up_obj_near_{ref2_label} "
            f"(only valid if BOTH the task object and its reference are visible in this frame)."
        )
    content.append({"type": "text", "text": question})
    system = build_decision_prompt(task_label, ref1_label, ref2_label, threshold, force_answer=force_answer)
    raw, meta = chat_model([{"role": "system", "content": system}, {"role": "user", "content": content}], codex)
    print(f"  [DEBUG] raw: {raw}   ({meta['seconds']}s)")
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list): parsed = parsed[0]
        if not isinstance(parsed, dict): raise ValueError("not a JSON object")
    except (json.JSONDecodeError, ValueError, IndexError):
        print("  [warn] JSON parse failed, defaulting to move_forward")
        parsed = {"action": "move_forward", "answer": "not sure", "confidence": 0.0, "reasoning": "parse error"}
    try:
        parsed["confidence"] = float(parsed.get("confidence", 0.0))
    except (TypeError, ValueError):
        parsed["confidence"] = 0.0
    parsed["_raw"], parsed["_meta"] = raw, meta
    return parsed

def match_answer(answer, ref1_label, ref2_label):
    """'near the <ref>' if the answer names exactly one reference (longer name checked first)."""
    a = str(answer).strip().lower()
    for lab in sorted([ref1_label, ref2_label], key=len, reverse=True):
        if lab.lower() in a:
            return f"near the {lab}"
    return None

def resolve_final_answer(history, ref1_label, ref2_label):
    for entry in reversed(history):
        m = match_answer(entry.get("answer", ""), ref1_label, ref2_label)
        if m:
            return m, "most_recent_conclusive", entry["step"]
    return "not sure", "all_not_sure", -1

def gt_sizes(meta, names):
    """Analysis only -- never shown to the model. task_obj1 is near ref_obj1, task_obj2 near ref_obj2."""
    vol = lambda k: float(np.prod(np.array(meta[f"{k}_aabb_max"]) - np.array(meta[f"{k}_aabb_min"])))
    v1, v2 = vol("task_obj1"), vol("task_obj2")
    s1, s2 = meta.get("scale_obj1"), meta.get("scale_obj2")
    # "larger" = larger scale (same model): the world AABB volume is misleading for tilted / flat objects
    larger = (names[1] if s2 > s1 else names[0]) if s1 and s2 else (names[1] if v2 > v1 else names[0])
    return {"copy_near_ref1": names[0], "copy_near_ref2": names[1],
            "scale_near_ref1": s1, "scale_near_ref2": s2,
            "volume_near_ref1": round(v1, 6), "volume_near_ref2": round(v2, 6),
            "volume_ratio_ref2_over_ref1": round(v2 / v1, 4) if v1 > 0 else None,
            "volume_ratio_from_scale": round((s2 / s1) ** 3, 4) if s1 and s2 else None,
            "larger": larger}

def recon_eval(graph, gt):
    """Reconstructed vs true size ratio of the two copies."""
    a, b = gt["copy_near_ref1"], gt["copy_near_ref2"]
    if a not in graph["objects"] or b not in graph["objects"]:
        return {"complete": False}
    va, vb = graph["objects"][a].get("volume") or 0.0, graph["objects"][b].get("volume") or 0.0
    ratio = vb / va if va > 0 else None
    return {"complete": True, "volume_ratio_recon": round(ratio, 4) if ratio else None,
            "volume_ratio_gt": gt.get("volume_ratio_from_scale") or gt["volume_ratio_ref2_over_ref1"],
            "volume_ratio_gt_world_aabb": gt["volume_ratio_ref2_over_ref1"],
            "linear_ratio_recon": round(ratio ** (1 / 3), 4) if ratio else None,
            "linear_ratio_gt": round(gt["scale_near_ref2"] / gt["scale_near_ref1"], 4)
                               if gt.get("scale_near_ref1") else None,
            "recon_larger": b if vb > va else a, "recon_larger_correct": (vb > va) == (gt["larger"] == b)}

def print_graph(graph, gt):
    print(f"  [graph] found={graph['found']} missing={graph['missing']}")
    for copy in (gt["copy_near_ref1"], gt["copy_near_ref2"]):
        if copy in graph["objects"]:
            o = graph["objects"][copy]
            print(f"    {copy}: size={[round(x, 3) for x in o['size']]} volume={o.get('volume')}")
    ev = recon_eval(graph, gt)
    if ev.get("complete"):
        print(f"    volume ratio (near ref2 / near ref1) = {ev['volume_ratio_recon']}  (gt {ev['volume_ratio_gt']})  "
              f"recon larger: {ev['recon_larger']}  ({'right' if ev['recon_larger_correct'] else 'wrong'})")

# ══════════════════════════════════════════════════════════════════════════════
# 6. ONE ENTRY (runs in its own process)
# ══════════════════════════════════════════════════════════════════════════════
def run_entry(args):
    global og
    meta = json.load(open(args.metadata))
    scene_name, room_name, run_idx = meta["scene"], meta["room"], meta.get("run_idx", 0)
    task_cat, ref1_cat, ref2_cat = meta["task_category"], meta["ref1_category"], meta["ref2_category"]
    task_label, ref1_label, ref2_label = (c.replace("_", " ") for c in (task_cat, ref1_cat, ref2_cat))
    ground_truth = args.ground_truth or f"near the {ref2_label}"
    objects_meta = meta.get("objects", {})
    names = target_names(task_label, ref1_label, ref2_label)
    gt = gt_sizes(meta, names)

    # model access + Blender checked before the scene loads
    blender_bin = find_blender(args.blender_bin)
    codex_recon, codex_decision, transport_info = setup_model(args)
    print(f"[blender] {blender_bin}", flush=True)

    # start pose: the selected both-visible view (VGGT size explorer)
    init = next((e for e in json.load(open(VIEWS_FILE)).get("selected", [])
                 if e["scene"] == scene_name and e["room"] == room_name and e["run_idx"] == run_idx), None)
    if init is None:
        print(f"[skip] no entry in {VIEWS_FILE} for {scene_name} {room_name} run {run_idx}"); sys.exit(0)
    init_view = init.get("image_file")
    pos = np.array(init["camera_pose"]["position"], dtype=float)
    quat = np.array(init["camera_pose"]["quaternion_xyzw"], dtype=float)

    # skip finished entries
    meta_dir = Path(args.metadata).parent
    out_dir = Path(args.results_dir) / os.path.relpath(str(meta_dir), str(meta_dir.parent.parent))
    out_path = out_dir / RESULT_FILE
    if out_path.exists():
        try:
            if match_answer(json.load(open(out_path)).get("answer", ""), ref1_label, ref2_label):
                print(f"[skip] already done: {out_path}"); sys.exit(0)
        except Exception as e:
            print(f"[rerun] could not read existing ({e}), rerunning.")
    img_out_dir = Path(args.frames_root) / f"{scene_name}_{room_name}_{run_idx}"
    img_out_dir.mkdir(parents=True, exist_ok=True)
    recon_dir = (out_dir / "recon").resolve()
    recon_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*70}\n  Scene: {scene_name}  Room: {room_name}  Run: {run_idx}\n  Objects: {names}\n"
          f"  Ground truth: {ground_truth}  Init view: {init_view}\n  Reconstructions -> {recon_dir}\n{'='*70}\n")

    # simulator
    import omnigibson as _og
    from omnigibson.macros import gm
    og = _og
    gm.ENABLE_FLATCACHE, gm.USE_GPU_DYNAMICS = False, False
    gm.ENABLE_OBJECT_STATES, gm.ENABLE_TRANSITION_RULES = True, False
    env = load_scene(scene_name, room_name, objects_meta, ROBOT)
    scene = env.scene
    task_obj1, task_obj2 = scene.object_registry("name", "task_obj1"), scene.object_registry("name", "task_obj2")
    ref_obj1, ref_obj2 = scene.object_registry("name", "ref_obj1"), scene.object_registry("name", "ref_obj2")
    floor_name = meta.get("floor_name", "")
    floor_obj = scene.object_registry("name", floor_name) if floor_name else None
    robot = env.robots[0] if hasattr(env, "robots") and env.robots else None
    handles = {"task_obj1": task_obj1, "task_obj2": task_obj2,
               "name_task1": task_obj1.name if task_obj1 else "task_obj1",
               "name_task2": task_obj2.name if task_obj2 else "task_obj2",
               "name_ref1": ref_obj1.name if ref_obj1 else "ref_obj1",
               "name_ref2": ref_obj2.name if ref_obj2 else "ref_obj2"}
    if robot is not None:
        offset_robot_eye(robot)
    print(f"[pick-up] robot={'yes' if robot is not None else 'no'}  floor={floor_name or None}")
    set_camera(pos, quat)

    # active loop
    history, captured, final_answer, graph, prev_code, sim_cams = [], [], None, None, None, {}
    for step in range(1, MAX_STEPS + 1):
        is_last = step == MAX_STEPS
        set_camera(pos, quat)
        print(f"\n[Step {step}/{MAX_STEPS}]  pos={pos.round(3)}")
        img_path = capture_image(str(img_out_dir / f"step_{step:03d}.png"))
        captured.append(img_path)
        sim_cams[img_path] = {"position": pos.tolist(), "quaternion_xyzw": quat.tolist()}

        # reconstruct
        views = recon_subset(captured, RECON_MAX_IMAGES)
        step_dir = recon_dir / f"step_{step:03d}"
        print(f"  [3D] GPT Blender reconstruction from {len(views)} image(s), {RECON_ROUNDS} round(s) ...")
        new_graph, code, recon_rec = reconstruct(views, names, codex_recon, step_dir, prev_code,
                                                 RECON_ROUNDS, blender_bin, gt)
        if new_graph is not None:
            graph, prev_code, fallback = new_graph, code, None
        elif graph is not None:
            fallback = "previous_step"
            print("  [3D] no usable scene this step -- keeping the previous step's scene graph")
        else:
            graph, fallback = empty_graph(names), "empty"
            print("  [3D] no usable scene -- using an empty scene graph")
        graph_text = scene_graph_to_text(graph, task_label, ref1_label, ref2_label)
        print_graph(graph, gt)
        summary_path = save_step_summary(step_dir, step, views, names, graph, graph_text, recon_rec,
                                         fallback, gt, [sim_cams[p] for p in views])

        # decide
        result = query_decision(codex_decision, img_out_dir, img_path, task_label, ref1_label, ref2_label,
                                step, history, CONFIDENCE_THRESHOLD, graph_text, force_answer=is_last)
        action, answer = str(result.get("action", "move_forward")), str(result.get("answer", "not sure")).strip()
        confidence, reasoning = result.get("confidence", 0.0), result.get("reasoning", "")
        print(f"  GPT -> action={action!r}  answer={answer!r}  conf={confidence:.2f}")

        # pick-up (vanilla): valid only if the task copy and its reference are both visible in this frame
        robot_eye_path, pickup_info, is_pickup = None, None, False
        if action in (f"pick_up_obj_near_{ref1_label}", f"pick_up_obj_near_{ref2_label}"):
            action, is_pickup, robot_eye_path, pickup_info = do_pick_up(action, robot, floor_obj, handles,
                                                                        ref1_label, step, img_out_dir)
        history.append({
            "step": step, "action": action, "answer": answer, "confidence": confidence, "reasoning": reasoning,
            "image": f"step_{step:03d}.png", "robot_eye_path": robot_eye_path, "pick_up": pickup_info,
            "camera": sim_cams[img_path], "scene_graph": graph,
            "recon_fallback": fallback,
            "recon": {k: recon_rec[k] for k in ("n_images", "final_round", "usage", "seconds", "commands", "errors")},
            "recon_summary": summary_path, "recon_eval": recon_eval(graph, gt),
            "decision": {"raw": result.get("_raw"), "usage": result["_meta"].get("usage"),
                         "seconds": result["_meta"].get("seconds"), "commands": result["_meta"].get("commands") or []},
        })

        conclusive = match_answer(answer, ref1_label, ref2_label) is not None and confidence >= CONFIDENCE_THRESHOLD
        if action == "<end>" or conclusive or is_last:
            reason = ("<end> action" if action == "<end>" else
                      f"confidence {confidence:.2f} >= {CONFIDENCE_THRESHOLD}" if conclusive else "max steps reached")
            resolved, src, src_step = resolve_final_answer(history, ref1_label, ref2_label)
            final_answer = {"answer": resolved, "answer_source": src, "answer_step": src_step,
                            "confidence": confidence, "steps": step, "stopped_by": reason,
                            "reasoning": "No valid answer reached." if src == "all_not_sure"
                                         else history[src_step - 1]["reasoning"]}
            print(f"\n  FINAL: {resolved.upper()}  ({reason})")
            break
        if not is_pickup:                       # move the camera only on non-pick-up steps
            pos, quat = apply_action(pos, quat, action)
        time.sleep(1.0)

    # save
    final_ans = final_answer["answer"]
    correct = (final_ans.lower() == ground_truth.lower()) if final_ans != "not sure" else None
    recon_recs, decision_recs = [h["recon"] for h in history], [h["decision"] for h in history]
    commands = [c for r in recon_recs + decision_recs for c in (r.get("commands") or [])]
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "scene": scene_name, "room": room_name, "run_idx": run_idx,
            "task_category": task_cat, "ref1_category": ref1_cat, "ref2_category": ref2_cat,
            "answer": final_ans, **{k: final_answer[k] for k in ("answer_source", "answer_step", "confidence",
                                                                 "reasoning", "steps", "stopped_by")},
            "correct": correct, "ground_truth": ground_truth,
            "question": f"Which {task_label} is larger: the one near the {ref1_label}, or the one near the {ref2_label}?",
            "init_view": init_view, "method": "gpt_blender_code_reconstruction", "model": MODEL,
            "recon_effort": RECON_EFFORT, "decision_effort": DECISION_EFFORT, "recon_rounds": RECON_ROUNDS,
            "recon_max_images": RECON_MAX_IMAGES, **transport_info,
            "valid": not commands, "final_graph": graph, "final_recon_eval": recon_eval(graph, gt),
            "gt_sizes": gt,
            "recon_errors": sum(r.get("errors") or 0 for r in recon_recs),
            "recon_fallbacks": sum(1 for h in history if h["recon_fallback"]),
            "pick_ups": {"requested": sum(1 for h in history if h["pick_up"]),
                         "valid": sum(1 for h in history if h["pick_up"] and h["pick_up"].get("valid")),
                         "robot_eye_views": sum(1 for h in history if h["robot_eye_path"])},
            "tokens": {"recon": sum_usage(recon_recs), "decision": sum_usage(decision_recs)},
            "seconds": {"recon": round(sum(r.get("seconds") or 0 for r in recon_recs), 1),
                        "decision": round(sum(r.get("seconds") or 0 for r in decision_recs), 1)},
            "frames_dir": str(img_out_dir), "recon_dir": str(recon_dir), "history": history,
        }, f, indent=2)
    sym = "✓" if correct is True else ("✗" if correct is False else "?")
    print(f"[result] {final_ans}  {sym}  valid={not commands}  -> {out_path}")
    og.shutdown()                                        # exits the process

# ══════════════════════════════════════════════════════════════════════════════
# 7. ALL ENTRIES (driver: one subprocess per entry, resumable)
# ══════════════════════════════════════════════════════════════════════════════
def build_entries(categories):
    """[(category, results subdir, ground truth, metadata path, init view)] in size_subset_167.json order."""
    subset_file, renders, dataset, _ = CATEGORIES["size"]
    entries = []
    for e in json.load(open(ROOT / subset_file)):
        meta = ROOT / renders / e["scene"] / f"{e['room']}_{e['run_idx']}" / "metadata.json"
        if not meta.exists():
            print(f"  [warn] metadata not found: {meta}", file=sys.stderr)
            continue
        entries.append(("size", dataset, e["ground_truth"], str(meta), ""))
    return entries

LOG_FILTER = re.compile(r"^\[|^  (GPT|FINAL|\[warn\]|\[codex|\[api|\[info\]|\[3D\]|\[graph\]|\[pick_up\]|\[nav\]|\[grasp\]|\[robot_eye\])|^    \S"
                        r"|^ERROR|Traceback|Error:")

def run_all(args):
    entries = build_entries(args.categories)
    if args.list:
        for i, (cat, dataset, gt, meta, iv) in enumerate(entries):
            print(f"{i:04d}  {cat:<11}  {os.path.relpath(meta, ROOT)}  init_view={iv}")
        print(f"{len(entries)} entries")
        return
    run = entries
    if args.per_category:                      # first N of each category (e.g. a small pilot)
        run = [e for c in args.categories for e in [x for x in entries if x[0] == c][:args.per_category]]
    if args.limit:
        run = run[:args.limit]
    start = max(args.start, 1)
    run = run[start - 1:]
    results_dir = Path(args.results_dir)
    log_dir = results_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"Found {len(entries)} entries; running {len(run)}   model={MODEL}  transport={TRANSPORT}  "
          f"recon_rounds={RECON_ROUNDS}\n"
          f"results: {results_dir}   logs: {log_dir}\n")
    for i, (cat, dataset, gt, meta, init_view) in enumerate(run, start - 1):
        rel = os.path.relpath(str(Path(meta).parent), str(Path(meta).parent.parent.parent))
        log_file = log_dir / f"{i:04d}_{dataset}_{rel.replace('/', '_')}.log"
        print(f"[{i+1}/{len(run) + start - 1}] [{dataset}/{gt}] {os.path.relpath(meta, ROOT)}  (init_view={init_view})  log={log_file}")
        cmd = [sys.executable, str(Path(__file__).resolve()), "--entry", "--metadata", meta, "--ground_truth", gt,
               "--init_view", init_view, "--results_dir", str(results_dir / dataset), "--frames_root", args.frames_root,
               "--codex_home", args.codex_home, "--model", MODEL, "--transport", TRANSPORT,
               "--api_key_file", args.api_key_file]
        if args.codex_bin:   cmd += ["--codex_bin", args.codex_bin]
        if args.blender_bin: cmd += ["--blender_bin", args.blender_bin]
        with open(log_file, "w") as lf:
            proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    env={**os.environ, "PYTHONUNBUFFERED": "1"})
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                if LOG_FILTER.search(line):
                    print(line, end="", flush=True)
            code = proc.wait()
        if code == FATAL_EXIT_CODE:
            print("[abort] codex login / binary / Blender problem (see above) -- finished entries are kept.")
            sys.exit(FATAL_EXIT_CODE)
        if code != 0:
            print(f"  [error] exit={code} (see {log_file})")
        summarize(results_dir, run[:i - start + 2], quiet=True)
        if args.stop_on_wrong:                 # stop the batch at the first wrong answer
            try:
                res = json.load(open(results_dir / dataset / rel / RESULT_FILE))
            except (OSError, ValueError):
                res = {}
            if res.get("correct") is False:
                print(f"[stop] wrong answer on {rel}: {res.get('answer')!r} (gt {res.get('ground_truth')!r}) "
                      f"-- stopping (--stop_on_wrong).")
                summarize(results_dir, run[:i - start + 2])
                sys.exit(0)
        print()
    summarize(results_dir, run)

def summarize(results_dir, entries, quiet=False):
    per = {}
    for cat, dataset, gt, meta, _ in entries:
        rel = os.path.relpath(str(Path(meta).parent), str(Path(meta).parent.parent.parent))
        f = Path(results_dir) / dataset / rel / RESULT_FILE
        if not f.exists():
            continue
        r = json.load(open(f))
        s = per.setdefault(cat, {"scored": 0, "correct": 0, "invalid": 0, "steps": []})
        if r.get("correct") is not None and r.get("valid", True):
            s["scored"] += 1
            s["correct"] += int(r["correct"])
        s["invalid"] += int(not r.get("valid", True))
        s["steps"].append(r.get("steps"))
    tot_s = sum(s["scored"] for s in per.values())
    tot_c = sum(s["correct"] for s in per.values())
    if quiet:
        if tot_s:
            print(f"  running accuracy: {tot_c}/{tot_s}")
        return
    summary = {"model": MODEL, "method": "gpt_blender_code_reconstruction", "entries": len(entries),
               "scored": tot_s, "correct": tot_c, "accuracy": round(tot_c / tot_s, 4) if tot_s else None,
               "per_category": {c: {**{k: v for k, v in s.items() if k != "steps"},
                                    "accuracy": round(s["correct"] / s["scored"], 4) if s["scored"] else None,
                                    "mean_steps": round(float(np.mean(s["steps"])), 2) if s["steps"] else None}
                                for c, s in per.items()}}
    with open(Path(results_dir) / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("=" * 40)
    print(f"Done. Accuracy: {tot_c}/{tot_s}" + (f" = {100 * tot_c / tot_s:.1f}%" if tot_s else ""))
    for c, s in summary["per_category"].items():
        print(f"  {c:<11} {s['correct']}/{s['scored']}  mean steps {s['mean_steps']}")
    print("=" * 40)

# ══════════════════════════════════════════════════════════════════════════════
def main():
    global MODEL, TRANSPORT
    p = argparse.ArgumentParser(description="Final experiment: GPT-6 Astra Blender-code 3D reconstruction, "
                                            "active size comparison, all scenes.")
    p.add_argument("--categories", nargs="+", choices=list(CATEGORIES), default=list(CATEGORIES))
    p.add_argument("--limit", type=int, default=0, help="run only the first N entries (0 = all)")
    p.add_argument("--per_category", type=int, default=0, help="run only the first N entries of each category")
    p.add_argument("--stop_on_wrong", action="store_true",
                   help="stop the batch after the first entry answered wrong (not sure does not count)")
    p.add_argument("--start", type=int, default=1,
                   help="start at the N-th entry of the selected list (1-based; after --per_category/--limit)")
    p.add_argument("--list", action="store_true", help="print the entry list and exit")
    p.add_argument("--results_dir", default=str(RESULTS_DIR))
    p.add_argument("--frames_root", default=str(FRAMES_ROOT))
    p.add_argument("--codex_home", default=os.environ.get("CODEX_HOME") or os.path.expanduser("~/.codex"))
    p.add_argument("--model", default=MODEL, help=f"codex model slug (default {MODEL})")
    p.add_argument("--transport", choices=["api", "codex"], default=TRANSPORT,
                   help="api = OpenAI API key (default); codex = codex exec on a ChatGPT login")
    p.add_argument("--api_key_file", default=str(API_KEY_FILE))
    p.add_argument("--codex_bin", default=None)
    p.add_argument("--blender_bin", default=None)
    # internal: one entry per process
    p.add_argument("--entry", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--metadata", help=argparse.SUPPRESS)
    p.add_argument("--ground_truth", default=None, help=argparse.SUPPRESS)
    p.add_argument("--init_view", default=None, help=argparse.SUPPRESS)
    args = p.parse_args()
    MODEL, TRANSPORT = args.model, args.transport
    if args.entry:
        run_entry(args)
    else:
        run_all(args)


if __name__ == "__main__":
    main()
