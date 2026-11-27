"""
================================================================================
GPT-6 Astra "Blender-code" 3D reconstruction for active triangle exploration
================================================================================
Written: 2026-09-22

"""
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
CATEGORIES = {   # key: (subset json, renders dir, results subdir, ground-truth label)
    "equilateral": ("triangle_subset_equilateral.json", "renders_triangle",       "equilateral",    "equilateral"),
    "isosceles":   ("triangle_subset_isosceles.json",   "renders_isosceles",      "isosceles",      "isosceles"),
    "random":      ("triangle_subset_random.json",      "renders_randomtriangle", "randomtriangle", "random triangle"),
}
VIEWS_FILE           = ROOT / "valid_triangle_views.json"
RESULTS_DIR          = ROOT / "results_triangle_final_gpt_astra_blender3d"
FRAMES_ROOT          = ROOT / "active_output_triangle_final_gpt_astra_blender3d"
RESULT_FILE          = "gpt3d_triangle_answer.json"
VALID_ANSWERS        = {"equilateral", "isosceles", "random triangle"}
MAX_STEPS            = 30
CONFIDENCE_THRESHOLD = 0.8
ROBOT                = "R1"
MOVE_STEP            = 0.5          # m
TURN_STEP            = 15.0         # deg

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
    import torch as th
    import yaml
    config = yaml.safe_load(open(os.path.join(og.example_config_path, f"{robot.lower()}_primitives.yaml")))
    config["scene"]["scene_model"] = scene_name
    config["scene"]["not_load_object_categories"] = ["ceilings", "carpet", "walls"]
    config["scene"]["load_room_instances"] = [room_name]
    config["objects"] = []
    for k, m in objects_meta.items():
        s = m.get("scale", 1.0)
        config["objects"].append({"type": "DatasetObject", "name": k, "category": m["category"],
                                  "model": m["model"], "scale": [s, s, s] if isinstance(s, (int, float)) else s,
                                  "position": m["position"], "orientation": m["quaternion_xyzw"]})
    env = og.Environment(configs=config)
    for _ in range(100): og.sim.step()
    for k, m in objects_meta.items():
        obj = env.scene.object_registry("name", k)
        if obj is None:
            print(f"  [warn] object '{k}' not found")
            continue
        obj.set_position_orientation(position=th.tensor(m["position"], dtype=th.float32),
                                     orientation=th.tensor(m["quaternion_xyzw"], dtype=th.float32))
    for _ in range(10): og.sim.render()
    return env

# ══════════════════════════════════════════════════════════════════════════════
# 3. MODEL ACCESS: one fresh `codex exec` per call (hanyin lang/route/gpt.py::_chat_codex)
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

def readback_to_graph(rb, target_objects):
    graph = {"objects": {}, "distances": {}, "found": [], "missing": []}
    for obj in target_objects:
        info = (rb.get("targets") or {}).get(obj)
        if info and info.get("aabb"):
            graph["objects"][obj] = info["aabb"]
            graph["found"].append(obj)
        else:
            graph["missing"].append(obj)
    f = graph["found"]
    for i in range(len(f)):
        for j in range(i + 1, len(f)):
            a, b = np.array(graph["objects"][f[i]]["center"]), np.array(graph["objects"][f[j]]["center"])
            graph["distances"][f"{f[i]}--{f[j]}"] = round(float(np.linalg.norm(a - b)), 4)
    return graph

def empty_graph(target_objects):
    return {"objects": {}, "distances": {}, "found": [], "missing": list(target_objects)}

def scene_graph_to_text(graph):
    """Same format as active_explorer_vggt_triangle.py."""
    lines = ["3D Scene Graph (world coordinates, reconstructed from all views so far):"]
    for obj, bbox in graph["objects"].items():
        lines.append(f"  {obj}: center={[round(x, 3) for x in bbox['center']]}, size={[round(x, 3) for x in bbox['size']]}")
    if graph["distances"]:
        lines.append("Pairwise distances between object centers:")
        for pair, dist in graph["distances"].items():
            lines.append(f"  {pair}: {dist:.4f} units")
    if graph["missing"]:
        lines.append(f"Objects not yet detected in 3D: {graph['missing']}")
    return "\n".join(lines)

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
            raw, meta = chat_codex([{"role": "system", "content": system}, {"role": "user", "content": content}], codex)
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
# 5. DECISION (VGGT explorer's prompt and user content, verbatim)
# ══════════════════════════════════════════════════════════════════════════════
def build_decision_prompt(obj1, obj2, obj3, threshold):
    return (
        f"You are an embodied spatial reasoning expert. "
        f"TASK: Determine if the {obj1}, {obj2} and {obj3} form an equilateral triangle, "
        f"an isosceles triangle, or a random triangle on the floor.\n\n"
        "DEFINITIONS:\n"
        "  - equilateral: all three distances between objects are equal.\n"
        "  - isosceles: exactly two distances are equal.\n"
        "  - random triangle: all three distances are different.\n\n"
        "You will receive the current camera image AND a 3D scene graph built from "
        "all images captured so far. The scene graph contains reconstructed object "
        "positions and pairwise distances -- use these distances as primary evidence.\n\n"
        "STRICT RULES:\n"
        "1. Prioritize the 3D pairwise distances when available. "
        "If all 3 objects are detected, trust the distances.\n"
        "2. If objects are missing from the scene graph, explore to find them.\n"
        "3. A top-down view ('move_up' + 'turn_down') helps confirm positions visually.\n"
        "4. For two distances to be considered equal, the difference must be small.\n"
        "5. JSON ONLY:\n"
        '   {"action": "<name>", "reasoning": "<str>", '
        '"answer": "equilateral" or "isosceles" or "random triangle", "confidence": <float>}\n'
        f"Confidence threshold to stop: {threshold}.\n"
        "Available actions: move_forward/backward/left/right/up/down, turn_left/right/up/down."
    )

def query_decision(codex, image_path, obj1, obj2, obj3, step, history, threshold, scene_graph_text):
    content = [image_part(image_path), {"type": "text", "text": (
        f"{scene_graph_text}\n\n"
        f"CURRENT VIEW (Step {step}/{len(history)+1}). "
        f"Previous actions: {[h['action'] for h in history[-5:]]}\n"
        f"Do the {obj1}, {obj2} and {obj3} form an equilateral, isosceles, or random triangle?")}]
    raw, meta = chat_codex([{"role": "system", "content": build_decision_prompt(obj1, obj2, obj3, threshold)},
                            {"role": "user", "content": content}], codex)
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

def resolve_final_answer(history):
    for entry in reversed(history):
        ans = str(entry.get("answer", "")).strip().lower()
        if ans in VALID_ANSWERS:
            return ans, ans, "most_recent_valid", entry["step"]
    return "not sure", "not sure", "all_not_sure", -1

# ══════════════════════════════════════════════════════════════════════════════
# 6. SCORING HELPERS (analysis only; never shown to the model)
# ══════════════════════════════════════════════════════════════════════════════
def gt_side_lengths(objects_meta, names):
    keys, out = ["obj1", "obj2", "obj3"], {}
    for i in range(3):
        for j in range(i + 1, 3):
            pa, pb = objects_meta[keys[i]]["position"], objects_meta[keys[j]]["position"]
            out[f"{names[i]}--{names[j]}"] = {"xy": round(math.dist(pa[:2], pb[:2]), 4), "3d": round(math.dist(pa, pb), 4)}
    return out

def recon_eval(graph, gt):
    """Scale-free shape error: side lengths normalised by their mean, reconstruction vs GT."""
    pairs = list(gt.keys())
    if any(p not in graph["distances"] for p in pairs):
        return {"complete": False}
    r = np.array([graph["distances"][p] for p in pairs])
    g = np.array([gt[p]["3d"] for p in pairs])
    if r.mean() <= 0:
        return {"complete": False}
    rn, gn = r / r.mean(), g / g.mean()
    return {"complete": True, "scale_ratio": round(float(r.mean() / g.mean()), 3),
            "norm_sides_recon": [round(float(x), 3) for x in rn], "norm_sides_gt": [round(float(x), 3) for x in gn],
            "shape_err_mean_abs": round(float(np.abs(rn - gn).mean()), 4)}

def print_graph(graph, gt):
    print(f"  [graph] found={graph['found']} missing={graph['missing']}")
    for pair, dist in graph["distances"].items():
        print(f"    {pair}: {dist:.4f}   (gt {gt.get(pair, {}).get('3d')})")
    ev = recon_eval(graph, gt)
    if ev.get("complete"):
        print(f"    shape_err={ev['shape_err_mean_abs']}  scale_ratio={ev['scale_ratio']}")

# ══════════════════════════════════════════════════════════════════════════════
# 7. ONE ENTRY (runs in its own process)
# ══════════════════════════════════════════════════════════════════════════════
def run_entry(args):
    global og
    meta = json.load(open(args.metadata))
    scene_name, room_name, run_idx = meta["scene"], meta["room"], meta.get("run_idx", 0)
    objects_meta, camera_poses = meta.get("objects", {}), meta.get("camera_poses", {})
    obj1, obj2, obj3 = (objects_meta.get(k, {}).get("category", f"object {i}").replace("_", " ")
                        for i, k in enumerate(("obj1", "obj2", "obj3"), 1))
    target_objects = [obj1, obj2, obj3]
    gt = gt_side_lengths(objects_meta, target_objects)

    # model + Blender checked before the scene loads
    codex_bin, codex_version = find_codex(args.codex_bin)
    blender_bin = find_blender(args.blender_bin)
    env = subscription_env(os.path.expanduser(args.codex_home))
    codex_recon    = {"bin": codex_bin, "model": MODEL, "effort": RECON_EFFORT, "env": env}
    codex_decision = {"bin": codex_bin, "model": MODEL, "effort": DECISION_EFFORT, "env": env}
    print(f"[gpt] transport=codex  {codex_version}  model={MODEL}  recon_effort={RECON_EFFORT}  "
          f"decision_effort={DECISION_EFFORT}  recon_rounds={RECON_ROUNDS}  blender={blender_bin}", flush=True)
    check_login(codex_bin, env)

    if not camera_poses:
        print("[skip] no camera_poses in metadata"); sys.exit(0)
    floor = {k: v for k, v in camera_poses.items() if v.get("position", [0, 0, 0])[2] < 0.1}
    if args.init_view in floor:
        init_view = args.init_view
    else:
        init_view = next(iter(floor)) if floor else next(iter(camera_poses))
        print(f"  [info] using fallback init_view: {init_view}")
    pos = np.array(camera_poses[init_view]["position"], dtype=float)
    quat = np.array(camera_poses[init_view]["quaternion_xyzw"], dtype=float)

    # skip finished entries
    meta_dir = Path(args.metadata).parent
    out_dir = Path(args.results_dir) / os.path.relpath(str(meta_dir), str(meta_dir.parent.parent))
    out_path = out_dir / RESULT_FILE
    if out_path.exists():
        try:
            if str(json.load(open(out_path)).get("answer", "")).strip().lower() in VALID_ANSWERS:
                print(f"[skip] already done: {out_path}"); sys.exit(0)
        except Exception as e:
            print(f"[rerun] could not read existing ({e}), rerunning.")
    img_out_dir = Path(args.frames_root) / f"{scene_name}_{room_name}_{run_idx}"
    img_out_dir.mkdir(parents=True, exist_ok=True)
    recon_dir = (out_dir / "recon").resolve()
    recon_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*70}\n  Scene: {scene_name}  Room: {room_name}\n  Objects: {target_objects}\n"
          f"  Ground truth: {args.ground_truth}  Init view: {init_view}\n  Reconstructions -> {recon_dir}\n{'='*70}\n")

    # simulator
    import omnigibson as _og
    from omnigibson.macros import gm
    og = _og
    gm.ENABLE_FLATCACHE, gm.USE_GPU_DYNAMICS = False, False
    gm.ENABLE_OBJECT_STATES, gm.ENABLE_TRANSITION_RULES = True, False
    load_scene(scene_name, room_name, objects_meta, ROBOT)
    set_camera(pos, quat)

    # active loop
    history, captured, final_answer, graph, prev_code, sim_cams = [], [], None, None, None, {}
    for step in range(1, MAX_STEPS + 1):
        set_camera(pos, quat)
        print(f"\n[Step {step}/{MAX_STEPS}]  pos={pos.round(3)}")
        img_path = capture_image(str(img_out_dir / f"step_{step:03d}.png"))
        captured.append(img_path)
        sim_cams[img_path] = {"position": pos.tolist(), "quaternion_xyzw": quat.tolist()}

        # reconstruct
        views = recon_subset(captured, RECON_MAX_IMAGES)
        step_dir = recon_dir / f"step_{step:03d}"
        print(f"  [3D] GPT Blender reconstruction from {len(views)} image(s), {RECON_ROUNDS} round(s) ...")
        new_graph, code, recon_rec = reconstruct(views, target_objects, codex_recon, step_dir, prev_code,
                                                 RECON_ROUNDS, blender_bin, gt)
        if new_graph is not None:
            graph, prev_code, fallback = new_graph, code, None
        elif graph is not None:
            fallback = "previous_step"
            print("  [3D] no usable scene this step -- keeping the previous step's scene graph")
        else:
            graph, fallback = empty_graph(target_objects), "empty"
            print("  [3D] no usable scene -- using an empty scene graph")
        graph_text = scene_graph_to_text(graph)
        print_graph(graph, gt)
        summary_path = save_step_summary(step_dir, step, views, target_objects, graph, graph_text, recon_rec,
                                         fallback, gt, [sim_cams[p] for p in views])

        # decide
        result = query_decision(codex_decision, img_path, obj1, obj2, obj3, step, history, CONFIDENCE_THRESHOLD, graph_text)
        action, answer = str(result.get("action", "move_forward")), str(result.get("answer", "not sure"))
        confidence, reasoning = result.get("confidence", 0.0), result.get("reasoning", "")
        print(f"  GPT -> action={action!r}  answer={answer!r}  conf={confidence:.2f}")
        history.append({
            "step": step, "action": action, "answer": answer, "confidence": confidence, "reasoning": reasoning,
            "image": f"step_{step:03d}.png", "camera": sim_cams[img_path], "scene_graph": graph,
            "recon_fallback": fallback,
            "recon": {k: recon_rec[k] for k in ("n_images", "final_round", "usage", "seconds", "commands", "errors")},
            "recon_summary": summary_path, "recon_eval": recon_eval(graph, gt),
            "decision": {"raw": result.get("_raw"), "usage": result["_meta"].get("usage"),
                         "seconds": result["_meta"].get("seconds"), "commands": result["_meta"].get("commands") or []},
        })

        conclusive = answer.strip().lower() in VALID_ANSWERS and confidence >= CONFIDENCE_THRESHOLD
        if action == "<end>" or conclusive or step == MAX_STEPS:
            reason = ("<end> action" if action == "<end>" else
                      f"confidence {confidence:.2f} >= {CONFIDENCE_THRESHOLD}" if conclusive else "max steps reached")
            resolved, raw, src, src_step = resolve_final_answer(history)
            final_answer = {"answer": resolved, "answer_raw": raw, "answer_source": src, "answer_step": src_step,
                            "confidence": confidence, "steps": step, "stopped_by": reason,
                            "reasoning": "All steps returned no valid answer." if src == "all_not_sure"
                                         else history[src_step - 1]["reasoning"]}
            print(f"\n  FINAL: {resolved.upper()}  ({reason})")
            break
        pos, quat = apply_action(pos, quat, action)
        time.sleep(1.0)

    # save
    final_ans = final_answer["answer"].strip().lower()
    correct = (final_ans == args.ground_truth) if final_ans in VALID_ANSWERS else None
    recon_recs, decision_recs = [h["recon"] for h in history], [h["decision"] for h in history]
    commands = [c for r in recon_recs + decision_recs for c in (r.get("commands") or [])]
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "scene": scene_name, "room": room_name, "obj1": obj1, "obj2": obj2, "obj3": obj3,
            "answer": final_ans, **{k: final_answer[k] for k in ("answer_raw", "answer_source", "answer_step",
                                                                 "confidence", "reasoning", "steps", "stopped_by")},
            "correct": correct, "ground_truth": args.ground_truth,
            "question": f"Do the {obj1}, {obj2} and {obj3} form an equilateral triangle, an isosceles triangle "
                        f"or a random triangle?",
            "init_view": init_view, "method": "gpt_blender_code_reconstruction", "model": MODEL,
            "recon_effort": RECON_EFFORT, "decision_effort": DECISION_EFFORT, "recon_rounds": RECON_ROUNDS,
            "recon_max_images": RECON_MAX_IMAGES, "transport": "codex", "codex_version": codex_version,
            "valid": not commands, "final_graph": graph, "final_recon_eval": recon_eval(graph, gt),
            "gt_side_lengths": gt,
            "recon_errors": sum(r.get("errors") or 0 for r in recon_recs),
            "recon_fallbacks": sum(1 for h in history if h["recon_fallback"]),
            "tokens": {"recon": sum_usage(recon_recs), "decision": sum_usage(decision_recs)},
            "seconds": {"recon": round(sum(r.get("seconds") or 0 for r in recon_recs), 1),
                        "decision": round(sum(r.get("seconds") or 0 for r in decision_recs), 1)},
            "frames_dir": str(img_out_dir), "recon_dir": str(recon_dir), "history": history,
        }, f, indent=2)
    sym = "✓" if correct is True else ("✗" if correct is False else "?")
    print(f"[result] {final_ans}  {sym}  valid={not commands}  -> {out_path}")
    og.shutdown()                                        # exits the process

# ══════════════════════════════════════════════════════════════════════════════
# 8. ALL ENTRIES (driver: one subprocess per entry, resumable)
# ══════════════════════════════════════════════════════════════════════════════
def build_entries(categories):
    """[(category, dataset, ground truth, metadata path, init view)] in the fixed order
    equilateral -> isosceles -> random; init view = first valid view, else 1.png."""
    views = json.load(open(VIEWS_FILE))
    entries = []
    for cat in categories:
        subset, renders, dataset, gt = CATEGORIES[cat]
        by_key = {(e["scene"], e["room"]): e for e in views.get(dataset, [])}
        for e in json.load(open(ROOT / subset)):
            meta = ROOT / renders / e["scene"] / e["room"] / "metadata.json"
            if not meta.exists():
                print(f"  [warn] metadata not found: {meta}", file=sys.stderr)
                continue
            v = by_key.get((e["scene"], e["room"]))
            entries.append((cat, dataset, gt, str(meta), (v["views"][0] + ".png") if v and v.get("views") else "1.png"))
    return entries

LOG_FILTER = re.compile(r"^\[|^  (GPT|FINAL|\[warn\]|\[codex|\[info\]|\[3D\]|\[graph\])|^    ([a-z].*--|shape_err)"
                        r"|^ERROR|Traceback|Error:")

def run_all(args):
    entries = build_entries(args.categories)
    if args.list:
        for i, (cat, dataset, gt, meta, iv) in enumerate(entries):
            print(f"{i:04d}  {cat:<11}  {os.path.relpath(meta, ROOT)}  init_view={iv}")
        print(f"{len(entries)} entries")
        return
    run = entries[:args.limit] if args.limit else entries
    results_dir = Path(args.results_dir)
    log_dir = results_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"Found {len(entries)} entries; running {len(run)}   model={MODEL}  recon_rounds={RECON_ROUNDS}\n"
          f"results: {results_dir}   logs: {log_dir}\n")
    for i, (cat, dataset, gt, meta, init_view) in enumerate(run):
        rel = os.path.relpath(str(Path(meta).parent), str(Path(meta).parent.parent.parent))
        log_file = log_dir / f"{i:04d}_{dataset}_{rel.replace('/', '_')}.log"
        print(f"[{i+1}/{len(run)}] [{dataset}/{gt}] {os.path.relpath(meta, ROOT)}  (init_view={init_view})  log={log_file}")
        cmd = [sys.executable, str(Path(__file__).resolve()), "--entry", "--metadata", meta, "--ground_truth", gt,
               "--init_view", init_view, "--results_dir", str(results_dir / dataset), "--frames_root", args.frames_root,
               "--codex_home", args.codex_home]
        if args.codex_bin:   cmd += ["--codex_bin", args.codex_bin]
        if args.blender_bin: cmd += ["--blender_bin", args.blender_bin]
        with open(log_file, "w") as lf:
            proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    env={**os.environ, "PYTHONUNBUFFERED": "1"})
            for line in proc.stdout:
                lf.write(line)
                if LOG_FILTER.search(line):
                    print(line, end="", flush=True)
            code = proc.wait()
        if code == FATAL_EXIT_CODE:
            print("[abort] codex login / binary / Blender problem (see above) -- finished entries are kept.")
            sys.exit(FATAL_EXIT_CODE)
        if code != 0:
            print(f"  [error] exit={code} (see {log_file})")
        summarize(results_dir, run[:i + 1], quiet=True)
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
    p = argparse.ArgumentParser(description="Final experiment: GPT-6 Astra Blender-code 3D reconstruction, "
                                            "active triangle exploration, all scenes.")
    p.add_argument("--categories", nargs="+", choices=list(CATEGORIES), default=list(CATEGORIES))
    p.add_argument("--limit", type=int, default=0, help="run only the first N entries (0 = all)")
    p.add_argument("--list", action="store_true", help="print the entry list and exit")
    p.add_argument("--results_dir", default=str(RESULTS_DIR))
    p.add_argument("--frames_root", default=str(FRAMES_ROOT))
    p.add_argument("--codex_home", default=os.environ.get("CODEX_HOME") or os.path.expanduser("~/.codex"))
    p.add_argument("--codex_bin", default=None)
    p.add_argument("--blender_bin", default=None)
    # internal: one entry per process
    p.add_argument("--entry", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--metadata", help=argparse.SUPPRESS)
    p.add_argument("--ground_truth", choices=sorted(VALID_ANSWERS), help=argparse.SUPPRESS)
    p.add_argument("--init_view", default=None, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.entry:
        run_entry(args)
    else:
        run_all(args)


if __name__ == "__main__":
    main()
