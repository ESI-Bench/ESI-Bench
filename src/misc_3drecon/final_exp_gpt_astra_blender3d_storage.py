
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
CATEGORIES = {   # key: renders dir (single: criterion null in the subset; multi: criterion_k)
    "single": "renders_storage_final",
    "multi":  "renders_storage_multi_final",
}
SUBSET_FILE          = ROOT / "storage_subset_40.json"
VIEWS_SINGLE         = ROOT / "all_visible_views_storage.json"
VIEWS_MULTI          = ROOT / "all_visible_views_storage_multi.json"
RESULTS_DIR          = ROOT / "results_storage_final_gpt_astra_blender3d"
FRAMES_ROOT          = ROOT / "active_output_storage_final_gpt_astra_blender3d"
RESULT_FILE          = "gpt3d_storage_answer.json"
MAX_STEPS            = 30
CONFIDENCE_THRESHOLD = 0.8
ROBOT                = "R1"
SQUARE_ORI           = [0.0, 0.0, 0.0, 1.0]
MOVE_STEP            = 0.25         # m   (vanilla storage explorers)
TURN_STEP            = 15.0         # deg
SIZE_ORDER           = ["small", "fit", "big"]
CRITERION_EXTRAS = {
    "criterion_1": [],
    "criterion_2": ["extra1"],
    "criterion_3": ["extra2"],
    "criterion_4": ["extra1", "extra2"],
    "criterion_5": ["extra2", "extra3"],
    "criterion_6": ["extra1", "extra3"],
    "criterion_7": ["extra1", "extra2", "extra3"],
}
META_TARGET = {"containee": "fit", "extra1": "big", "extra2": "big", "extra3": "small"}   # multi metadata GT
MOVES = ["move_forward", "move_backward", "move_left", "move_right",
         "move_up", "move_down", "turn_left", "turn_right", "turn_up", "turn_down"]
AG_JOINT_PRIM = None                # grasp joint handle
CONTAINER_NAMES = set()             # display names of the containers of the current entry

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
# 2. SIMULATOR: camera, actions, physics helpers (vanilla storage explorers)
# ══════════════════════════════════════════════════════════════════════════════
def capture_image(path):
    for _ in range(10): og.sim.render()
    img = og.sim._viewer_camera.get_obs()[0]["rgb"].cpu().numpy()[:,:,:3].astype(np.uint8)
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return img


def set_camera(eye, quat):
    og.sim._viewer_camera.set_position_orientation(np.array(eye, float), np.array(quat, float))
    for _ in range(5): og.sim.render()


def get_aabb(obj):
    bmin, bmax = [x.cpu().numpy() for x in obj.aabb]
    return bmin, bmax


def is_inside(small_obj, cont_obj) -> bool:
    s_min, s_max = get_aabb(small_obj)
    c_min, c_max = get_aabb(cont_obj)
    TOL = 0.05
    xy = (s_min[0] >= c_min[0]-TOL and s_max[0] <= c_max[0]+TOL and
          s_min[1] >= c_min[1]-TOL and s_max[1] <= c_max[1]+TOL)
    z  = s_min[2] < c_max[2] - 0.05
    return bool(xy and z)


def container_display_names_single(sub_metas):
    """sub_metas: {ft: sub_metadata_dict}   (active_explorer_storage_gemini.py)"""
    cats = {ft: m["container_cat"].replace("_"," ") for ft, m in sub_metas.items()}
    seen = {}
    for ft, cat in cats.items(): seen.setdefault(cat, []).append(ft)
    display = {}
    for ft, cat in cats.items():
        if len(seen[cat]) > 1:
            size = "small" if ft == "small" else "medium" if ft == "fit" else "large"
            display[ft] = f"{size} {cat}"
        else:
            display[ft] = cat
    return display


def container_display_names_multi(containers_meta):
    """(active_explorer_storage_multi_gpt.py)"""
    cats = {k: v["cat"].replace("_"," ") for k,v in containers_meta.items()}
    if len(set(cats.values())) == 1:
        return {"fit":"medium container","big":"large container","small":"small container"}
    seen = {}
    for ft,cat in cats.items(): seen.setdefault(cat,[]).append(ft)
    display = {}
    for ft,cat in cats.items():
        if len(seen[cat]) > 1:
            display[ft] = f"{cat} ({'medium' if ft=='fit' else 'large' if ft=='big' else 'small'})"
        else:
            display[ft] = cat
    return display


def rotate_vec(v, quat_xyzw):
    return Rotation.from_quat(quat_xyzw).apply(v)


def apply_action(pos, quat, action):
    pos = np.array(pos, float); quat = list(quat)
    forward = rotate_vec(np.array([0., 1., 0.]), quat)
    right   = rotate_vec(np.array([1., 0., 0.]), quat)
    def flat(v):
        v = v.copy(); v[2] = 0.
        n = np.linalg.norm(v)
        return v / n if n > 1e-9 else v
    MOVE = MOVE_STEP; TURN = TURN_STEP
    if   action == "move_forward":  pos += flat(forward) * MOVE
    elif action == "move_backward": pos -= flat(forward) * MOVE
    elif action == "move_right":    pos += flat(right)   * MOVE
    elif action == "move_left":     pos -= flat(right)   * MOVE
    elif action == "move_up":       pos[2] += MOVE
    elif action == "move_down":     pos[2] = max(0.01, pos[2] - MOVE)
    elif action == "turn_left":
        d = Rotation.from_rotvec([0, 0,  np.radians(TURN)])
        quat = (d * Rotation.from_quat(quat)).as_quat().tolist()
    elif action == "turn_right":
        d = Rotation.from_rotvec([0, 0, -np.radians(TURN)])
        quat = (d * Rotation.from_quat(quat)).as_quat().tolist()
    elif action == "turn_up":
        axis = rotate_vec(np.array([1., 0., 0.]), quat)
        d = Rotation.from_rotvec(axis *  np.radians(TURN))
        quat = (d * Rotation.from_quat(quat)).as_quat().tolist()
    elif action == "turn_down":
        axis = rotate_vec(np.array([1., 0., 0.]), quat)
        d = Rotation.from_rotvec(axis * -np.radians(TURN))
        quat = (d * Rotation.from_quat(quat)).as_quat().tolist()
    return pos.tolist(), quat


def find_eye_camera_key(robot) -> str:
    for key in robot._sensors:
        if "eyes:Camera:0" in key:
            return key
    return ""


def mock_grasp(robot, obj) -> bool:
    global AG_JOINT_PRIM
    from omnigibson.utils.usd_utils import create_joint
    grasp_point = robot.get_eef_position(robot.default_arm)
    obj.visual_only = True
    obj.set_position_orientation(grasp_point, [0., 0., 0., 1.])
    obj.keep_still()
    og.sim.step()
    joint_prim_path = f"{robot.eef_links[robot.default_arm].prim_path}/ag_constraint"
    AG_JOINT_PRIM = create_joint(
        prim_path=joint_prim_path, joint_type="FixedJoint",
        body0=robot.eef_links[robot.default_arm].prim_path,
        body1=obj.root_link.prim_path,
        enabled=True, exclude_from_articulation=True,
    )
    for _ in range(10): og.sim.step()
    print(f"  [grasp] Grasped {obj.name}")
    return True


def mock_release(obj):
    global AG_JOINT_PRIM
    from omnigibson.utils.usd_utils import delete_or_deactivate_prim
    if AG_JOINT_PRIM is not None:
        delete_or_deactivate_prim(str(AG_JOINT_PRIM.GetPrimPath()))
        AG_JOINT_PRIM = None
    obj.set_position_orientation([100., 100., 100.], [0., 0., 0., 1.])
    obj.visual_only = False
    obj.keep_still()
    for _ in range(10): og.sim.step()
    print(f"  [release] Released {obj.name}")


def capture_robot_eye(robot, eye_camera_key: str, path: str):
    for _ in range(5): og.sim.render()
    img = robot._sensors[eye_camera_key].get_obs()[0]["rgb"].cpu().numpy()[:,:,:3].astype(np.uint8)
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print(f"  [robot_eye] {path}")


def check_physical_state_single(scene, containee_name, all_cont_names):
    obj = scene.object_registry("name", containee_name)
    if obj is None: return None
    for cont_name in all_cont_names:
        cont = scene.object_registry("name", cont_name)
        if cont and is_inside(obj, cont):
            return cont_name
    return None


def check_physical_state_multi(scene, criterion_obj_names, all_cont_names):
    """
    Check which objects are currently inside which containers.
    Returns dict {obj_name: cont_name} for objects that ARE inside something,
    or None for each if not inside anything.
    """
    state = {}
    for obj_name in criterion_obj_names:
        obj = scene.object_registry("name", obj_name)
        if obj is None:
            state[obj_name] = None
            continue
        found = None
        for cont_name in all_cont_names:
            cont = scene.object_registry("name", cont_name)
            if cont and is_inside(obj, cont):
                found = cont_name
                break
        state[obj_name] = found
    return state


def state_is_complete(state):
    """All objects in criterion are inside some container."""
    return all(v is not None for v in state.values())


def parse_answer_single(ans, cont_disp_to_name):
    if not ans or ans.lower().strip().startswith("unsure"):
        return None
    for disp, name in sorted(cont_disp_to_name.items(), key=lambda x: -len(x[0])):
        if disp.lower() in ans.lower():
            return name
    return None


def parse_answer_multi(ans, obj_disp_to_name, cont_disp_to_name):
    """
    Parse 'obj1 in container1; obj2 in container2' (direct answer string from JSON).
    Returns {obj_name: cont_name} or None if unsure/unparseable.
    """
    if not ans or ans.lower().strip().startswith("unsure"):
        return None

    parsed = {}
    for part in ans.split(";"):
        part = part.strip().lower()
        matched_obj = matched_cont = None
        for disp, name in sorted(obj_disp_to_name.items(), key=lambda x: -len(x[0])):
            if disp.lower() in part:
                matched_obj = name; break
        for disp, name in sorted(cont_disp_to_name.items(), key=lambda x: -len(x[0])):
            if disp.lower() in part:
                matched_cont = name; break
        if matched_obj and matched_cont:
            parsed[matched_obj] = matched_cont
    return parsed if parsed else None


def answer_matches(parsed, gt_answers):
    """True if parsed matches any GT answer dict exactly."""
    for gt in gt_answers:
        if all(parsed.get(k) == v for k,v in gt.items()):
            return True
    return False


def load_task(category, task_path, criterion, view_index):
    """Metadata only (no simulator): objects, containers, display names, ground truth, start view."""
    t = {"category": category, "criterion": criterion, "view_index": view_index}
    if category == "single":                              # active_explorer_storage_gemini.py
        sub_metas = {}
        for d in os.listdir(task_path):
            meta_path = os.path.join(task_path, d, "metadata.json")
            if not os.path.exists(meta_path): continue
            with open(meta_path) as f:
                sub = json.load(f)
            ft = sub.get("fit_check")
            if ft:
                sub_metas[ft] = sub
        if not sub_metas:
            raise SystemExit(f"[ERROR] No sub-folder metadata found in {task_path}")
        ref = next(iter(sub_metas.values()))
        containee_scale = ref["containee_scale"]
        if isinstance(containee_scale, (int, float)):
            containee_scale = [containee_scale, containee_scale, containee_scale]
        gt_ft = gt_cont_name = None
        for ft in SIZE_ORDER:
            if ft not in sub_metas: continue
            if sub_metas[ft].get("inside_check", False):
                gt_ft, gt_cont_name = ft, f"obj_container_{sub_metas[ft]['container_idx']}"
                break
        disp = container_display_names_single(sub_metas)
        cont_disp = {f"obj_container_{sub_metas[ft]['container_idx']}": disp[ft] for ft in sub_metas}
        objects_cfg = [{"type":"DatasetObject","name":"obj_containee",
                        "category":ref["containee_cat"],"model":ref["containee_model"],
                        "position":[150.,100.,100.],"orientation":SQUARE_ORI,"scale":containee_scale}]
        for ft, sub in sub_metas.items():
            sc = sub["container_scale"]
            if isinstance(sc, (int, float)): sc = [sc, sc, sc]
            objects_cfg.append({"type":"DatasetObject","name":f"obj_container_{sub['container_idx']}",
                                "category":sub["container_cat"],"model":sub["container_model"],
                                "position":[170.+sub["container_idx"]*5, 100., 100.],
                                "orientation":SQUARE_ORI,"scale":sc})
        t.update(task_key=os.path.basename(os.path.normpath(task_path)), scene=ref["scene"], room=ref["room"],
                 floor_name=ref["floor_name"], initial_poses=ref["row"]["initial_poses"],
                 view_data=ref["orbital_views_before"][str(view_index)], objects_cfg=objects_cfg,
                 obj_disp={"obj_containee": ref["containee_cat"].replace("_", " ")}, cont_disp=cont_disp,
                 cont_name_to_ft={f"obj_container_{sub_metas[ft]['container_idx']}": ft for ft in sub_metas},
                 gt_ft=gt_ft, gt_cont_name=gt_cont_name, extras_to_load=[], containers_meta=None)
    else:                                                 # active_explorer_storage_multi_gpt.py
        with open(task_path) as f:
            meta = json.load(f)
        containers_meta, extras_meta = meta["containers"], meta["extras"]
        extras_to_load = CRITERION_EXTRAS.get(criterion, [])
        disp = container_display_names_multi(containers_meta)
        obj_disp = {"obj_containee": meta["containee"]["cat"].replace("_"," ")}
        for label in extras_to_load:
            if label in extras_meta:
                obj_disp[f"obj_{label}"] = extras_meta[label]["cat"].replace("_"," ")
        cont_disp = {f"obj_container_{rc['idx']}": disp[ft] for ft, rc in containers_meta.items()}
        meta_gt = {}
        for label, obj_name in [("containee","obj_containee")] + [(e,f"obj_{e}") for e in extras_to_load]:
            target_ft = META_TARGET.get(label)
            if target_ft and target_ft in containers_meta:
                meta_gt[obj_name] = f"obj_container_{containers_meta[target_ft]['idx']}"
        objects_cfg = [{"type":"DatasetObject","name":"obj_containee",
                        "category":meta["containee"]["cat"],"model":meta["containee"]["model"],
                        "position":[150.,100.,100.],"orientation":SQUARE_ORI,"scale":meta["containee"]["scale"]}]
        for label in extras_to_load:
            if label not in extras_meta: continue
            ex = extras_meta[label]
            objects_cfg.append({"type":"DatasetObject","name":f"obj_{label}",
                "category":ex["cat"],"model":ex["model"],
                "position":[155.+len(objects_cfg)*5,100.,100.],"orientation":SQUARE_ORI,
                "scale":ex["scale"]})
        for ft,rc in containers_meta.items():
            objects_cfg.append({"type":"DatasetObject","name":f"obj_container_{rc['idx']}",
                "category":rc["cat"],"model":rc["model"],
                "position":[170.+rc["idx"]*5,100.,100.],"orientation":SQUARE_ORI,
                "scale":rc["scale"]})
        t.update(task_key=Path(task_path).parent.name, scene=meta["scene"], room=meta["room"],
                 floor_name=meta["floor_name"], initial_poses=meta["row_layout"]["initial_poses"],
                 view_data=meta["orbital_views_before"][str(view_index)], objects_cfg=objects_cfg,
                 obj_disp=obj_disp, cont_disp=cont_disp, meta_gt=meta_gt, extras_to_load=extras_to_load,
                 containers_meta=containers_meta)
    t["criterion_obj_names"] = list(t["obj_disp"].keys())
    t["all_cont_names"] = list(t["cont_disp"].keys())
    t["obj_disp_to_name"] = {v: k for k, v in t["obj_disp"].items()}
    t["cont_disp_to_name"] = {v: k for k, v in t["cont_disp"].items()}
    return t


def load_scene(t, robot_name):
    """Vanilla order: config, 512x512 eye camera, eye offset, floor, seg modalities, initial poses."""
    import yaml
    import torch as th
    cfg_file = os.path.join(og.example_config_path, f"{robot_name.lower()}_primitives.yaml")
    config   = yaml.safe_load(open(cfg_file))
    config["scene"]["scene_model"]                = t["scene"]
    config["scene"]["not_load_object_categories"] = ["ceilings","carpet","walls"]
    config["scene"]["load_room_instances"]        = [t["room"]]
    config["objects"]                             = t["objects_cfg"]
    config["robots"][0]["sensor_config"]["VisionSensor"]["sensor_kwargs"]["image_height"] = 512
    config["robots"][0]["sensor_config"]["VisionSensor"]["sensor_kwargs"]["image_width"]  = 512

    env   = og.Environment(configs=config)
    scene = env.scene
    robot = env.robots[0]

    eye_camera_key = find_eye_camera_key(robot)
    if eye_camera_key:
        pos = robot._sensors[eye_camera_key].get_position()
        pos[2] -= 0.3; pos[0] += 0.05; pos[1] += 0.2
        robot._sensors[eye_camera_key].set_position(pos)
        for _ in range(100): og.sim.step()

    floor_obj = scene.object_registry("name", t["floor_name"])
    if floor_obj is None:
        print(f"[ERROR] floor {t['floor_name']} not found"); raise SystemExit(2)

    for modality in ["seg_semantic","seg_instance","seg_instance_id"]:
        og.sim._viewer_camera.add_modality(modality)
    for _ in range(100): og.sim.step()

    # Place at initial poses
    for obj_name in t["criterion_obj_names"] + t["all_cont_names"]:
        obj  = scene.object_registry("name", obj_name)
        pose = t["initial_poses"].get(obj_name)
        if obj and pose:
            obj.set_position_orientation(
                position=th.tensor(pose["position"], dtype=th.float32),
                orientation=th.tensor(pose["quaternion_xyzw"], dtype=th.float32))
            obj.keep_still()
    for _ in range(30): og.sim.step()
    return env, scene, robot, eye_camera_key


def execute_action_single(action, t, scene, robot, current_eye, current_quat):
    """active_explorer_storage_gemini.py action execution. Returns (objects_moved, eye, quat)."""
    from omnigibson.utils.object_state_utils import sample_kinematics
    containee_disp, cont_disp_to_name, cont_name_to_ft = t["obj_disp"]["obj_containee"], t["cont_disp_to_name"], t["cont_name_to_ft"]
    moved = False
    action_lower = action.lower().strip()

    if action_lower.startswith("pick up "):
        od = action_lower[len("pick up "):].strip()
        if containee_disp.lower() in od or od in containee_disp.lower():
            obj = scene.object_registry("name", "obj_containee")
            if obj:
                mock_grasp(robot, obj)
                moved = True
                print(f"  [action] {action}")

    elif action_lower.startswith("put ") and " inside " in action_lower:
        parts = action_lower[len("put "):].split(" inside ", 1)
        if len(parts) == 2:
            cd        = parts[1].strip()
            cont_name = next((n for d,n in sorted(cont_disp_to_name.items(), key=lambda x: -len(x[0]))
                              if d.lower() in cd or cd in d.lower()), None)
            if cont_name:
                obj  = scene.object_registry("name", "obj_containee")
                cont = scene.object_registry("name", cont_name)
                ft   = cont_name_to_ft.get(cont_name, "fit")
                if obj and cont:
                    mock_release(obj)
                    moved = True
                    ok = False
                    for attempt in range(30):
                        ok = sample_kinematics("onTop", obj, cont,
                                               use_last_ditch_effort=True,
                                               use_trav_map=False)
                        for _ in range(30): og.sim.step()
                        if ok and is_inside(obj, cont):
                            print(f"  [action] {action}  result=OK  attempt={attempt+1}")
                            break
                        print(f"  [action] {action}  attempt={attempt+1} failed, retrying...")
                        obj.set_position_orientation([300.,310.,100.], [0.,0.,0.,1.])
                        obj.keep_still()
                        for _ in range(5): og.sim.step()
                    else:
                        print(f"  [action] {action}  result=FAILED after 10 attempts")

    elif action_lower in MOVES:
        current_eye, current_quat = apply_action(current_eye, current_quat, action_lower)
        print(f"  [action] {action_lower}  new_eye={np.array(current_eye).round(3)}")

    else:
        print(f"  [action] unrecognized: {action!r}")
    return moved, current_eye, current_quat


def execute_action_multi(action, t, scene, robot, current_eye, current_quat, gt_answers):
    """active_explorer_storage_multi_gpt.py action execution (case-insensitive matching).
    Returns (objects_moved, eye, quat); appends discovered complete states to gt_answers."""
    from omnigibson.utils.object_state_utils import sample_kinematics
    obj_disp_to_name, cont_disp_to_name = t["obj_disp_to_name"], t["cont_disp_to_name"]
    containers_meta, extras_to_load = t["containers_meta"], t["extras_to_load"]
    criterion_obj_names, all_cont_names = t["criterion_obj_names"], t["all_cont_names"]
    moved = False
    action_lower = action.lower().strip()

    if action_lower.startswith("pick up "):
        od = action_lower[len("pick up "):].strip()
        obj_name = next((n for d,n in obj_disp_to_name.items() if d.lower() == od or d.lower().replace(" ","_") == od), None)
        if obj_name is None:
            obj_name = next((n for d,n in sorted(obj_disp_to_name.items(), key=lambda x: -len(x[0])) if d.lower() in od or od in d.lower()), None)
        if obj_name:
            obj = scene.object_registry("name", obj_name)
            if obj:
                mock_grasp(robot, obj)
                moved = True
                print(f"  [action] {action}")

    elif action_lower.startswith("put ") and " inside " in action_lower:
        parts = action_lower[len("put "):].split(" inside ", 1)
        if len(parts) == 2:
            od, cd = parts[0].strip(), parts[1].strip()
            obj_name  = next((n for d,n in obj_disp_to_name.items()  if d.lower() == od or d.lower().replace(" ","_") == od), None)
            cont_name = next((n for d,n in cont_disp_to_name.items() if d.lower() == cd or d.lower().replace(" ","_") == cd), None)
            if obj_name is None:
                obj_name  = next((n for d,n in sorted(obj_disp_to_name.items(),  key=lambda x: -len(x[0])) if d.lower() in od or od in d.lower()), None)
            if cont_name is None:
                cont_name = next((n for d,n in sorted(cont_disp_to_name.items(), key=lambda x: -len(x[0])) if d.lower() in cd or cd in d.lower()), None)
            if obj_name and cont_name:
                obj  = scene.object_registry("name", obj_name)
                cont = scene.object_registry("name", cont_name)
                cont_ft = next((ft for ft, rc in containers_meta.items()
                                if f"obj_container_{rc['idx']}" == cont_name), "fit")
                if obj and cont:
                    mock_release(obj)
                    moved = True
                    ok = False
                    if cont_ft == "small":
                        ok = sample_kinematics("onTop", obj, cont,
                                               use_last_ditch_effort=True,
                                               use_trav_map=False)
                        for _ in range(30): og.sim.step()
                        print(f"  [action] {action}  onTop result={ok}")
                    else:
                        for attempt in range(50):
                            ok = sample_kinematics("inside", obj, cont,
                                                   use_last_ditch_effort=True,
                                                   use_trav_map=False)
                            for _ in range(30): og.sim.step()
                            if ok and is_inside(obj, cont):
                                print(f"  [action] {action}  result=OK  attempt={attempt+1}")
                                break
                            print(f"  [action] {action}  attempt={attempt+1} failed, retrying...")
                        else:
                            print(f"  [action] {action}  inside failed — trying onTop")
                            ok = sample_kinematics("onTop", obj, cont,
                                                   use_last_ditch_effort=True,
                                                   use_trav_map=False)
                            for _ in range(30): og.sim.step()
                            print(f"  [action] {action}  onTop result={ok}")
                    # For 2+ objects: expand GT if all objects are now physically inside
                    if extras_to_load:
                        phys_now = check_physical_state_multi(scene, criterion_obj_names, all_cont_names)
                        if state_is_complete(phys_now):
                            new_gt = dict(phys_now)
                            if new_gt not in gt_answers:
                                gt_answers.append(new_gt)
                                print(f"  [GT expanded] {new_gt}")

    elif action_lower in MOVES:
        current_eye, current_quat = apply_action(current_eye, current_quat, action_lower)
        print(f"  [action] {action_lower}  new_eye={np.array(current_eye).round(3)}")

    else:
        print(f"  [action] unrecognized: {action!r}")
    return moved, current_eye, current_quat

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
            "analysis_only": {"gt": gt, "recon_eval": recon_eval(graph, gt), "sim_camera_poses": sim_poses},
        }, f, indent=2)
    return str(step_dir / "summary.json")

def recon_subset(images, cap):
    if not cap or len(images) <= cap:
        return list(images)
    return [images[0]] + list(images[-(cap - 1):])

# ══════════════════════════════════════════════════════════════════════════════
# 5. STORAGE TASK: scene graph, decision (vanilla prompt + 3D), scoring
# ══════════════════════════════════════════════════════════════════════════════
def box_inside(s, c, tol=0.05):
    """The vanilla is_inside test applied to two reconstructed boxes ({'min', 'max'})."""
    s_min, s_max, c_min, c_max = s["min"], s["max"], c["min"], c["max"]
    xy = (s_min[0] >= c_min[0]-tol and s_max[0] <= c_max[0]+tol and
          s_min[1] >= c_min[1]-tol and s_max[1] <= c_max[1]+tol)
    return bool(xy and s_min[2] < c_max[2] - 0.05)

def readback_to_graph(rb, target_objects):
    """Executed Blender scene -> scene graph: boxes of objects and containers, inside relation."""
    graph = {"objects": {}, "containers": {}, "found": [], "missing": [], "inside": {}}
    for name in target_objects:
        info = (rb.get("targets") or {}).get(name)
        if info and info.get("aabb"):
            graph["containers" if name in CONTAINER_NAMES else "objects"][name] = info["aabb"]
            graph["found"].append(name)
        else:
            graph["missing"].append(name)
    for o, ob in graph["objects"].items():
        graph["inside"][o] = next((c for c, cb in graph["containers"].items() if box_inside(ob, cb)), None)
    return graph

def empty_graph(target_objects):
    return {"objects": {}, "containers": {}, "found": [], "missing": list(target_objects), "inside": {}}

def scene_graph_to_text(graph, source):
    r = lambda v: [round(x, 3) for x in v]
    box = lambda n, b: f"    {n}: center={r(b['center'])}, size={r(b['size'])}, min={r(b['min'])}, max={r(b['max'])}"
    lines = [f"3D Scene Graph ({source}; meters, +Z up, floor at z = 0):"]
    if graph["objects"]:
        lines += ["  Objects:"] + [box(n, b) for n, b in graph["objects"].items()]
    if graph["containers"]:
        lines += ["  Containers:"] + [box(n, b) for n, b in graph["containers"].items()]
    if graph["inside"]:
        lines.append("  Inside (by the reconstructed bounding boxes): "
                     + "; ".join(f"{o} -> {c or 'none'}" for o, c in graph["inside"].items()))
    if graph["missing"]:
        lines.append(f"  Not detected: {graph['missing']}")
    return "\n".join(lines)

# the only addition to the vanilla system prompts
SCENE_GRAPH_PARAGRAPH = (
    "You will also receive a 3D scene graph built from a 3D reconstruction of the camera images "
    "(rebuilt from new images after objects are moved). It gives the 3D bounding box (center, size, min, max, "
    "in meters) of each object and container, and which container each object is inside according to the "
    "reconstructed boxes. The reconstruction has noise, so reason through the noise.\n\n"
)

def build_prompts_single(containee_disp, cont_disp):
    """The vanilla single-object storage explorer's prompts (active_explorer_storage_gemini.py), verbatim,
    plus one paragraph describing the 3D scene graph. Returns (system, user prompt template)."""
    cont_list_str   = "; ".join(cont_disp.values())
    action_list_str = (
        "pick up {object} | put {object} inside {container} | "
        "move_forward | move_backward | move_left | move_right | move_up | move_down | "
        "turn_left | turn_right | turn_up | turn_down"
    )

    system_instruction = (
        f"You are a spatial reasoning agent. Your goal is to determine which container the {containee_disp} best fits inside.\n\n"
        f"Object to place: {containee_disp}\n"
        f"Containers: {cont_list_str}\n\n"
        + SCENE_GRAPH_PARAGRAPH +
        f"You can pick up the object and place it into containers to physically test the fit. "
        f"The next image will show the result of your action.\n\n"
        f"CONFIDENCE RULES:\n"
        f"- An object counts as 'inside' a container if any part of it is inside and it is stable — it does NOT need to be fully submerged.\n"
        f"- An object sitting completely on top of a container (not inside at all) does NOT count.\n"
        f"- Output CONFIDENCE > 0.8 ONLY if you can clearly see the object is at least partially inside a container and stable.\n"
        f"- If unsure, keep exploring with actions.\n\n"
        f"You MUST always output valid JSON in this exact format:\n"
        f'{{"action": "<action>", "reasoning": "<description>", "answer": "<container> or unsure", "confidence": <float>}}\n\n'
        f"Available actions: {action_list_str}\n"
        f"Only use move and turn actions if you can't see objects. For most of the time you don't use them. Even if you have partial view of objects it's sufficient for reasoning. Everything is in front of you but you just don't know what it is. But if you pick it up you can see what every object is. For example, sometimes the granola box can look like a jar. "
        f"You should explore more options to find the most suitable container. For example, if the object fits in two containers, you should choose the smaller one for more efficiency. "
        f"If you see the object is completely on top upright and not tilted to be partially inside, that means it's not inside."
    )

    user_prompt = f"Current view (Step {{step}}). Which container does the {containee_disp} best fit inside?"
    return system_instruction, user_prompt

def build_prompts_multi(obj_disp, cont_disp):
    """The vanilla multi-object storage explorer's prompts (active_explorer_storage_multi_gpt.py), verbatim,
    plus one paragraph describing the 3D scene graph. Returns (system, user prompt template)."""
    obj_list_str  = "; ".join(obj_disp.values())
    cont_list_str = "; ".join(cont_disp.values())

    action_list_str = (
        "pick up {object} | put {object} inside {container} | "
        "move_forward | move_backward | move_left | move_right | move_up | move_down | "
        "turn_left | turn_right | turn_up | turn_down"
    )

    system_instruction = (
        f"You are a spatial reasoning agent. Your goal is to determine which container each object best fits inside.\n\n"
        f"Objects: {obj_list_str}\n"
        f"Containers: {cont_list_str}\n\n"
        + SCENE_GRAPH_PARAGRAPH +
        f"You can pick up objects and place them into containers to physically test the fit. "
        f"The next image will show the result of your action.\n\n"
        f"CONFIDENCE RULES:\n"
        f"- An object counts as 'inside' a container if any part of it is inside and it is stable — it does NOT need to be fully submerged.\n"
        f"- An object sitting completely on top of a container (not inside at all) does NOT count.\n"
        f"- Output CONFIDENCE > 0.8 ONLY if you can clearly see ALL objects are at least partially inside their containers and stable.\n"
        f"- If unsure, keep exploring with actions.\n\n"
        f"You MUST always output valid JSON in this exact format:\n"
        f'{{"action": "<action>", "reasoning": "<description>", "answer": "<obj1> in <container1>; <obj2> in <container2> or unsure", "confidence": <float>}}\n\n'
        f"Available actions: {action_list_str}\n"
        f"Only use move and turn actions if you can't see objects. For most of the time you don't use them. even if you have partial view of objects it's sufficient for reasoning. And you already can see everything every object in front of you. Eveything is in front of you but you just don't know what it is. But if you pick it up you can see what every object is. For example, sometimes the granola box can look like a jar."
        "You should explore more options to find a most suitable container. For example, if for two containers it or fit (or partially contain), you should choose the smaller one for more efficiency."
    )

    user_prompt = f"Current view (Step {{step}}). Which container does each object best fit inside?"
    return system_instruction, user_prompt

def query_decision(codex, frames_dir, img_path, system, user_prompt, step, history, scene_graph_text):
    """The vanilla content (every earlier image + its note, the current image, the question) with the
    scene-graph text placed before the question."""
    content = []
    for h in history:
        past_path = os.path.join(frames_dir, h["image"])
        if os.path.exists(past_path):
            content.append(image_part(past_path))
        content.append({"type": "text", "text": f"Step {h['step']} action: {h['action']} | reasoning: {h['reasoning']}"})
    content.append(image_part(img_path))
    content.append({"type": "text", "text": scene_graph_text})
    content.append({"type": "text", "text": user_prompt.format(step=step)})
    raw, meta = chat_model([{"role": "system", "content": system}, {"role": "user", "content": content}], codex)
    print(f"  [DEBUG] raw: {raw[:300]}   ({meta['seconds']}s)")
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list): parsed = parsed[0]
        if not isinstance(parsed, dict): raise ValueError("not a JSON object")
    except (json.JSONDecodeError, ValueError, IndexError):
        print("  [warn] JSON parse failed -- no action this step")
        parsed = {"action": "", "answer": "unsure", "confidence": 0.0, "reasoning": "parse error"}
    try:
        parsed["confidence"] = float(parsed.get("confidence", 0.0))
    except (TypeError, ValueError):
        parsed["confidence"] = 0.0
    for k in ("action", "answer", "reasoning"):
        parsed[k] = "" if parsed.get(k) is None else str(parsed.get(k))
    parsed["_raw"], parsed["_meta"] = raw, meta
    return parsed

def true_boxes(scene, t):
    """Analysis only: simulator bounding-box sizes of every object and container at the start."""
    out = {}
    for name, disp in {**t["obj_disp"], **t["cont_disp"]}.items():
        obj = scene.object_registry("name", name)
        if obj is not None:
            bmin, bmax = get_aabb(obj)
            out[disp] = [round(float(x), 4) for x in (bmax - bmin)]
    return out

def recon_eval(graph, gt):
    """Analysis only: reconstructed vs true longest side per object/container; inside relation vs simulator."""
    ev = {"longest_side_ratio": {}, "inside_agrees": {}}
    for name, size in (gt.get("sizes") or {}).items():
        b = graph["objects"].get(name) or graph["containers"].get(name)
        if b and max(size) > 0:
            ev["longest_side_ratio"][name] = round(max(b["size"]) / max(size), 3)
    for o, c in (gt.get("inside") or {}).items():
        if o in graph["inside"]:
            ev["inside_agrees"][o] = graph["inside"][o] == c
    return ev

def print_graph(graph, gt):
    print(f"  [graph] found={graph['found']} missing={graph['missing']}")
    ev = recon_eval(graph, gt)
    for name, ratio in ev["longest_side_ratio"].items():
        b = graph["objects"].get(name) or graph["containers"].get(name)
        print(f"    {name}: size={[round(x, 3) for x in b['size']]}  (true {gt['sizes'][name]}, longest-side ratio {ratio})")
    if graph["inside"]:
        print(f"    inside (recon): {graph['inside']}   (sim: {gt.get('inside')})")

# ══════════════════════════════════════════════════════════════════════════════
# 6. ONE ENTRY (runs in its own process)
# ══════════════════════════════════════════════════════════════════════════════
def run_entry(args):
    global og
    t = load_task(args.category, args.task_path, args.criterion, args.view_index)
    single = args.category == "single"
    obj_names, cont_names = list(t["obj_disp"].values()), list(t["cont_disp"].values())
    names = obj_names + cont_names
    CONTAINER_NAMES.clear(); CONTAINER_NAMES.update(cont_names)
    if single:
        gt_text = t["cont_disp"].get(t["gt_cont_name"], "")
    else:
        gt_answers = [t["meta_gt"]]
        gt_text = "; ".join(f"{t['obj_disp'][o]} in {t['cont_disp'][c]}" for o, c in t["meta_gt"].items())

    # model access + Blender checked before the scene loads
    blender_bin = find_blender(args.blender_bin)
    codex_recon, codex_decision, transport_info = setup_model(args)
    print(f"[blender] {blender_bin}", flush=True)

    # skip finished entries
    sub = args.criterion if not single else f"view_{args.view_index}"
    out_dir = Path(args.results_dir) / t["task_key"] / sub
    out_path = out_dir / RESULT_FILE
    if out_path.exists():
        try:
            if json.load(open(out_path)).get("final_answer"):
                print(f"[skip] already done: {out_path}"); sys.exit(0)
        except Exception as e:
            print(f"[rerun] could not read existing ({e}), rerunning.")
    frames_dir = Path(args.frames_root) / f"{t['task_key']}_{sub}"
    frames_dir.mkdir(parents=True, exist_ok=True)
    recon_dir = (out_dir / "recon").resolve()
    recon_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*70}\n  Task: {t['task_key']}  ({args.category}{'' if single else ' ' + args.criterion})  "
          f"Scene: {t['scene']}  Room: {t['room']}\n  Objects: {obj_names}  Containers: {cont_names}\n"
          f"  Ground truth: {gt_text}  Start view: {args.view_index}\n  Reconstructions -> {recon_dir}\n{'='*70}\n")

    # simulator
    import omnigibson as _og
    from omnigibson.macros import gm
    og = _og
    gm.ENABLE_FLATCACHE, gm.USE_GPU_DYNAMICS = False, False
    gm.ENABLE_OBJECT_STATES, gm.ENABLE_TRANSITION_RULES = True, False
    env, scene, robot, eye_camera_key = load_scene(t, ROBOT)
    sizes = true_boxes(scene, t)
    current_eye, current_quat = list(t["view_data"]["eye"]), list(t["view_data"]["quaternion_xyzw"])

    if single:
        system, user_prompt = build_prompts_single(t["obj_disp"]["obj_containee"], t["cont_disp"])
    else:
        system, user_prompt = build_prompts_multi(t["obj_disp"], t["cont_disp"])
    print(f"[system_instruction]\n{system}")

    # active loop
    history, step, final_answer, final_parsed, correct, confidence = [], 0, None, None, False, 0.0
    captured, graph, graph_step, prev_code, window_start, sim_cams = [], None, None, None, 1, {}
    while step < MAX_STEPS:
        step += 1
        if single:
            phys_state = check_physical_state_single(scene, "obj_containee", t["all_cont_names"])
            sim_inside = {t["obj_disp"]["obj_containee"]: t["cont_disp"].get(phys_state)}
        else:
            phys_state = check_physical_state_multi(scene, t["criterion_obj_names"], t["all_cont_names"])
            sim_inside = {t["obj_disp"][o]: t["cont_disp"].get(c) for o, c in phys_state.items()}
        print(f"[step {step}] physical state: {phys_state}")
        if step == 1 or (history and history[-1]["action"] in MOVES):
            print(f"\n[step {step}/{MAX_STEPS}] eye={np.array(current_eye).round(3)}")
            set_camera(current_eye, current_quat)
        img_path = str(frames_dir / f"step_{step:02d}.png")
        prev_action = history[-1]["action"].lower() if history else ""
        robot_eye = bool(prev_action.startswith("pick up ") and eye_camera_key)
        if robot_eye:
            capture_robot_eye(robot, eye_camera_key, img_path)
        else:
            capture_image(img_path)
            captured.append(img_path)
            sim_cams[img_path] = {"eye": list(map(float, current_eye)), "quaternion_xyzw": list(map(float, current_quat))}
        gt = {"sizes": sizes, "inside": sim_inside}           # analysis only

        # reconstruct (viewer images of the current physical state only)
        recon_rec, summary_path = None, None
        if robot_eye:
            fallback = "robot_eye_image"
            print("  [3D] robot-eye image -- not reconstructed; showing the previous scene graph")
            if graph is None:
                graph = empty_graph(names)
        else:
            views = recon_subset(captured, RECON_MAX_IMAGES)
            step_dir = recon_dir / f"step_{step:02d}"
            print(f"  [3D] GPT Blender reconstruction from {len(views)} image(s) (steps {window_start}-{step}), "
                  f"{RECON_ROUNDS} round(s) ...")
            new_graph, code, recon_rec = reconstruct(views, names, codex_recon, step_dir, prev_code,
                                                     RECON_ROUNDS, blender_bin, gt)
            if new_graph is not None:
                graph, graph_step, prev_code, fallback = new_graph, step, code, None
            elif graph is not None:
                fallback = "previous_step"
                print("  [3D] no usable scene this step -- keeping the previous scene graph")
            else:
                graph, fallback = empty_graph(names), "empty"
                print("  [3D] no usable scene -- using an empty scene graph")
        if graph_step is None:
            source = "no reconstruction available yet"
        elif graph_step == step:
            source = (f"3D reconstruction of {len(recon_subset(captured, RECON_MAX_IMAGES))} camera image(s) "
                      f"taken since step {window_start}")
        else:
            source = f"3D reconstruction from step {graph_step}, not rebuilt for this image"
        graph_text = scene_graph_to_text(graph, source)
        print_graph(graph, gt)
        if recon_rec is not None:
            summary_path = save_step_summary(step_dir, step, views, names, graph, graph_text, recon_rec,
                                             fallback, gt, [sim_cams[p] for p in views])

        # decide
        result = query_decision(codex_decision, str(frames_dir), img_path, system, user_prompt, step, history,
                                graph_text)
        action, reasoning, answer = result.get("action", ""), result.get("reasoning", ""), result.get("answer", "unsure")
        confidence = result["confidence"]
        print(f"  GPT -> action={action!r}  answer={answer!r}  conf={confidence:.2f}")
        print(f"  Reasoning: {reasoning}")
        extra = {"robot_eye_image": robot_eye, "scene_graph": graph, "scene_graph_source": source,
                 "recon_fallback": fallback, "recon_summary": summary_path, "recon_eval": recon_eval(graph, gt),
                 "recon": ({k: recon_rec[k] for k in ("n_images", "final_round", "usage", "seconds", "commands", "errors")}
                           if recon_rec else None),
                 "decision": {"raw": result.get("_raw"), "usage": result["_meta"].get("usage"),
                              "seconds": result["_meta"].get("seconds"), "commands": result["_meta"].get("commands") or []}}

        # answer (vanilla): the last answer naming container(s) counts; stop if confidence > threshold
        if answer.strip().lower() != "unsure":
            parsed = (parse_answer_single(answer, t["cont_disp_to_name"]) if single
                      else parse_answer_multi(answer, t["obj_disp_to_name"], t["cont_disp_to_name"]))
            if parsed is not None:
                final_answer, final_parsed = answer, parsed
                correct = (parsed == t["gt_cont_name"]) if single else answer_matches(parsed, gt_answers)
                print(f"  [answer parsed] {parsed}  correct={correct}")
                if confidence > CONFIDENCE_THRESHOLD:
                    history.append({"step": step, "image": os.path.basename(img_path), "action": "answer",
                                    "reasoning": reasoning, "answer": answer, "confidence": confidence,
                                    "physical_state": phys_state, "requested_action": action, **extra})
                    print(f"\n  FINAL: {answer}  (confidence {confidence:.2f} > {CONFIDENCE_THRESHOLD})")
                    break
                elif correct:
                    print(f"  [correct but confidence {confidence:.2f} < threshold {CONFIDENCE_THRESHOLD} — continuing]")

        # act (vanilla)
        if single:
            moved, current_eye, current_quat = execute_action_single(action, t, scene, robot, current_eye, current_quat)
        else:
            moved, current_eye, current_quat = execute_action_multi(action, t, scene, robot, current_eye, current_quat,
                                                                    gt_answers)
        if moved:                                # new physical state: the next reconstruction starts over
            captured, prev_code, window_start = [], None, step + 1
        history.append({"step": step, "image": os.path.basename(img_path), "action": action,
                        "reasoning": reasoning, "answer": answer, "confidence": confidence,
                        "physical_state": phys_state, "objects_moved": moved, **extra})
        time.sleep(1.0)

    # save
    scored = final_parsed is not None
    recon_recs = [h["recon"] for h in history if h["recon"]]
    decision_recs = [h["decision"] for h in history]
    commands = [c for r in recon_recs + decision_recs for c in (r.get("commands") or [])]
    res = {"task_key": t["task_key"], "category": args.category, "criterion": args.criterion,
           "view_index": args.view_index, "scene": t["scene"], "room": t["room"],
           "objects": obj_names, "containers": cont_names}
    if single:
        res.update(gt_cont_name=t["gt_cont_name"], gt_ft=t["gt_ft"], gt_display=t["cont_disp"].get(t["gt_cont_name"], ""),
                   final_parsed=t["cont_disp"].get(final_parsed, "") if final_parsed else "")
    else:
        res.update(meta_gt={t["obj_disp"][k]: t["cont_disp"][v] for k, v in t["meta_gt"].items()},
                   all_gt_answers=[{t["obj_disp"].get(k, k): t["cont_disp"].get(v, v) for k, v in g.items()}
                                   for g in gt_answers],
                   final_parsed={t["obj_disp"].get(k, k): t["cont_disp"].get(v, v) for k, v in (final_parsed or {}).items()})
    res.update({
        "ground_truth": gt_text, "final_answer": final_answer,
        "correct": bool(correct) if scored else None,       # None = never named a container (unscored)
        "final_confidence": confidence, "steps_taken": step,
        "method": "gpt_blender_code_reconstruction", "model": MODEL, "recon_effort": RECON_EFFORT,
        "decision_effort": DECISION_EFFORT, "recon_rounds": RECON_ROUNDS, "recon_max_images": RECON_MAX_IMAGES,
        **transport_info, "valid": not commands, "true_sizes": sizes,
        "recon_errors": sum(r.get("errors") or 0 for r in recon_recs),
        "tokens": {"recon": sum_usage(recon_recs), "decision": sum_usage(decision_recs)},
        "seconds": {"recon": round(sum(r.get("seconds") or 0 for r in recon_recs), 1),
                    "decision": round(sum(r.get("seconds") or 0 for r in decision_recs), 1)},
        "frames_dir": str(frames_dir), "recon_dir": str(recon_dir), "history": history,
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    sym = "✓" if res["correct"] is True else ("✗" if res["correct"] is False else "?")
    print(f"[result] {final_answer!r}  {sym}  (gt {gt_text})  steps={step}  valid={not commands}  -> {out_path}")
    og.shutdown()                                        # exits the process

# ══════════════════════════════════════════════════════════════════════════════
# 7. ALL ENTRIES (driver: one subprocess per entry, resumable)
# ══════════════════════════════════════════════════════════════════════════════
def build_entries(categories):
    """[(category, task_key, criterion, task path, view index, ground truth text)] in subset order."""
    subset = json.load(open(SUBSET_FILE))
    single_views = json.load(open(VIEWS_SINGLE))["tasks"]
    multi_views = {(e["task_key"], e["criterion"]): e for e in json.load(open(VIEWS_MULTI))["good_combinations"]}
    entries = []
    for cat in categories:
        for e in subset:
            if (e["criterion"] is None) != (cat == "single"):
                continue
            gt = e["ground_truth"] if isinstance(e["ground_truth"], str) else \
                "; ".join(f"{o} in {c}" for o, c in e["ground_truth"].items())
            if cat == "single":
                path, v = ROOT / CATEGORIES[cat] / e["task_key"], (single_views.get(e["task_key"]) or {}).get("first_all_visible_before_view")
                view = v["view_index"] if v else None
            else:
                path, g = ROOT / CATEGORIES[cat] / e["task_key"] / "metadata.json", multi_views.get((e["task_key"], e["criterion"]))
                view = g["first_view"]["view_index"] if g else None
            if view is None or not path.exists():
                print(f"  [warn] no start view or data for {e['task_key']} {e['criterion']}", file=sys.stderr)
                continue
            entries.append((cat, e["task_key"], e["criterion"], str(path), int(view), gt))
    return entries

def entry_result_path(results_dir, entry):
    cat, task_key, criterion, _, view, _ = entry
    return Path(results_dir) / cat / task_key / (criterion or f"view_{view}") / RESULT_FILE

LOG_FILTER = re.compile(r"^\[|^  (GPT|FINAL|\[warn\]|\[codex|\[api|\[info\]|\[3D\]|\[graph\]|\[action\]|\[answer parsed\]"
                        r"|\[GT expanded\]|\[grasp\]|\[release\]|\[robot_eye\])|^    \S|^ERROR|Traceback|Error:")

def run_all(args):
    entries = build_entries(args.categories)
    if args.list:
        for i, (cat, task_key, criterion, path, view, gt) in enumerate(entries):
            print(f"{i:04d}  {cat:<6}  {task_key:<58} {criterion or '-':<12} view={view}  gt: {gt}")
        print(f"{len(entries)} entries")
        return
    run = entries
    if args.per_category:                      # first N of each subcategory (e.g. a small pilot)
        run = [e for c in args.categories for e in [x for x in entries if x[0] == c][:args.per_category]]
    if args.limit:
        run = run[:args.limit]
    start = max(args.start, 1)
    run = run[start - 1:]
    results_dir = Path(args.results_dir)
    log_dir = results_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"Found {len(entries)} entries; running {len(run)}   model={MODEL}  transport={TRANSPORT}  "
          f"recon_rounds={RECON_ROUNDS}\nresults: {results_dir}   logs: {log_dir}\n")
    for i, entry in enumerate(run, start - 1):
        cat, task_key, criterion, path, view, gt = entry
        log_file = log_dir / f"{i:04d}_{cat}_{task_key}_{criterion or f'view_{view}'}.log"
        print(f"[{i+1}/{len(run) + start - 1}] [{cat}] {task_key} {criterion or ''} view={view}  gt: {gt}  log={log_file}")
        cmd = [sys.executable, str(Path(__file__).resolve()), "--entry", "--category", cat, "--task_path", path,
               "--view_index", str(view), "--results_dir", str(results_dir / cat),
               "--frames_root", str(Path(args.frames_root) / cat),
               "--codex_home", args.codex_home, "--model", MODEL, "--transport", TRANSPORT,
               "--api_key_file", args.api_key_file]
        if criterion:        cmd += ["--criterion", criterion]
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
            print("[abort] API key / binary / Blender problem (see above) -- finished entries are kept.")
            sys.exit(FATAL_EXIT_CODE)
        if code != 0:
            print(f"  [error] exit={code} (see {log_file})")
        summarize(results_dir, run[:i - start + 2], quiet=True)
        if args.stop_on_wrong:                 # stop the batch at the first wrong answer
            try:
                res = json.load(open(entry_result_path(results_dir, entry)))
            except (OSError, ValueError):
                res = {}
            if res.get("correct") is False:
                print(f"[stop] wrong answer on {task_key} {criterion or ''}: {res.get('final_answer')!r} "
                      f"(gt {res.get('ground_truth')!r}) -- stopping (--stop_on_wrong).")
                summarize(results_dir, run[:i - start + 2])
                sys.exit(0)
        print()
    summarize(results_dir, run)

def summarize(results_dir, entries, quiet=False):
    per = {}
    for entry in entries:
        f = entry_result_path(results_dir, entry)
        if not f.exists():
            continue
        r = json.load(open(f))
        s = per.setdefault(entry[0], {"scored": 0, "correct": 0, "unscored": 0, "invalid": 0, "steps": []})
        if r.get("correct") is not None and r.get("valid", True):
            s["scored"] += 1
            s["correct"] += int(r["correct"])
        s["unscored"] += int(r.get("correct") is None)
        s["invalid"] += int(not r.get("valid", True))
        s["steps"].append(r.get("steps_taken"))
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
        print(f"  {c:<7} {s['correct']}/{s['scored']}  (unscored {s['unscored']})  mean steps {s['mean_steps']}")
    print("=" * 40)

# ══════════════════════════════════════════════════════════════════════════════
def main():
    global MODEL, TRANSPORT
    p = argparse.ArgumentParser(description="Final experiment: GPT-6 Astra Blender-code 3D reconstruction, "
                                            "active storage (container fit) exploration, all scenes.")
    p.add_argument("--categories", nargs="+", choices=list(CATEGORIES), default=list(CATEGORIES))
    p.add_argument("--limit", type=int, default=0, help="run only the first N entries (0 = all)")
    p.add_argument("--per_category", type=int, default=0, help="run only the first N entries of each subcategory")
    p.add_argument("--stop_on_wrong", action="store_true",
                   help="stop the batch after the first entry answered wrong (unscored does not count)")
    p.add_argument("--start", type=int, default=1,
                   help="start at the N-th entry of the selected list (1-based; after --per_category/--limit)")
    p.add_argument("--list", action="store_true", help="print the entry list and exit")
    p.add_argument("--results_dir", default=str(RESULTS_DIR))
    p.add_argument("--frames_root", default=str(FRAMES_ROOT))
    p.add_argument("--codex_home", default=os.environ.get("CODEX_HOME") or os.path.expanduser("~/.codex"))
    p.add_argument("--model", default=MODEL, help=f"model slug (default {MODEL})")
    p.add_argument("--transport", choices=["api", "codex"], default=TRANSPORT,
                   help="api = OpenAI API key (default); codex = codex exec on a ChatGPT login")
    p.add_argument("--api_key_file", default=str(API_KEY_FILE))
    p.add_argument("--codex_bin", default=None)
    p.add_argument("--blender_bin", default=None)
    # internal: one entry per process
    p.add_argument("--entry", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--category", choices=list(CATEGORIES), help=argparse.SUPPRESS)
    p.add_argument("--task_path", help=argparse.SUPPRESS)
    p.add_argument("--criterion", default=None, help=argparse.SUPPRESS)
    p.add_argument("--view_index", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    MODEL, TRANSPORT = args.model, args.transport
    if args.entry:
        run_entry(args)
    else:
        run_all(args)


if __name__ == "__main__":
    main()
