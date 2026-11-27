
import bpy
import json
import math
import re
import sys
import traceback
import mathutils

args = sys.argv[sys.argv.index("--") + 1:]
code_path, out_dir, cfg_path = args[0], args[1], args[2]
cfg = json.load(open(cfg_path))
W, H = cfg["render_size"]
N = cfg["n_cameras"]
targets = cfg["targets"]
out = {"exec_ok": False, "exec_error": None, "objects": {}, "targets": {}, "cameras": {},
       "renders": {}, "topdown": None, "blend": None, "glb": None}
GEOM = {"MESH", "CURVE", "SURFACE", "META", "FONT"}


def norm(s):
    s = re.sub(r"\.\d{3}$", "", str(s))
    return re.sub(r"[\s_\-]+", " ", s).strip().lower()


def write():
    json.dump(out, open(f"{out_dir}/readback.json", "w"), indent=1)


bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.world = bpy.data.worlds.new("World")   # Blender's normal default scene has one
try:
    code = open(code_path).read()
    exec(compile(code, "gpt_scene.py", "exec"), {"__name__": "__main__"})
    out["exec_ok"] = True
except Exception:
    tb = traceback.format_exc().splitlines()
    keep = [l for l in tb if "blender_recon_harness" not in l]
    out["exec_error"] = "\n".join(keep[-12:])[-1500:]
    write()
    sys.exit(0)

dg = bpy.context.evaluated_depsgraph_get()


def world_points(o):
    """World-space vertices of one object (evaluated mesh), or its bound-box corners."""
    if o.type not in GEOM:
        return []
    try:
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        pts = [o.matrix_world @ v.co for v in me.vertices]
        ev.to_mesh_clear()
        if pts:
            return pts
    except Exception:
        pass
    return [o.matrix_world @ mathutils.Vector(c) for c in o.bound_box]


def aabb(pts):
    if not pts:
        return None
    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    r = lambda v: [round(x, 4) for x in v]
    return {"min": r(lo), "max": r(hi), "center": r([(a + b) / 2 for a, b in zip(lo, hi)]),
            "size": r([b - a for a, b in zip(lo, hi)])}


def subtree(o):
    yield o
    for c in o.children:
        yield from subtree(c)


all_pts = []
for o in bpy.context.scene.objects:
    pts = world_points(o)
    if pts:
        all_pts += pts
        out["objects"][o.name] = aabb(pts)

for t in targets:
    roots = [o for o in bpy.context.scene.objects if norm(o.name) == norm(t)]
    pts, names = [], []
    for r in roots:
        for o in subtree(r):
            if o.name not in names:
                names.append(o.name)
                pts += world_points(o)
    out["targets"][t] = {"parts": names, "aabb": aabb(pts)} if pts else None

# ── renders ──────────────────────────────────────────────────────────────────
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
sc.render.image_settings.file_format = "PNG"
sc.display.shading.light = "STUDIO"
sc.display.shading.color_type = "MATERIAL"
sc.display.shading.show_object_outline = True
if sc.world is None:
    sc.world = bpy.data.worlds.new("World")
for mat in bpy.data.materials:            # Workbench shows diffuse_color; copy node base colour if unset
    try:
        if mat.use_nodes and tuple(round(c, 3) for c in mat.diffuse_color) == (0.8, 0.8, 0.8, 1.0):
            for nd in mat.node_tree.nodes:
                if nd.type == "BSDF_PRINCIPLED":
                    mat.diffuse_color = tuple(nd.inputs["Base Color"].default_value)
                    break
    except Exception:
        pass

cams = {}
for o in sc.objects:
    if o.type == "CAMERA":
        m = re.fullmatch(r"cam (\d+)", norm(o.name))
        if m:
            cams.setdefault(int(m.group(1)), o)
for k in range(1, N + 1):
    o = cams.get(k)
    if o is None:
        continue
    fwd = o.matrix_world.to_3x3() @ mathutils.Vector((0, 0, -1))
    hfov = o.data.angle if o.data.sensor_fit in ("AUTO", "HORIZONTAL") else o.data.angle_x
    out["cameras"][str(k)] = {
        "name": o.name, "position": [round(x, 4) for x in o.matrix_world.translation],
        "forward": [round(x, 4) for x in fwd],
        "yaw_deg": round(math.degrees(math.atan2(-fwd.x, fwd.y)), 2),          # CCW from +Y
        "pitch_deg": round(math.degrees(math.asin(max(-1, min(1, fwd.z)))), 2),
        "hfov_deg": round(math.degrees(hfov), 2)}
    sc.camera = o
    sc.render.filepath = f"{out_dir}/render_{k}.png"
    try:
        bpy.ops.render.render(write_still=True)
        out["renders"][str(k)] = sc.render.filepath
    except Exception as e:
        out["cameras"][str(k)]["render_error"] = str(e)[:200]

if all_pts:
    box = aabb(all_pts)
    td = bpy.data.objects.new("_harness_topdown", bpy.data.cameras.new("_harness_topdown"))
    sc.collection.objects.link(td)
    td.data.type = "ORTHO"
    td.data.ortho_scale = max(box["size"][0], box["size"][1], 0.5) * 1.1
    td.data.clip_end = 1000
    td.location = (box["center"][0], box["center"][1], box["max"][2] + 5)
    td.rotation_euler = (0, 0, 0)                     # looks down -Z, +Y up in the image
    sc.camera = td
    sc.render.resolution_x = sc.render.resolution_y = 640
    sc.render.filepath = f"{out_dir}/topdown.png"
    try:
        bpy.ops.render.render(write_still=True)
        out["topdown"] = sc.render.filepath
    except Exception:
        pass
    bpy.data.objects.remove(td)

try:
    bpy.ops.wm.save_as_mainfile(filepath=f"{out_dir}/scene.blend", compress=True)
    out["blend"] = f"{out_dir}/scene.blend"
except Exception:
    pass
try:
    bpy.ops.export_scene.gltf(filepath=f"{out_dir}/scene.glb", export_format="GLB", export_cameras=True)
    out["glb"] = f"{out_dir}/scene.glb"
except Exception:
    pass
write()
