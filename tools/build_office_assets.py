"""Download and convert the visual assets for assets/so101_mj/office_scene.xml.

Run from the repo root:
    uv run --no-project --with trimesh,pycollada,numpy,pillow,scipy,networkx python -I tools/build_office_assets.py

Downloads go to .cache/office_assets/ (gitignored). Converted OBJ/PNG files go to
assets/so101_mj/office/. Sources and licenses are in assets/so101_mj/office/CREDITS.md.
"""

import io
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "office_assets"
OUT = ROOT / "assets" / "so101_mj" / "office"
GSO = "https://raw.githubusercontent.com/kevinzakka/mujoco_scanned_objects/main/models"
FUEL = "https://fuel.gazebosim.org/1.0/OpenRobotics/models"


def fetch(url, name):
    path = CACHE / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "asset-fetch"})
        path.write_bytes(urllib.request.urlopen(req, timeout=120).read())
    return path


def fuel_model(name):
    z = fetch(f"{FUEL}/{name.replace(' ', '%20')}/tip/{name.replace(' ', '%20')}.zip", f"{name}.zip")
    d = CACHE / name.replace(" ", "_")
    if not d.exists():
        zipfile.ZipFile(z).extractall(d)
    return d


def write_obj(path, V, UV, F, FT):
    """OBJ with separate position and texcoord indices (MuJoCo splits vertices as needed)."""
    with open(path, "w") as f:
        f.writelines(f"v {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in V)
        f.writelines(f"vt {u:.5f} {v:.5f}\n" for u, v in UV)
        for a, b in zip(F + 1, FT + 1):
            f.write("f " + " ".join(f"{p}/{q}" for p, q in zip(a, b)) + "\n")


def save_png(img, name, size=None):
    img = img.convert("RGB")
    if size:
        img.thumbnail((size, size))
    img.save(OUT / name, optimize=True)


def textured_mesh(m, name):
    """Write a trimesh.Trimesh with UVs to OUT/name.obj."""
    write_obj(OUT / f"{name}.obj", m.vertices, m.visual.uv, m.faces, m.faces)


# ---------------------------------------------------------------- Poly Haven
def polyhaven_desk():
    files = json.loads(fetch("https://api.polyhaven.com/files/metal_office_desk", "ph_desk.json").read_text())
    g = files["gltf"]["1k"]["gltf"]
    gltf = fetch(g["url"], "metal_office_desk/metal_office_desk.gltf")
    for rel, inc in g["include"].items():
        fetch(inc["url"], f"metal_office_desk/{rel}")
    scene = trimesh.load(gltf, force="scene")
    m = scene.to_mesh()  # one material: metal_office_desk
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))  # glTF y-up -> z-up
    m.apply_translation([-m.bounds[:, 0].mean(), -m.bounds[:, 1].mean(), -m.bounds[0, 2]])
    textured_mesh(m, "desk")
    save_png(Image.open(CACHE / "metal_office_desk/textures/metal_office_desk_diff_1k.jpg"), "desk.png")
    return m.bounds


def polyhaven_texture(asset, name):
    files = json.loads(fetch(f"https://api.polyhaven.com/files/{asset}", f"{asset}.json").read_text())
    jpg = fetch(files["Diffuse"]["1k"]["jpg"]["url"], f"{asset}_diff_1k.jpg")
    save_png(Image.open(jpg), name)


# ---------------------------------------------------------------- Gazebo Fuel
def fuel_chair():
    d = fuel_model("OfficeChairBlack")
    m = trimesh.load(d / "meshes/OfficeChairBlack.obj", force="mesh")
    textured_mesh(m, "chair")
    shutil.copy(d / "meshes/OfficeChairBlack.png", OUT / "chair.png")
    return m.bounds


def rot_to(a, b):
    """Minimal rotation that takes direction a to direction b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), a @ b
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


# Seated pose: target world direction of each bone (joint -> first child joint).
# Model frame of the rest (T) pose: +x forward, +y left, +z up.
SEATED = {
    # Leans 8 deg more forward (neck 4 deg) toward the snack, so the arm can reach the mouth.
    "Spine1": (0.218, 0, 0.976), "Spine2": (0.256, 0, 0.967), "Spine3": (0.256, 0, 0.967), "Neck": (0.169, 0, 0.986),
    "UpperLeg_L": (1, 0.08, -0.08), "UpperLeg_R": (1, -0.08, -0.08),
    "LowerLeg_L": (0.2, 0.03, -1), "LowerLeg_R": (0.2, -0.03, -1),
    "Foot_L": (1, 0, -0.5), "Foot_R": (1, 0, -0.5),
    "UpperArm_L": (0.45, 0.12, -1), "UpperArm_R": (0.45, -0.04, -1),   # right elbow in: clears the arm's shoulder
    "LowerArm_L": (1, -0.3, 0.15), "LowerArm_R": (1, 0.3, 0.15),   # raised to keep the hands on the keyboard
    "Hand_L": (1, -0.15, -0.06), "Hand_R": (1, 0.15, -0.06),
}
# Extra roll (degrees) about the aimed bone axis, to turn the palms down onto the keyboard.
TWIST = {"LowerArm_L": 90, "LowerArm_R": -90}


def fuel_person():
    """Pose the rigged 'Male visitor' (CC0) into a seated pose with linear blend skinning."""
    import collada

    d = fuel_model("Male visitor")
    c = collada.Collada(str(d / "meshes/MaleVisitorWalk.dae"))
    ctrl = c.controllers[0]
    names = [str(n) for n in ctrl.sourcebyid[ctrl.joint_source]]
    inv_bind = {str(k): v for k, v in ctrl.joint_matrices.items()}

    posed = {}

    def walk(node, P):
        for ch in (n for n in node.children if isinstance(n, collada.scene.Node)):
            W = P @ ch.matrix
            nm = ch.id.replace("Armature_", "")
            kids = [n for n in ch.children if isinstance(n, collada.scene.Node)]
            if nm in SEATED and kids:
                bone = W[:3, :3] @ kids[0].matrix[:3, 3]
                W = W.copy()
                W[:3, :3] = rot_to(bone, np.array(SEATED[nm], float)) @ W[:3, :3]
                if nm in TWIST:
                    axis = np.array(SEATED[nm], float)
                    R = trimesh.transformations.rotation_matrix(np.radians(TWIST[nm]), axis)[:3, :3]
                    W[:3, :3] = R @ W[:3, :3]
            posed[nm] = W
            walk(ch, W)

    for n in c.scene.nodes:
        walk(n, n.matrix)

    tri = ctrl.geometry.primitives[0].triangleset()
    V = np.asarray(tri.vertex)
    weights = np.asarray(ctrl.weights.data).ravel()
    skin = np.zeros((len(V), 4, 4))
    for vi, pairs in enumerate(ctrl.index):
        for j, w in pairs:
            skin[vi] += weights[w] * (posed[names[j]] @ inv_bind[names[j]] @ ctrl.bind_shape_matrix)
    Vp = np.einsum("nij,nj->ni", skin, np.c_[V, np.ones(len(V))])[:, :3]

    # Mouth: front-most centerline vertex 3-6 cm above the Head joint (rest pose), then posed.
    head_rest = np.linalg.inv(inv_bind["Head"])[2, 3]
    sel = (np.abs(V[:, 1]) < 0.015) & (V[:, 2] > head_rest + 0.03) & (V[:, 2] < head_rest + 0.06)
    mouth = (posed["Head"] @ inv_bind["Head"] @ np.r_[V[sel][np.argmax(V[sel, 0])], 1])[:3]

    # Model frame -> scene frame: forward +x -> +y (rotate +90 deg about z).
    Rz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    Vp, mouth = Vp @ Rz.T, Rz @ mouth
    joints = {k: Rz @ v[:3, 3] for k, v in posed.items()}
    write_obj(OUT / "person.obj", Vp, np.asarray(tri.texcoordset[0]), tri.vertex_index, tri.texcoord_indexset[0])
    shutil.copy(d / "materials/textures/MaleVisitor.png", OUT / "person.png")
    return Vp, mouth, joints


# ---------------------------------------------------------------- Google Scanned Objects
def gso(model, name):
    obj = fetch(f"{GSO}/{model}/model.obj", f"gso/{model}/model.obj")
    png = fetch(f"{GSO}/{model}/texture.png", f"gso/{model}/texture.png")
    shutil.copy(obj, OUT / f"{name}.obj")
    shutil.copy(png, OUT / f"{name}.png")
    return trimesh.load(obj, force="mesh").bounds


# ---------------------------------------------------------------- Generated
def cookie(r=0.022, h=0.020, nr=10, na=48, seed=0):
    """Chocolate-chip cookie: domed disc mesh with a planar UV map, plus its texture."""
    rng = np.random.default_rng(seed)
    a = np.linspace(0, 2 * np.pi, na, endpoint=False)
    edge = r * (1 + 0.03 * rng.standard_normal(na)).clip(0.94, 1.06)
    V, F = [], []
    for side, z0 in ((1, h), (-1, 0.0)):  # top dome, flat bottom
        base = len(V)
        V.append((0, 0, z0))
        for i in range(1, nr + 1):
            s = i / nr
            # top: dome from h (center) to 0.7 h (edge) with small bumps; bottom: flat
            z = h * (0.7 + 0.3 * (1 - s**2)) + 0.0006 * rng.standard_normal(na) if side > 0 else np.zeros(na)
            for k in range(na):
                V.append((s * edge[k] * np.cos(a[k]), s * edge[k] * np.sin(a[k]), z[k]))
        ring = lambda i, k: base + 1 + (i - 1) * na + k % na
        for k in range(na):
            t = (base, ring(1, k), ring(1, k + 1)) if side > 0 else (base, ring(1, k + 1), ring(1, k))
            F.append(t)
            for i in range(1, nr):
                q = (ring(i, k), ring(i + 1, k), ring(i + 1, k + 1), ring(i, k + 1))
                F += [(q[0], q[1], q[2]), (q[0], q[2], q[3])] if side > 0 else [(q[0], q[2], q[1]), (q[0], q[3], q[2])]
    top0, bot0 = 1 + (nr - 1) * na, len(V) - na  # outer rings
    for k in range(na):  # side wall
        t0, t1, b0, b1 = top0 + k, top0 + (k + 1) % na, bot0 + k, bot0 + (k + 1) % na
        F += [(t0, b0, b1), (t0, b1, t1)]
    V = np.array(V)
    UV = V[:, :2] / (2.2 * r) + 0.5
    F = np.array(F)
    write_obj(OUT / "cookie.obj", V, UV, F, F)

    n = 256
    noise = rng.random((n, n))
    img = Image.fromarray((noise * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2))
    t = np.asarray(img) / 255.0
    base_c = np.array([196, 140, 74]) * (0.85 + 0.3 * t[..., None])
    tex = Image.fromarray(base_c.clip(0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(tex)
    for _ in range(14):  # chocolate chips
        x, y = rng.integers(30, n - 30, 2)
        s = rng.integers(7, 13)
        dr.ellipse([x - s, y - s * 0.8, x + s, y + s * 0.8], fill=(62, 36, 22))
    for _ in range(40):  # lighter crumbs/cracks
        x, y = rng.integers(0, n, 2)
        dr.line([x, y, x + rng.integers(-12, 12), y + rng.integers(-12, 12)], fill=(222, 178, 112), width=2)
    save_png(tex.filter(ImageFilter.SMOOTH), "cookie.png")


def screen(name, kind, w=640, h=360):
    """Simple desktop image for a monitor screen: code editor or dashboard."""
    img = Image.new("RGB", (w, h), (24, 26, 33))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(len(name))
    d.rectangle([0, h - 18, w, h], fill=(40, 42, 54))  # taskbar
    for i in range(6):
        d.rectangle([8 + i * 26, h - 15, 26 + i * 26, h - 3], fill=(90, 110, 160))
    if kind == "code":
        d.rectangle([0, 0, 120, h - 18], fill=(33, 35, 44))  # file tree
        for y in range(10, h - 30, 14):
            d.rectangle([10, y, 10 + rng.integers(40, 100), y + 6], fill=(120, 125, 140))
            x = 135 + 16 * rng.integers(0, 4)
            for _ in range(rng.integers(1, 5)):
                ln = rng.integers(20, 90)
                col = [(198, 120, 221), (152, 195, 121), (97, 175, 239), (229, 192, 123), (171, 178, 191)][rng.integers(0, 5)]
                d.rectangle([x, y, x + ln, y + 6], fill=col)
                x += ln + 8
    else:
        d.rectangle([0, 0, w, 28], fill=(245, 246, 248))
        d.rectangle([0, 28, w, h - 18], fill=(250, 250, 252))
        for i in range(3):
            x0 = 20 + i * 205
            d.rectangle([x0, 45, x0 + 190, 150], outline=(210, 214, 222), fill=(255, 255, 255))
            pts = [(x0 + 10 + k * 17, 135 - int(60 * abs(np.sin(k * 0.7 + i)))) for k in range(11)]
            d.line(pts, fill=[(66, 133, 244), (52, 168, 83), (234, 67, 53)][i], width=3)
        for y in range(170, h - 30, 18):
            d.rectangle([20, y, 20 + rng.integers(200, 600), y + 8], fill=(200, 204, 212))
    save_png(img, f"{name}.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("desk bounds", polyhaven_desk().round(3).tolist())
    polyhaven_texture("laminate_floor_02", "floor.png")
    polyhaven_texture("painted_plaster_wall", "wall.png")
    print("chair bounds", fuel_chair().round(3).tolist())
    V, mouth, joints = fuel_person()
    print("person bounds", V.min(0).round(3).tolist(), V.max(0).round(3).tolist(), "mouth", mouth.round(3).tolist())
    print("  joints", {k: v.round(3).tolist() for k, v in joints.items() if not k.startswith(("Fing", "Thumb", "Toe"))})
    for model, name in [
        ("Room_Essentials_Salad_Plate_Turquoise", "plate"),
        ("Room_Essentials_Mug_White_Yellow", "mug"),
        ("Kanex_MultiSync_Wireless_Keyboard", "keyboard"),
        ("Razer_Taipan_Black_Ambidextrous_Gaming_Mouse", "mouse"),
    ]:
        print(name, "bounds", gso(model, name).round(3).tolist())
    cookie()
    screen("screen_main", "code")
    screen("screen_side", "dashboard")


if __name__ == "__main__":
    main()
