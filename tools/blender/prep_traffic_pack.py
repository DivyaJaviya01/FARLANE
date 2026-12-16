"""Prepare the CC-BY "Generic passenger car pack" (Comrade1280, Sketchfab) as NPC traffic cars.

blender -b --factory-startup -P tools/blender/prep_traffic_pack.py -- <scene.gltf> <out.glb> <mask.png> [preview_dir]

For every chosen car the output GLB has one empty named after the type (sedan, hatch, ...)
with up to four mesh children: <type>_body, <type>_glass, <type>_optics, <type>_wheels
(the four wheels joined, static). Each car is centred: x = 0, ground y = 0, wheelbase
centre z = 0, facing +Z (glTF), left side +X, metres.

Paint recolouring: the body atlases have the paint colour baked in. This script writes a
paint mask per car into <mask>_0.png / <mask>_1.png (RGB channel per car; maskImage/maskChannel extras) and
stores the paint's reference luminance as a custom property `paintLum` on the empty
(exported as glTF extras -> three.js userData).
"""
import sys
import math
import colorsys
import bpy
import mathutils
import numpy as np

argv = sys.argv[sys.argv.index('--') + 1:]
src, out, mask_out = argv[0], argv[1], argv[2]
preview = argv[3] if len(argv) > 3 else None

# game type name -> node name in the pack
CARS = {
    'sedan': 'Sedan Body',
    'hatch': 'Hatchback Body',
    'compact': 'Compact Body',
    'wagon': 'Wagon Body',
    'suv': 'SUV Body',
    'minivan': 'minivan body',
}
MASK_RES = 512

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
bpy.context.view_layer.update()

objs = {o.name: o for o in bpy.data.objects}
wheel_meshes = [o for o in bpy.data.objects if o.type == 'MESH' and o.name.startswith('Wheel_')]


def world_centre(o):
    vs = [o.matrix_world @ v.co for v in o.data.vertices]
    return sum(vs, mathutils.Vector()) / len(vs)


def bbox(objs_):
    lo = mathutils.Vector((1e9,) * 3)
    hi = -lo
    for o in objs_:
        for v in o.data.vertices:
            for i in range(3):
                lo[i] = min(lo[i], v.co[i])
                hi[i] = max(hi[i], v.co[i])
    return lo, hi


def join(parts, name):
    bpy.ops.object.select_all(action='DESELECT')
    for p in parts:
        p.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    if len(parts) > 1:
        bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    o.name = name
    o.data.name = name
    return o


info = {}
# every body in the pack (also the ones we skip) so wheels go to their nearest body
bodies = [o for o in bpy.data.objects if o.type == 'EMPTY' and o.name.lower().endswith(' body')]


def xy_centroid(objs_):
    vs = [o.matrix_world @ v.co for o in objs_ for v in o.data.vertices]
    c = sum(vs, mathutils.Vector()) / len(vs)
    return mathutils.Vector((c.x, c.y))


body_c = {b.name: xy_centroid([c for c in b.children_recursive if c.type == 'MESH']) for b in bodies}
car_wheels = {n: [] for n in body_c}
for w in wheel_meshes:
    c = xy_centroid([w])
    car_wheels[min(body_c, key=lambda n: (body_c[n] - c).length)].append(w)

for tname, node in CARS.items():
    E = objs[node]
    kids = [c for c in E.children_recursive if c.type == 'MESH']
    wheels = car_wheels[node]
    parts = {'body': [], 'glass': [], 'optics': [], 'wheels': []}
    for o in kids + wheels:
        o.data = o.data.copy()  # wheel meshes are shared between instances
        m = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mathutils.Matrix.Identity(4)
        o.data.transform(m)
        mat = o.data.materials[0].name if o.data.materials else ''
        if o in wheels:
            parts['wheels' if mat.startswith(('Wheel', 'Wheek')) else 'body'].append(o)
        elif mat.startswith('Glass'):
            parts['glass'].append(o)
        elif mat.startswith('Optics'):
            parts['optics'].append(o)
        else:
            parts['body'].append(o)
    print(tname, 'wheels found', len(wheels), [w.name for w in wheels])

    # world space is Z-up already; find the heading (major axis in XY) and align it with Y
    allp = [o for v in parts.values() for o in v]
    pts = np.array([(v.co.x, v.co.y) for o in parts['body'] for v in o.data.vertices], np.float64)
    cen = pts.mean(0)
    cov = np.cov((pts - cen).T)
    w_, vec = np.linalg.eigh(cov)
    major = vec[:, 1]
    ang = math.atan2(major[0], major[1])  # angle from +Y
    M = mathutils.Matrix.Rotation(ang, 4, 'Z') @ mathutils.Matrix.Translation((-cen[0], -cen[1], 0))
    for o in allp:
        o.data.transform(M)
    wl, wh = bbox(parts['wheels'])
    # ground + centre on wheels
    T = mathutils.Matrix.Translation((-(wl.x + wh.x) / 2, -(wl.y + wh.y) / 2, -wl.z))
    for o in allp:
        o.data.transform(T)
    info[tname] = parts
    for k in parts:
        if parts[k]:
            parts[k] = join(parts[k], f'{tname}_{k}')

# front direction: the engine bay (bonnet) is lower than the boot on these cars is not reliable,
# so FRONT_SIGN is decided by the preview render; +1 means the car front is at +Y now.
# (checked with the preview renders: these two come out backwards)
FRONT_SIGN = {'hatch': -1, 'minivan': -1}
FRONT_SIGN |= {k: int(v) for k, v in (a.split('=') for a in (argv[4:] if len(argv) > 4 else []))}

for tname, parts in info.items():
    sgn = FRONT_SIGN.get(tname, 1)
    # game wants front at Blender -Y (-> glTF +Z)
    if sgn > 0:
        M = mathutils.Matrix.Rotation(math.pi, 4, 'Z')
        for o in parts.values():
            if o:
                o.data.transform(M)

# delete everything else
used = {o for p in info.values() for o in p.values() if o}
for o in list(bpy.data.objects):
    if o not in used:
        bpy.data.objects.remove(o, do_unlink=True)

# parent each car under an empty, lay them out in a row for the preview only (export at 0)
empties = {}
for tname, parts in info.items():
    e = bpy.data.objects.new(tname, None)
    bpy.context.scene.collection.objects.link(e)
    for o in parts.values():
        if o:
            o.parent = e
    empties[tname] = e
    lo, hi = bbox([o for o in parts.values() if o])
    print(f'DIMS {tname}: length {hi.y - lo.y:.2f}  width {hi.x - lo.x:.2f}  height {hi.z - lo.z:.2f}  '
          f'y[{lo.y:.2f},{hi.y:.2f}] x[{lo.x:.2f},{hi.x:.2f}]')
    e['halfLength'] = round(max(-lo.y, hi.y), 3)
    e['halfWidth'] = round(max(-lo.x, hi.x), 3)

# LOD1: decimated copies (same materials) under "<type>_lod1"
DECIMATE = {'body': 0.22, 'glass': 0.6, 'optics': 0.35, 'wheels': 0.14}
for tname, parts in info.items():
    e1 = bpy.data.objects.new(f'{tname}_lod1', None)
    bpy.context.scene.collection.objects.link(e1)
    for k, o in parts.items():
        if not o:
            continue
        d = o.copy()
        d.data = o.data.copy()
        d.name = d.data.name = f'{tname}_lod1_{k}'
        bpy.context.scene.collection.objects.link(d)
        d.parent = e1
        mod = d.modifiers.new('dec', 'DECIMATE')
        mod.ratio = DECIMATE[k]

# ---- paint masks ----------------------------------------------------------------------------
def body_image(parts):
    for n in parts['body'].data.materials[0].node_tree.nodes:
        if n.type == 'TEX_IMAGE' and n.image:
            return n.image
    return None


def lin2srgb(x):
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.clip(x, 0, None), 1 / 2.4) - 0.055)


names = list(info.keys())
mask_rgba = np.zeros((2, MASK_RES, MASK_RES, 3), np.float32)  # 2 images x RGB = 6 slots
for idx, tname in enumerate(names):
    img = body_image(info[tname])
    tmp = img.copy()
    tmp.scale(MASK_RES, MASK_RES)
    px = np.empty(MASK_RES * MASK_RES * 4, np.float32)
    tmp.pixels.foreach_get(px)
    px = px.reshape(MASK_RES, MASK_RES, 4)[..., :3]  # Blender float pixels (linear for 8-bit sRGB? -> raw)
    rgb = px if img.colorspace_settings.name != 'sRGB' or tmp.is_float else px
    srgb = np.clip(rgb, 0, 1)
    mx, mn = srgb.max(-1), srgb.min(-1)
    sat = np.where(mx > 1e-4, (mx - mn) / np.maximum(mx, 1e-4), 0)
    val = mx
    colourful = (sat > 0.3) & (val > 0.15)
    if colourful.mean() > 0.04:
        # hue of the dominant paint
        hues = np.array([colorsys.rgb_to_hsv(*c)[0] for c in srgb[colourful][::37]])
        ref_h = float(np.median(hues))
        r, g, b = srgb[..., 0], srgb[..., 1], srgb[..., 2]
        h = np.zeros_like(mx)
        d = np.maximum(mx - mn, 1e-5)
        h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6
        dh = np.minimum(np.abs(h - ref_h), 1 - np.abs(h - ref_h))
        m = np.clip((sat - 0.12) / 0.15, 0, 1) * np.clip((0.09 - dh) / 0.04, 0, 1) * np.clip((val - 0.07) / 0.04, 0, 1)
    else:
        # dark (black/grey) paint: body panels are the mid-dark band, trim is near black
        m = np.clip((val - 0.075) / 0.02, 0, 1) * np.clip((0.3 - val) / 0.05, 0, 1) * np.clip((0.12 - sat) / 0.05, 0, 1)
    # luminance reference in the texture's own (sRGB-decoded) space
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    lum = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    strong = m > 0.9
    ref = float(np.percentile(lum[strong], 75)) if strong.any() else 0.2
    print(f'MASK {tname}: coverage {float((m > 0.5).mean()):.3f}  refLum {ref:.4f}  colourful {bool(colourful.mean() > 0.04)}')
    mask_rgba[idx // 3, :, :, idx % 3] = m
    e = empties[tname]
    e['paintLum'] = round(ref, 5)
    e['maskImage'] = idx // 3
    e['maskChannel'] = idx % 3
    bpy.data.images.remove(tmp)

def write_png(path, rgb):
    """8-bit RGB PNG with plain zlib (Blender's image.save() dropped generated pixels here)."""
    import zlib, struct
    h, w, _ = rgb.shape
    data = np.clip(np.round(rgb * 255), 0, 255).astype(np.uint8)[::-1]  # Blender rows are bottom-up
    raw = b''.join(b'\x00' + data[y].tobytes() for y in range(h))
    def chunk(t, d):
        return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
                + chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b''))


for k in range(2):
    if k * 3 >= len(names):
        break
    path = mask_out.replace('.png', f'_{k}.png')
    write_png(path, mask_rgba[k][..., :3])
    print('MASK saved', path)

# ---- textures ---------------------------------------------------------------------------------
for img in bpy.data.images:
    if img.size[0] == 0 or img.name.startswith('mask'):
        continue
    target = 1024 if img.name.startswith('Body') else 512
    if img.size[0] > target:
        img.scale(target, target * img.size[1] // img.size[0])

dg = bpy.context.evaluated_depsgraph_get()
for o in sorted((o for o in bpy.data.objects if o.type == 'MESH'), key=lambda o: o.name):
    print('TRIS', o.name, sum(len(p.vertices) - 2 for p in o.evaluated_get(dg).data.polygons))
tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in bpy.data.objects if o.type == 'MESH')
print('tris', tris)
bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', export_yup=True,
                          export_image_format='JPEG', export_jpeg_quality=85,
                          export_extras=True, export_apply=True)
print('EXPORTED', out)

if preview:
    sc = bpy.context.scene
    for i, e in enumerate(empties.values()):
        e.location = (i * 3.0 - 7.5, 0, 0)
        bpy.data.objects[e.name + '_lod1'].location = (i * 3.0 - 7.5, -7, 0)  # LOD1 row in front
    sc.render.engine = 'BLENDER_WORKBENCH'
    sc.display.shading.light = 'STUDIO'
    sc.display.shading.color_type = 'TEXTURE'
    sc.render.resolution_x, sc.render.resolution_y = 1600, 700
    cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam'))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.lens = 35
    # camera looks from the car's front-left: front is -Y, left is +X
    for tag, loc in (('front', (6, -16, 4)), ('rear', (6, 16, 4))):
        cam.location = loc
        d = mathutils.Vector((0, 0, 0.6)) - cam.location
        cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
        sc.render.filepath = f'{preview}/traffic_{tag}.png'
        bpy.ops.render.render(write_still=True)
    print('PREVIEW done')
