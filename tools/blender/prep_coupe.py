"""Prepare the CC-BY "Generic Sport Coupe Car" (Marcio Meireles, Sketchfab) for the game.

blender -b --factory-startup -P tools/blender/prep_coupe.py -- <scene.gltf> <out.glb> [preview.png]

- bakes the rig away (meshes kept at rest pose, parents cleared)
- drops hidden mechanics (engine, filters, radiator ...)
- splits into: Body, Wheel (tyre+rim+disc of the front-left wheel, centred at origin,
  outer face +X) and Caliper (front-left caliper, relative to the wheel centre)
- scales textures down (body 2048, rest 1024) and exports GLB with JPEG textures
Axes in the exported GLB (Y-up): car faces +Z, left side is +X.
"""
import sys
import math
import bpy
import mathutils

argv = sys.argv[sys.argv.index('--') + 1:]
src, out = argv[0], argv[1]
preview = argv[2] if len(argv) > 2 else None

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)

meshes = [o for o in bpy.data.objects if o.type == 'MESH']
# bake armature deformation (rest pose) into the meshes
for o in meshes:
    for m in list(o.modifiers):
        if m.type == 'ARMATURE':
            m.object.data.pose_position = 'REST'
for o in meshes:
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
    for m in list(o.modifiers):
        if m.type == 'ARMATURE':
            bpy.ops.object.modifier_apply(modifier=m.name)
    mw = o.matrix_world.copy()
    o.parent = None
    o.matrix_world = mw
for o in list(bpy.data.objects):
    if o.type != 'MESH':
        bpy.data.objects.remove(o, do_unlink=True)

DROP = ('engine', 'filters', 'radiator', 'damper', 'exhaust-muffler')
for o in list(bpy.data.objects):
    if o.name.split('_')[0].startswith(DROP) and not o.name.startswith('engine-bay'):
        bpy.data.objects.remove(o, do_unlink=True)

# apply transforms so geometry is in world space
bpy.ops.object.select_all(action='SELECT')
bpy.context.view_layer.objects.active = bpy.data.objects[0]
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def centre(o):
    vs = [v.co for v in o.data.vertices]
    return sum(vs, mathutils.Vector()) / len(vs)


def bbox(objs):
    lo = mathutils.Vector((1e9,) * 3)
    hi = -lo
    for o in objs:
        for v in o.data.vertices:
            for i in range(3):
                lo[i] = min(lo[i], v.co[i])
                hi[i] = max(hi[i], v.co[i])
    return lo, hi


objs = [o for o in bpy.data.objects if o.type == 'MESH']
tyres = [o for o in objs if o.name.startswith('tire-low')]
wcent = [centre(t) for t in tyres]
print('wheel centres', [tuple(round(c, 3) for c in w) for w in wcent])

# Orientation: find forward axis from front/back wheels (front = names without .001/.003 => DEF Ft)
lo, hi = bbox(objs)
print('bbox', tuple(round(x, 3) for x in lo), tuple(round(x, 3) for x in hi))

# group wheel parts by nearest wheel centre
WHEEL_PARTS = ('tire-low', 'wheel-full', 'brake-disc', 'brake-caliper')
groups = {i: [] for i in range(len(tyres))}
body = []
for o in objs:
    if o.name.startswith(WHEEL_PARTS):
        c = centre(o)
        i = min(range(len(wcent)), key=lambda k: (wcent[k] - c).length)
        groups[i].append(o)
    else:
        body.append(o)


def join(parts, name):
    bpy.ops.object.select_all(action='DESELECT')
    for p in parts:
        p.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    if len(parts) > 1:
        bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    o.name = name
    return o


# The game wants: up = Z (blender), forward = -Y (exports to +Z in glTF), left = +X.
# Decide the longitudinal axis from wheel spread.
xs = [c.x for c in wcent]
ys = [c.y for c in wcent]
long_axis = 'y' if (max(ys) - min(ys)) > (max(xs) - min(xs)) else 'x'
print('long axis', long_axis)

body_o = join(body, 'Body')
# front wheels = the pair containing the tyre literally named 'tire-low' (DEF-Wheel.Ft.L)
fl_idx = [i for i, t in enumerate(tyres) if t.name.split('_')[0] == 'tire-low'][0]
fl = wcent[fl_idx]
rear_any = [c for c in wcent if abs(getattr(c, long_axis) - getattr(fl, long_axis)) > 1.0][0]
front_sign = 1 if getattr(fl, long_axis) > getattr(rear_any, long_axis) else -1
print('front-left wheel', tuple(round(v, 3) for v in fl), 'front sign', front_sign)

# rotation that maps car-forward -> -Y and car-left -> +X
if long_axis == 'y':
    rotz = 0.0 if front_sign < 0 else math.pi
else:
    rotz = -math.pi / 2 if front_sign > 0 else math.pi / 2
R = mathutils.Matrix.Rotation(rotz, 4, 'Z')
for o in [o for o in bpy.data.objects if o.type == 'MESH']:
    o.data.transform(R)
    o.data.update()
wcent = [R @ c for c in wcent]
fl = R @ fl
# after rotation, front-left must have +X (left) — if not, it's the right wheel; mirror check
print('fl after rot', tuple(round(v, 3) for v in fl))

# centre the body: x=0, axle midpoint z=0 (lateral/long), ground at 0
lo, hi = bbox([o for o in bpy.data.objects if o.type == 'MESH'])
fy = [c.y for c in wcent]
mid_y = (max(fy) + min(fy)) / 2
ground = min(c.z for c in wcent) - (hi.z - lo.z) * 0  # placeholder
tyre_r = (bbox([tyres[fl_idx]])[1].z - bbox([tyres[fl_idx]])[0].z) / 2
ground = fl.z - tyre_r
T = mathutils.Matrix.Translation((-(max(c.x for c in wcent) + min(c.x for c in wcent)) / 2, -mid_y, -ground))
for o in [o for o in bpy.data.objects if o.type == 'MESH']:
    o.data.transform(T)
    o.data.update()
wcent = [T @ c for c in wcent]
fl = T @ fl
print('TRACK', round(abs(fl.x), 3), 'AXLE', round(abs(fl.y), 3), 'WHEEL_R', round(tyre_r, 3))

# Wheel (front-left group) centred at origin; caliper separate
fl_group = groups[fl_idx]
cal = [o for o in fl_group if o.name.startswith('brake-caliper')]
spin = [o for o in fl_group if not o.name.startswith('brake-caliper')]
Tw = mathutils.Matrix.Translation(-fl)
for o in fl_group:
    o.data.transform(Tw)
    o.data.update()
wheel_o = join(spin, 'Wheel')
cal_o = join(cal, 'Caliper') if cal else None
if fl.x < 0:  # chosen wheel is on the -X side: flip so outer face is +X
    M = mathutils.Matrix.Rotation(math.pi, 4, 'Z')
    for o in (wheel_o, cal_o):
        if o:
            o.data.transform(M)
            o.data.update()
for i, g in groups.items():
    if i != fl_idx:
        for o in g:
            bpy.data.objects.remove(o, do_unlink=True)

# shrink textures
for img in bpy.data.images:
    if img.size[0] == 0:
        continue
    target = 2048 if img.name.startswith('car-body') else 1024
    if img.size[0] > target:
        img.scale(target, target * img.size[1] // img.size[0])

tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in bpy.data.objects if o.type == 'MESH')
print('tris', tris)
bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', export_yup=True,
                          export_image_format='JPEG', export_jpeg_quality=88,
                          export_apply=True)
print('EXPORTED', out)

if preview:
    for i, c in enumerate(wcent):
        w = wheel_o.copy()
        w.data = wheel_o.data
        bpy.context.collection.objects.link(w)
        w.location = c
        w.rotation_euler = (0, 0, 0 if c.x > 0 else math.pi)
    wheel_o.hide_render = True
    if cal_o:
        cal_o.hide_render = True
    sc = bpy.context.scene
    sc.render.engine = 'BLENDER_WORKBENCH'
    sc.display.shading.light = 'STUDIO'
    sc.display.shading.color_type = 'TEXTURE'
    sc.render.resolution_x, sc.render.resolution_y = 1200, 700
    cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam'))
    sc.collection.objects.link(cam)
    sc.camera = cam
    for tag, loc in (('34', (4.6, -5.4, 2.0)), ('rear', (-4.2, 5.6, 2.1))):
        cam.location = loc
        d = mathutils.Vector((0, 0, 0.6)) - cam.location
        cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
        sc.render.filepath = preview.replace('.png', f'_{tag}.png')
        bpy.ops.render.render(write_still=True)
    print('PREVIEW done')
