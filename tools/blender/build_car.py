"""
Builds the original "Kestrel GT" coupe for Neon Tide and exports it as GLB.

    D:\\Apps\\Blender\\blender.exe -b --factory-startup -P tools/blender/build_car.py -- out.glb [preview.png]

The body is a lofted cage of cross-sections (all dimensions in metres),
smoothed with a subdivision surface, with wheel arches cut by booleans.
Axes in Blender: X = lateral (+X = car's left), -Y = forward, Z = up.
The glTF exporter turns this into Three.js space (+Z forward, +Y up).

Exported nodes: Body, Wheel (axis X, outer face at +X), Caliper.
Material names are read by the game: paint, glass, trim, chrome, interior,
light_head, light_tail, tire, rim, brake, caliper.
"""
import bpy, bmesh, math, sys

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
OUT = argv[0] if argv else 'car.glb'
PREVIEW = argv[1] if len(argv) > 1 else None

bpy.ops.wm.read_factory_settings(use_empty=True)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def ss(e0, e1, x):
    t = min(1.0, max(0.0, (x - e0) / (e1 - e0)))
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def spline(pts, x):
    """Catmull-Rom through (x, y) points sorted by x."""
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if x0 <= x <= x1:
            ym = pts[i - 1][1] if i > 0 else y0
            yp = pts[i + 2][1] if i + 2 < len(pts) else y1
            xm = pts[i - 1][0] if i > 0 else x0 - (x1 - x0)
            xp = pts[i + 2][0] if i + 2 < len(pts) else x1 + (x1 - x0)
            t = (x - x0) / (x1 - x0)
            m0 = (y1 - ym) / (x1 - xm) * (x1 - x0)
            m1 = (yp - y0) / (xp - x0) * (x1 - x0)
            t2, t3 = t * t, t * t * t
            return (2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + t) * m0 + (-2 * t3 + 3 * t2) * y1 + (t3 - t2) * m1
    return pts[-1][1]


MATS = {}


def mat(name, color, metal=0.0, rough=0.5, emit=None):
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    b = m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value = (*color, 1)
    b.inputs['Metallic'].default_value = metal
    b.inputs['Roughness'].default_value = rough
    if emit:
        b.inputs['Emission Color'].default_value = (*emit, 1)
        b.inputs['Emission Strength'].default_value = 2.0
    m.diffuse_color = (*color, 1)  # viewport / workbench colour
    m.metallic = metal
    m.roughness = rough
    MATS[name] = m
    return m


mat('paint', (0.75, 0.78, 0.8), 0.6, 0.3)
mat('glass', (0.02, 0.025, 0.03), 0.0, 0.05)
mat('trim', (0.02, 0.02, 0.022), 0.2, 0.45)
mat('chrome', (0.8, 0.8, 0.82), 1.0, 0.15)
mat('interior', (0.03, 0.03, 0.032), 0.0, 0.8)
mat('light_head', (0.9, 0.95, 1.0), 0.0, 0.2, emit=(0.9, 0.95, 1.0))
mat('light_tail', (0.6, 0.02, 0.02), 0.0, 0.2, emit=(1.0, 0.03, 0.03))
mat('tire', (0.025, 0.025, 0.027), 0.0, 0.9)
mat('rim', (0.55, 0.57, 0.6), 1.0, 0.25)
mat('brake', (0.3, 0.3, 0.31), 1.0, 0.5)
mat('caliper', (0.85, 0.32, 0.05), 0.2, 0.35)


def new_obj(name, bm, materials):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    for m in materials:
        me.materials.append(MATS[m])
    return ob


def P(x, f, z):
    """lateral, forward, up -> Blender coords (forward = -Y)."""
    return (x, -f, z)


def select_only(*obs):
    bpy.ops.object.select_all(action='DESELECT')
    for o in obs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = obs[0]


def apply_mods(ob):
    select_only(ob)
    for m in list(ob.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)


def prim(kind, name, material, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1), **kw):
    getattr(bpy.ops.mesh, 'primitive_' + kind + '_add')(location=loc, rotation=rot, **kw)
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = scale
    ob.data.materials.append(MATS[material])
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    return ob


# --------------------------------------------------------------------------
# body profile (f = forward position, -2.3 tail .. +2.3 nose)
# --------------------------------------------------------------------------
WB = 1.36  # half wheelbase
R_WHEEL = 0.36
TRACK = 0.84


def width(f):
    w = 0.965
    w -= 0.19 * ss(1.5, 2.32, f) ** 1.25
    w -= 0.11 * ss(1.7, 2.32, -f) ** 1.2
    w += 0.022 * math.exp(-((f + WB) / 0.5) ** 2)   # rear haunches
    w += 0.010 * math.exp(-((f - WB) / 0.45) ** 2)  # front fenders
    return w


BELT = [(-2.32, 0.86), (-2.0, 0.95), (-1.2, 0.965), (0.0, 0.93), (0.9, 0.885), (1.6, 0.78), (2.1, 0.66), (2.32, 0.6)]
DECK = [(-2.32, 0.9), (-2.0, 0.985), (-1.7, 1.0), (0.9, 0.93), (1.5, 0.86), (2.0, 0.74), (2.32, 0.64)]
ROOF = [(-2.32, 0.0), (-1.85, 1.0), (-1.4, 1.1), (-0.9, 1.205), (-0.4, 1.255), (0.05, 1.25),
        (0.4, 1.17), (0.95, 0.94), (1.3, 0.0)]


def bottom(f):
    return 0.17 + 0.11 * ss(1.8, 2.32, f) + 0.16 * ss(1.85, 2.32, -f)


def ring(f):
    w = width(f)
    zb = bottom(f)
    belt = spline(BELT, f)
    dk = max(spline(DECK, f), belt + 0.03)
    rf = spline(ROOF, f) if -1.85 <= f <= 0.95 else 0.0
    rf = max(rf, dk)
    c = ss(0.0, 0.08, rf - dk)
    wg, wt = w - 0.17, w - 0.46
    pts = [
        (0.0, zb),
        (w - 0.14, zb),
        (w - 0.05, zb + 0.13),
        (w - 0.006, lerp(zb + 0.13, belt, 0.42)),
        (w, belt - 0.13),
        (w - 0.085, belt),
        (lerp(w - 0.22, wg, c), lerp(lerp(belt, dk, 0.55), belt + 0.035, c)),
        (lerp(0.55 * w, wt, c), lerp(dk - 0.004, rf - 0.055, c)),
        (lerp(0.28 * w, wt * 0.5, c), lerp(dk + 0.006, rf - 0.006, c)),
        (0.0, lerp(dk + 0.01, rf, c)),
    ]
    full = pts + [(-x, z) for (x, z) in reversed(pts[1:-1])]
    return full, c


def body_material(f, j, c, z):
    half = j if j <= 9 else 18 - j
    seg = half  # segment between point half and half+1 (approx)
    if f > 2.12 and z < 0.52:
        return 2  # trim: grille / intake
    if f < -2.12 and z < 0.5:
        return 2  # diffuser
    if seg <= 0:
        return 2
    if seg == 1:
        return 2  # sills
    glass_zone = c > 0.55
    if seg == 6 and glass_zone and -1.72 < f < 0.88:
        return 1
    if seg >= 7 and glass_zone and (f > 0.08 or f < -0.92):
        return 1
    return 0


# build cage
S = 34
fs = [-2.3 + 4.6 * (0.5 - 0.5 * math.cos(math.pi * i / (S - 1))) for i in range(S)]
bm = bmesh.new()
rings = []
cvals = []
for f in fs:
    pts, c = ring(f)
    rings.append([bm.verts.new(P(x, f, z)) for (x, z) in pts])
    cvals.append(c)
R = len(rings[0])
for i in range(S - 1):
    for j in range(R):
        a, b = rings[i][j], rings[i + 1][j]
        cc, d = rings[i + 1][(j + 1) % R], rings[i][(j + 1) % R]
        face = bm.faces.new((a, b, cc, d))
        fm = 0.5 * (fs[i] + fs[i + 1])
        zm = sum(v.co.z for v in (a, b, cc, d)) / 4
        face.material_index = body_material(fm, j, 0.5 * (cvals[i] + cvals[i + 1]), zm)
# end caps: one inset ring, then an n-gon
for idx, sgn in ((0, -1), (S - 1, 1)):
    rr = rings[idx]
    cx = sum(v.co.x for v in rr) / R
    cz = sum(v.co.z for v in rr) / R
    inner = [bm.verts.new((cx + (v.co.x - cx) * 0.8, v.co.y - sgn * 0.035, cz + (v.co.z - cz) * 0.8)) for v in rr]
    for j in range(R):
        q = bm.faces.new((rr[j], rr[(j + 1) % R], inner[(j + 1) % R], inner[j]))
        q.material_index = 2
    cap = bm.faces.new(inner)
    cap.material_index = 2
# crisp shoulder character line: crease the cage edges along ring point 4
try:
    cl = bm.edges.layers.float.get('crease_edge') or bm.edges.layers.float.new('crease_edge')
    for i in range(S - 1):
        for j in (4, R - 4):
            e = bm.edges.get((rings[i][j], rings[i + 1][j]))
            if e:
                e[cl] = 0.75
except Exception as ex:
    print('crease skipped', ex)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
body = new_obj('Body', bm, ['paint', 'glass', 'trim', 'light_head', 'light_tail'])
sub = body.modifiers.new('sub', 'SUBSURF')
sub.levels = 3
sub.render_levels = 3
apply_mods(body)

# wheel arches (boolean cutters inherit the trim material -> black wheel wells)
for fx in (WB, -WB):
    for sx in (1, -1):
        cut = prim('cylinder', 'cut', 'trim', loc=P(sx * 0.95, fx, R_WHEEL), rot=(0, math.pi / 2, 0),
                   vertices=48, radius=R_WHEEL + 0.05, depth=0.75)
        bo = body.modifiers.new('arch', 'BOOLEAN')
        bo.operation = 'DIFFERENCE'
        bo.object = cut
        try:
            bo.material_mode = 'TRANSFER'
        except Exception:
            pass
        apply_mods(body)
        bpy.data.objects.remove(cut, do_unlink=True)



def classify(poly):
    c = poly.center
    n = poly.normal
    x, f, z = c.x, -c.y, c.z
    ax = abs(x)
    fwd, back = -n.y, n.y
    belt = spline(BELT, f)
    dk = max(spline(DECK, f), belt + 0.03)
    rf = max(spline(ROOF, f) if -1.85 <= f <= 0.95 else 0.0, dk)
    cab = rf - dk > 0.06
    w = width(f)
    cur = poly.material_index
    if cur == 2 and (n.z < -0.4 or z < bottom(f) + 0.06):
        return 2
    # lights / grille / diffuser
    if fwd > 0.35 and f > 1.7:
        if 0.6 < z < 0.675 and 0.36 < ax < 0.8:
            return 3
        if 0.528 < z < 0.548 and ax < 0.5:
            return 3
        if z < 0.5 and ax < 0.66:
            return 2
    if back > 0.35 and f < -1.8:
        if 0.865 < z < 0.915 and ax < w - 0.04:
            return 4
        if z < 0.46:
            return 2
    # glass
    if cab and z > belt + 0.045:
        if abs(n.x) > 0.3 and -1.66 < f < 0.84 and z < rf - 0.035:
            return 1  # side windows
        if n.z > 0.2 and 0.12 < f < 0.92 and ax < (w - 0.46) * 0.95:
            return 1  # windscreen
        if n.z > 0.2 and -1.8 < f < -0.95 and ax < (w - 0.46) * 0.85:
            return 1  # rear glass
    if cur == 2 and abs(n.x) > 0.3 and z < bottom(f) + 0.16:
        return 2  # sills
    if cur == 2 and (f > 2.2 or f < -2.2):
        return 2 if z < 0.5 else 0
    return 0 if cur != 2 else 2


for poly in body.data.polygons:
    poly.material_index = classify(poly)

select_only(body)
try:
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(40))
except Exception:
    bpy.ops.object.shade_smooth()

# --------------------------------------------------------------------------
# details
# --------------------------------------------------------------------------
parts = []
import mathutils


def stick(name, material, origin, direction, size, lift=0.003, spin=0.0):
    """Cast a ray at the body and place a thin box flush on the surface it hits."""
    o = mathutils.Vector(origin)
    d = mathutils.Vector(direction).normalized()
    hit, loc, nrm, _ = body.ray_cast(o, d)
    if not hit:
        print('miss', name, origin)
        return None
    q = nrm.to_track_quat('Z', 'Y')
    q = q @ mathutils.Quaternion((0, 0, 1), spin)
    ob = prim('cube', name, material, loc=loc + nrm * lift, scale=(1, 1, 1))
    ob.rotation_mode = 'QUATERNION'
    ob.rotation_quaternion = q
    ob.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    parts.append(ob)
    return loc, nrm


FWD = (0, -1, 0)   # rays travelling forward (towards the nose)
BACK = (0, 1, 0)
for k in (-0.45, -0.15, 0.15, 0.45):
    stick('fin', 'trim', P(k, -4, 0.3), FWD, (0.006, 0.08, 0.06))
# side mirrors (pod on a short arm) and flush handles
for sx in (1, -1):
    o = mathutils.Vector(P(sx * 2, 0.74, 0.975))
    hit, loc, nrm, _ = body.ray_cast(o, mathutils.Vector((-sx, 0, 0)))
    if hit:
        pod = prim('uv_sphere', 'mirror', 'paint', loc=loc + mathutils.Vector((sx * 0.12, 0.02, 0.06)),
                   scale=(0.07, 0.1, 0.05), segments=24, ring_count=12)
        parts.append(pod)
        parts.append(prim('cube', 'arm', 'trim', loc=loc + mathutils.Vector((sx * 0.06, 0.02, 0.03)), scale=(0.06, 0.02, 0.012)))
        parts.append(prim('cube', 'mglass', 'chrome', loc=loc + mathutils.Vector((sx * 0.12, 0.1, 0.06)), scale=(0.055, 0.004, 0.035)))
    stick('handle', 'chrome', P(sx * 2, -0.3, 0.84), (-sx, 0, 0), (0.07, 0.01, 0.002), lift=0.001)
# exhausts
for sx in (1, -1):
    parts.append(prim('cylinder', 'exh', 'chrome', loc=P(sx * 0.5, -2.28, 0.3), rot=(math.pi / 2, 0, 0),
                      vertices=20, radius=0.042, depth=0.1))
# front splitter, side skirts, ducktail lip
parts.append(prim('cube', 'splitter', 'trim', loc=P(0, 2.05, 0.27), scale=(0.7, 0.12, 0.012)))
# interior: seats, dash, wheel
for sx in (1, -1):
    parts.append(prim('cube', 'seat', 'interior', loc=P(sx * 0.37, -0.45, 0.45), scale=(0.24, 0.25, 0.07)))
    parts.append(prim('cube', 'seatback', 'interior', loc=P(sx * 0.37, -0.72, 0.75), rot=(math.radians(-15), 0, 0), scale=(0.23, 0.06, 0.32)))
parts.append(prim('cube', 'dash', 'interior', loc=P(0, 0.55, 0.78), scale=(0.8, 0.2, 0.09)))
parts.append(prim('torus', 'steer', 'interior', loc=P(0.37, 0.28, 0.85), rot=(math.radians(70), 0, 0),
                  major_radius=0.17, minor_radius=0.02, major_segments=32, minor_segments=8))
parts.append(prim('cube', 'floor', 'interior', loc=P(0, -0.1, 0.3), scale=(0.62, 0.85, 0.02)))

select_only(body, *parts)
bpy.ops.object.join()
body = bpy.context.active_object
body.name = 'Body'

# --------------------------------------------------------------------------
# wheel (axis X, outer face +X) + caliper
# --------------------------------------------------------------------------
w_parts = []
# tyre: a squashed torus (hollow, so the rim face shows through)
tire = prim('torus', 'tire', 'tire', rot=(0, math.pi / 2, 0), major_radius=R_WHEEL - 0.075,
            minor_radius=0.075, major_segments=72, minor_segments=16)
tire.scale = (1.7, 1, 1)
select_only(tire)
bpy.ops.object.transform_apply(scale=True)
w_parts.append(tire)
w_parts.append(prim('cylinder', 'barrel', 'brake', loc=(0.005, 0, 0), rot=(0, math.pi / 2, 0), vertices=48,
                    radius=0.256, depth=0.24, end_fill_type='NOTHING'))
w_parts.append(prim('torus', 'lip', 'rim', loc=(0.118, 0, 0), rot=(0, math.pi / 2, 0),
                    major_radius=0.252, minor_radius=0.013, major_segments=64, minor_segments=8))
w_parts.append(prim('cylinder', 'disc', 'brake', loc=(0.02, 0, 0), rot=(0, math.pi / 2, 0), vertices=48, radius=0.215, depth=0.028))
w_parts.append(prim('cylinder', 'hub', 'rim', loc=(0.1, 0, 0), rot=(0, math.pi / 2, 0), vertices=24, radius=0.065, depth=0.05))
w_parts.append(prim('cylinder', 'cap', 'trim', loc=(0.128, 0, 0), rot=(0, math.pi / 2, 0), vertices=24, radius=0.032, depth=0.01))
for k in range(5):
    for off in (-0.07, 0.07):
        a = k * 2 * math.pi / 5 + off
        r_mid = 0.155
        w_parts.append(prim('cube', 'spoke', 'rim', loc=(0.103, math.cos(a) * r_mid, math.sin(a) * r_mid),
                            rot=(a + math.pi / 2, 0, 0), scale=(0.014, 0.012, 0.096)))
select_only(*w_parts)
bpy.ops.object.join()
wheel = bpy.context.active_object
wheel.name = 'Wheel'
select_only(wheel)
bpy.ops.object.shade_smooth()

caliper = prim('cube', 'Caliper', 'caliper', loc=(0.045, 0.13, 0.12), rot=(math.radians(45), 0, 0), scale=(0.03, 0.05, 0.085))
bev = caliper.modifiers.new('bev', 'BEVEL')
bev.width = 0.012
bev.segments = 3
apply_mods(caliper)

# --------------------------------------------------------------------------
# export
# --------------------------------------------------------------------------
select_only(body, wheel, caliper)
bpy.ops.export_scene.gltf(filepath=OUT, export_format='GLB', use_selection=True, export_apply=True, export_yup=True)
print('EXPORTED', OUT, 'body tris ~', sum(len(p.vertices) - 2 for p in body.data.polygons))

# --------------------------------------------------------------------------
# optional preview render (workbench, 4 wheels placed)
# --------------------------------------------------------------------------
if PREVIEW:
    wheel.hide_render = True
    caliper.hide_render = True
    for (fx, sx) in ((WB, 1), (WB, -1), (-WB, 1), (-WB, -1)):
        w = wheel.copy()
        w.data = wheel.data
        bpy.context.collection.objects.link(w)
        w.location = P(sx * TRACK, fx, R_WHEEL)
        w.rotation_euler = (0, 0, 0 if sx > 0 else math.pi)
        w.hide_render = False
    sc = bpy.context.scene
    sc.render.engine = 'BLENDER_WORKBENCH'
    sc.display.shading.light = 'STUDIO'
    sc.display.shading.color_type = 'MATERIAL'
    sc.display.shading.show_cavity = True
    sc.display.shading.show_shadows = True
    sc.render.resolution_x, sc.render.resolution_y = 1400, 800
    cam_d = bpy.data.cameras.new('cam')
    cam_d.lens = 50
    cam = bpy.data.objects.new('cam', cam_d)
    sc.collection.objects.link(cam)
    sc.camera = cam
    import mathutils
    for name, pos in (('34', (4.2, -5.0, 1.6)), ('side', (7.5, 0.0, 0.8)), ('rear', (-3.5, 5.2, 1.8))):
        cam.location = pos
        d = mathutils.Vector((0, 0, 0.6)) - cam.location
        cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
        sc.render.filepath = PREVIEW.replace('.png', '_' + name + '.png')
        bpy.ops.render.render(write_still=True)
    print('PREVIEW done')
