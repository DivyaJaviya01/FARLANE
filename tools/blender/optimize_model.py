"""
Shrinks a raw Poly Haven glTF (CC0) into a game-ready GLB for Neon Tide.

    D:\\Apps\\Blender\\blender.exe -b --factory-startup -P tools/blender/optimize_model.py -- \\
        <in.gltf> <out_dir> <name> [--kind tree|prop] [--keep obj1,obj2] [--tris N] [--lod1 N]
        [--tex 512] [--leaf-tex 1024] [--alpha leaves_alpha.png] [--leaves N] [--leaves1 N] [--preview out.png]

Writes <out_dir>/<name>.glb (LOD0) and, with --lod1, <out_dir>/<name>_lod1.glb
(geometry only: no textures, the game re-uses the LOD0 materials by name).

Trees (--kind tree):
  * Leaf cards (material name contains "leaves") are thinned to --leaves cards.
    Every kept card is rebuilt as a flat 2-triangle quad over its UV bounds
    (affine fit UV -> position), then scaled up to keep the canopy dense.
    The alpha map (--alpha) is merged into the leaf colour texture for cutout.
  * Bark materials keep their largest loose parts (trunk, big limbs; tiny twigs
    hide under leaves) and are collapse-decimated to the rest of --tris.
Props (--kind prop): selected objects (--keep) are joined and collapse-decimated.

Every material is rebuilt as a clean Principled graph (colour, ARM roughness /
metal, normal map) so the glTF exporter writes plain PBR textures, resized to
--tex px (leaf colour: --leaf-tex) and encoded as WebP. UV transforms (Mapping
nodes) are baked into the UVs. The result is re-centred: trunk/base centre at
the origin, ground at y = 0, +Y up.
"""
import bpy, bmesh, sys, math, random, argparse
import numpy as np

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument('src')
ap.add_argument('out_dir')
ap.add_argument('name')
ap.add_argument('--kind', default='prop')
ap.add_argument('--keep', default='')
ap.add_argument('--tris', type=int, default=2000)
ap.add_argument('--lod1', type=int, default=0)
ap.add_argument('--leaves', type=int, default=4000)
ap.add_argument('--leaves1', type=int, default=500)
ap.add_argument('--tex', type=int, default=512)
ap.add_argument('--leaf-tex', type=int, default=1024)
ap.add_argument('--alpha', default='')
ap.add_argument('--put', default='', help='obj=target: stand obj upright on top of target (e.g. a bin lid)')
ap.add_argument('--scale', type=float, default=1.0)
ap.add_argument('--quality', type=int, default=82, help='WebP quality')
ap.add_argument('--preview', default='')
A = ap.parse_args(argv)
random.seed(7)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=A.src)


def tri_count(objs):
    per = {}
    for o in objs:
        me = o.data
        me.calc_loop_triangles()
        mats = [m.name if m else '-' for m in me.materials]
        idx = np.zeros(len(me.loop_triangles), np.int32)
        me.loop_triangles.foreach_get('material_index', idx)
        for i, n in zip(*np.unique(idx, return_counts=True)):
            k = mats[i] if mats else '-'
            per[k] = per.get(k, 0) + int(n)
    return per


# --------------------------------------------------------------------------
# 1. pick objects, apply transforms, join
# --------------------------------------------------------------------------
keep = [k for k in A.keep.split(',') if k]  # exact names, or 'prefix*'


def wanted(n):
    return any(n.startswith(k[:-1]) if k.endswith('*') else n == k for k in keep)


meshes = [o for o in bpy.data.objects if o.type == 'MESH']
if keep:
    for o in meshes:
        if not wanted(o.name):
            bpy.data.objects.remove(o, do_unlink=True)
    meshes = [o for o in bpy.data.objects if o.type == 'MESH']
    missing = {k for k in keep if not k.endswith('*')} - {o.name for o in meshes}
    if missing or not meshes:
        raise SystemExit(f'missing objects: {missing}')
for o in list(bpy.data.objects):
    if o.type != 'MESH':
        bpy.data.objects.remove(o, do_unlink=True)

from mathutils import Matrix, Vector
for pair in [p for p in A.put.split(',') if p]:
    a, b = pair.split('=')
    oa, ob = bpy.data.objects[a], bpy.data.objects[b]
    wb = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    top = max(v.z for v in wb)
    cxy = sum((v for v in wb), Vector()) / 8
    la = [Vector(c) for c in oa.bound_box]
    lc = sum(la, Vector()) / 8
    zmin_a = min(v.z for v in la)
    oa.parent = None
    oa.matrix_world = Matrix.Translation((cxy.x - lc.x, cxy.y - lc.y, top - zmin_a - 0.03))

bpy.ops.object.select_all(action='DESELECT')
for o in meshes:
    mw = o.matrix_world.copy()
    o.parent = None
    o.matrix_world = mw
    o.data = o.data.copy()  # instanced meshes: make single-user before applying
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
if len(meshes) > 1:
    bpy.ops.object.join()
src = bpy.context.view_layer.objects.active
src.name = A.name
print('SOURCE tris', tri_count([src]))

# triangulate once (simplifies everything below)
bm = bmesh.new()
bm.from_mesh(src.data)
bmesh.ops.triangulate(bm, faces=bm.faces[:])
bm.to_mesh(src.data)
bm.free()

# --------------------------------------------------------------------------
# 2. materials: clean PBR graphs, baked UV transforms, resized textures
# --------------------------------------------------------------------------
def classify(img_name):
    n = img_name.lower()
    if 'nor' in n:
        return 'nor'
    if 'rough' in n or 'arm' in n:
        return 'arm'
    if 'diff' in n or 'col' in n:
        return 'diff'
    return None


def is_leaf(mat):
    return mat is not None and 'leaves' in mat.name.lower()


def resize(img, size):
    w, h = img.size
    if max(w, h) > size:
        f = size / max(w, h)
        img.scale(max(1, int(w * f)), max(1, int(h * f)))


def merge_alpha(img, path):
    """New RGBA image: colour from img, alpha from the luminance of a separate map.
    (A JPEG-backed image has no alpha plane, so writing alpha into it is lost on export.)"""
    w, h = img.size
    a = bpy.data.images.load(path)
    if tuple(a.size) != (w, h):
        a.scale(w, h)
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    ap_ = np.empty_like(px)
    a.pixels.foreach_get(ap_)
    px[3::4] = ap_[0::4]
    name = img.name
    img.name = name + '_rgb'
    out = bpy.data.images.new(name, w, h, alpha=True)
    out.alpha_mode = 'STRAIGHT'
    out.pixels.foreach_set(px)
    out.update()
    bpy.data.images.remove(a)
    return out


uv_xform = {}  # material index -> (scale_u, scale_v, off_u, off_v)
for mi, mat in enumerate(src.data.materials):
    if mat is None:
        continue
    nt = mat.node_tree
    tex = {}
    for n in nt.nodes:
        if n.type == 'MAPPING' and mi not in uv_xform:
            s = n.inputs['Scale'].default_value
            l = n.inputs['Location'].default_value
            uv_xform[mi] = (s[0], s[1], l[0], l[1])
        if n.type == 'TEX_IMAGE' and n.image:
            k = classify(n.image.name)
            if k and k not in tex:
                tex[k] = n.image
    leaf = is_leaf(mat)
    for k, img in tex.items():
        # colour space first: changing it later reloads the file and drops the resize
        if k != 'diff':
            img.colorspace_settings.name = 'Non-Color'
        resize(img, A.leaf_tex if (leaf and k == 'diff') else A.tex)
    if leaf and A.alpha and 'diff' in tex:
        tex['diff'] = merge_alpha(tex['diff'], A.alpha)

    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    bsdf.inputs['Metallic'].default_value = 0.0
    if 'diff' in tex:
        t = nt.nodes.new('ShaderNodeTexImage')
        t.image = tex['diff']
        nt.links.new(t.outputs['Color'], bsdf.inputs['Base Color'])
        if leaf:
            nt.links.new(t.outputs['Alpha'], bsdf.inputs['Alpha'])
    if 'arm' in tex:
        t = nt.nodes.new('ShaderNodeTexImage')
        t.image = tex['arm']
        sep = nt.nodes.new('ShaderNodeSeparateColor')
        nt.links.new(t.outputs['Color'], sep.inputs['Color'])
        nt.links.new(sep.outputs['Green'], bsdf.inputs['Roughness'])
        if A.kind == 'prop':
            nt.links.new(sep.outputs['Blue'], bsdf.inputs['Metallic'])
    if 'nor' in tex:
        t = nt.nodes.new('ShaderNodeTexImage')
        t.image = tex['nor']
        nm = nt.nodes.new('ShaderNodeNormalMap')
        nt.links.new(t.outputs['Color'], nm.inputs['Color'])
        nt.links.new(nm.outputs['Normal'], bsdf.inputs['Normal'])
    try:
        mat.surface_render_method = 'DITHERED'
    except Exception:
        pass

me = src.data
if uv_xform and me.uv_layers:
    uvl = me.uv_layers.active.data
    uv = np.empty(len(uvl) * 2, np.float32)
    uvl.foreach_get('uv', uv)
    uv = uv.reshape(-1, 2)
    pm = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get('material_index', pm)
    ls = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get('loop_start', ls)
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get('loop_total', lt)
    loop_mat = np.repeat(pm, lt)
    for mi, (su, sv, ou, ov) in uv_xform.items():
        sel = loop_mat == mi
        uv[sel, 0] = uv[sel, 0] * su + ou
        uv[sel, 1] = uv[sel, 1] * sv + ov
    uvl.foreach_set('uv', uv.ravel())

# --------------------------------------------------------------------------
# 3. re-centre: base centre at the origin, ground at 0
# --------------------------------------------------------------------------
co = np.empty(len(me.vertices) * 3, np.float32)
me.vertices.foreach_get('co', co)
co = co.reshape(-1, 3)
zmin = co[:, 2].min()
base = co[co[:, 2] < zmin + 0.4]
cx, cy = float(base[:, 0].mean()), float(base[:, 1].mean())
co -= np.array([cx, cy, zmin], np.float32)
co *= A.scale
me.vertices.foreach_set('co', co.ravel())
me.update()


# --------------------------------------------------------------------------
# helpers: islands, leaf quads, bark thinning
# --------------------------------------------------------------------------
def mesh_arrays(me):
    me.calc_loop_triangles()
    nt_ = len(me.loop_triangles)
    tv = np.empty(nt_ * 3, np.int32)
    me.loop_triangles.foreach_get('vertices', tv)
    tl = np.empty(nt_ * 3, np.int32)
    me.loop_triangles.foreach_get('loops', tl)
    tm = np.empty(nt_, np.int32)
    me.loop_triangles.foreach_get('material_index', tm)
    global TRI_POLY
    TRI_POLY = np.empty(nt_, np.int32)
    me.loop_triangles.foreach_get('polygon_index', TRI_POLY)
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', v)
    uvl = me.uv_layers.active.data
    uv = np.empty(len(uvl) * 2, np.float32)
    uvl.foreach_get('uv', uv)
    return tv.reshape(-1, 3), tl.reshape(-1, 3), tm, v.reshape(-1, 3), uv.reshape(-1, 2)


def islands(tris, nverts):
    """Connected components of triangles (shared vertices). Returns label per tri."""
    par = list(range(nverts))

    def find(a):
        r = a
        while par[r] != r:
            r = par[r]
        while par[a] != r:
            par[a], a = r, par[a]
        return r
    for a, b, c in tris.tolist():
        ra, rb = find(a), find(b)
        if ra != rb:
            par[ra] = rb
        rc = find(c)
        if rc != rb:
            par[rc] = rb
    roots = np.array([find(t) for t in tris[:, 0].tolist()])
    _, lab = np.unique(roots, return_inverse=True)
    return lab


def leaf_quads(tv, tl, v, uv, lab, n_keep, scale):
    """One UV-bounds quad per kept island. Returns verts (N*4,3), uvs (N*4,2)."""
    order = np.argsort(lab, kind='stable')
    lab_s = lab[order]
    starts = np.flatnonzero(np.r_[True, lab_s[1:] != lab_s[:-1]])
    ends = np.r_[starts[1:], len(lab_s)]
    ids = list(range(len(starts)))
    random.shuffle(ids)
    ids = ids[:n_keep]
    qv, quv = [], []
    for i in ids:
        t = order[starts[i]:ends[i]]
        loops = tl[t].ravel()
        verts = tv[t].ravel()
        P = v[verts]
        U = uv[loops]
        M = np.c_[U, np.ones(len(U))]
        A_, res, rank, _ = np.linalg.lstsq(M, P, rcond=None)
        if rank < 3:
            continue
        u0, v0 = U.min(0)
        u1, v1 = U.max(0)
        cuv = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], np.float32)
        q = np.c_[cuv, np.ones(4)] @ A_
        c = q.mean(0)
        q = c + (q - c) * scale
        qv.append(q)
        quv.append(cuv)
    return np.concatenate(qv).astype(np.float32), np.concatenate(quv).astype(np.float32)


def build_tree_lod(src, n_leaves, bark_tris, label):
    me = src.data
    tv, tl, tm, v, uv = mesh_arrays(me)
    mats = list(me.materials)
    out_v, out_uv, out_f, out_m = [], [], [], []
    base = 0
    leaf_total = 0
    for mi, mat in enumerate(mats):
        sel = np.flatnonzero(tm == mi)
        if len(sel) == 0 or not is_leaf(mat):
            continue
        lab = islands(tv[sel], len(v))
        n_isl = lab.max() + 1
        leaf_total += n_isl
        keep_n = min(n_isl, n_leaves)
        frac = keep_n / n_isl
        s = min(5.5, (1 / frac) ** 0.47)
        qv, quv = leaf_quads(tv[sel], tl[sel], v, uv, lab, keep_n, s)
        n = len(qv) // 4
        f = np.arange(n * 4).reshape(-1, 4) + base
        out_v.append(qv); out_uv.append(quv)
        out_f += [(a, b, c) for a, b, c, d in f.tolist()] + [(a, c, d) for a, b, c, d in f.tolist()]
        out_m += [mi] * (2 * n)
        base += n * 4
        print(f'  [{label}] leaves {mat.name}: {n}/{n_isl} cards, scale {s:.2f}')

    # leaves mesh
    lm = bpy.data.meshes.new(f'{A.name}_{label}_leaves')
    allv = np.concatenate(out_v) if out_v else np.zeros((0, 3), np.float32)
    lm.from_pydata(allv.tolist(), [], out_f)
    for m in mats:
        lm.materials.append(m)
    lm.polygons.foreach_set('material_index', np.array(out_m, np.int32))
    uvl = lm.uv_layers.new(name='UVMap')
    alluv = np.concatenate(out_uv) if out_uv else np.zeros((0, 2), np.float32)
    # from_pydata loop order == face vertex order
    loops_v = np.empty(len(lm.loops), np.int32)
    lm.loops.foreach_get('vertex_index', loops_v)
    uvl.data.foreach_set('uv', alluv[loops_v].ravel())
    lm.update()
    leaves_obj = bpy.data.objects.new(f'{label}_leaves', lm)
    bpy.context.scene.collection.objects.link(leaves_obj)

    # bark: per material keep the biggest parts, then decimate
    bark_objs = []
    bark_mats = [(mi, m) for mi, m in enumerate(mats) if m is not None and not is_leaf(m)]
    weights = {mi: math.sqrt(max(1, int((tm == mi).sum()))) for mi, _ in bark_mats}
    wsum = sum(weights.values()) or 1
    for mi, mat in bark_mats:
        sel = np.flatnonzero(tm == mi)
        if len(sel) == 0:
            continue
        budget = max(200, int(bark_tris * weights[mi] / wsum))
        lab = islands(tv[sel], len(v))
        n_isl = lab.max() + 1
        # rank islands by bounding-box diagonal
        P = v[tv[sel]]  # (t,3,3)
        lo = np.full((n_isl, 3), 1e9, np.float32); hi = np.full((n_isl, 3), -1e9, np.float32)
        np.minimum.at(lo, lab, P.min(1)); np.maximum.at(hi, lab, P.max(1))
        size = np.linalg.norm(hi - lo, axis=1)
        max_parts = max(1, budget // 16)
        keep_ids = set(np.argsort(-size)[:max_parts].tolist())
        keep_t = sel[np.isin(lab, list(keep_ids))]
        bmm = bmesh.new()
        bmm.from_mesh(me)
        bmm.faces.ensure_lookup_table()
        # loop_triangles == faces here (mesh was triangulated)
        keep_mask = np.zeros(len(bmm.faces), bool)
        keep_mask[TRI_POLY[keep_t]] = True
        bmesh.ops.delete(bmm, geom=[f for f in bmm.faces if not keep_mask[f.index]], context='FACES')
        bm_me = bpy.data.meshes.new(f'{label}_{mat.name}')
        bmm.to_mesh(bm_me)
        bmm.free()
        for m in mats:
            bm_me.materials.append(m)
        o = bpy.data.objects.new(f'{label}_{mat.name}', bm_me)
        bpy.context.scene.collection.objects.link(o)
        cur = len(bm_me.polygons)
        if cur > budget:
            mod = o.modifiers.new('dec', 'DECIMATE')
            mod.ratio = budget / cur
            mod.use_collapse_triangulate = True
            bpy.context.view_layer.objects.active = o
            bpy.ops.object.select_all(action='DESELECT')
            o.select_set(True)
            bpy.ops.object.modifier_apply(modifier='dec')
        print(f'  [{label}] bark {mat.name}: kept {len(keep_ids)}/{n_isl} parts -> {len(o.data.polygons)} tris')
        bark_objs.append(o)

    bpy.ops.object.select_all(action='DESELECT')
    for o in bark_objs + [leaves_obj]:
        o.select_set(True)
    bpy.context.view_layer.objects.active = leaves_obj
    bpy.ops.object.join()
    res = bpy.context.view_layer.objects.active
    res.name = A.name if label == 'lod0' else f'{A.name}_lod1'
    # shade smooth bark, flat leaves are fine with smooth too (4 verts, coplanar)
    res.data.shade_smooth()
    return res


def build_prop_lod(src, tris, label):
    o = src.copy()
    o.data = src.data.copy()
    bpy.context.scene.collection.objects.link(o)
    cur = len(o.data.polygons)
    if cur > tris:
        mod = o.modifiers.new('dec', 'DECIMATE')
        mod.ratio = tris / cur
        mod.use_collapse_triangulate = True
        bpy.ops.object.select_all(action='DESELECT')
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.modifier_apply(modifier='dec')
    # decimation leaves the scan's custom normals wrong: re-derive them by angle
    with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o]):
        try:
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
        except Exception:
            pass
    o.data.shade_smooth()
    try:
        o.data.set_sharp_from_angle(angle=math.radians(40))
    except Exception:
        pass
    o.name = A.name if label == 'lod0' else f'{A.name}_lod1'
    return o


def export(obj, path, images):
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    kw = dict(filepath=path, export_format='GLB', use_selection=True, export_apply=True,
              export_yup=True, export_texcoords=True, export_normals=True, export_tangents=False,
              export_materials='EXPORT', export_image_format='WEBP' if images else 'NONE',
              export_draco_mesh_compression_enable=False)
    try:
        bpy.ops.export_scene.gltf(**kw, export_image_quality=A.quality)
    except TypeError:
        bpy.ops.export_scene.gltf(**kw)
    import os
    print(f'EXPORT {path} {os.path.getsize(path) / 1e6:.2f} MB tris {tri_count([obj])} total {sum(tri_count([obj]).values())}')


# --------------------------------------------------------------------------
# 4. build + export
# --------------------------------------------------------------------------
import os
os.makedirs(A.out_dir, exist_ok=True)
src.hide_set(True)
if A.kind == 'tree':
    leaf_budget = A.leaves * 2
    lod0 = build_tree_lod(src, A.leaves, max(400, A.tris - leaf_budget), 'lod0')
    lod1 = build_tree_lod(src, A.leaves1, max(150, A.lod1 - A.leaves1 * 2), 'lod1') if A.lod1 else None
else:
    lod0 = build_prop_lod(src, A.tris, 'lod0')
    lod1 = build_prop_lod(src, A.lod1, 'lod1') if A.lod1 else None

bpy.data.objects.remove(src, do_unlink=True)
for o in (lod0, lod1):
    if o:
        o.hide_set(False)
if lod1:
    lod1.hide_set(True)
export(lod0, os.path.join(A.out_dir, A.name + '.glb'), True)
if lod1:
    lod1.hide_set(False)
    export(lod1, os.path.join(A.out_dir, A.name + '_lod1.glb'), False)

# --------------------------------------------------------------------------
# 5. optional preview render (LOD0 left, LOD1 right)
# --------------------------------------------------------------------------
if A.preview:
    from mathutils import Vector
    sc = bpy.context.scene
    dims = lod0.dimensions
    if lod1:
        lod1.location.x = dims.x * 1.1
    cam_d = bpy.data.cameras.new('cam')
    cam = bpy.data.objects.new('cam', cam_d)
    sc.collection.objects.link(cam)
    sc.camera = cam
    span = dims.x * (2.2 if lod1 else 1.1)
    h = dims.z
    target = Vector(((dims.x * 0.55) if lod1 else 0, 0, h * 0.5))
    cam_d.lens = 50
    dist = max(span, h) * 1.9
    cam.location = target + Vector((0, -dist, h * 0.15))
    cam.rotation_euler = (target - cam.location).to_track_quat('-Z', 'Y').to_euler()
    sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN'))
    sun.data.energy = 4
    sun.rotation_euler = (0.8, 0.2, 0.6)
    sc.collection.objects.link(sun)
    world = bpy.data.worlds.new('w')
    sc.world = world
    try:
        world.color = (0.5, 0.6, 0.7)
    except Exception:
        pass
    sc.render.engine = 'BLENDER_EEVEE' if 'BLENDER_EEVEE' in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items] else 'BLENDER_EEVEE_NEXT'
    sc.render.resolution_x, sc.render.resolution_y = 900, 600
    sc.render.filepath = A.preview
    bpy.ops.render.render(write_still=True)
    print('PREVIEW', A.preview)
