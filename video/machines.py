"""Outside the Zoo, the machines: an animated stage of imaginary instruments,
each moving in time with the sounds it 'makes'. Runs inside Blender:

    blender -b -P video/machines.py -- EVENTS.json OUT_DIR [--start F --end F]
            [--still SECONDS] [--res 1920x1080] [--samples 24]

Every sound in the song is logged as an event (time, length, kind, pitch) by
songs/outside_the_zoo.py. Here each kind of event drives a machine: hammers
and sticks wind up before the hit and land on it, strings and tubes glow and
shimmer while they ring, slides travel along the neck to each pitch. All
motion is computed per frame with numpy and written as dense keyframes.
"""

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np

FPS = 30
TAU = 2 * math.pi


# ======================================================================= args

def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    opts = {"events": argv[0], "out": argv[1], "start": None, "end": None, "still": None,
            "res": "1920x1080", "samples": 24, "blend": None}
    i = 2
    while i < len(argv):
        k = argv[i].lstrip("-")
        opts[k] = argv[i + 1]
        i += 2
    return opts


# =================================================================== timing

class Clock:
    def __init__(self, duration: float):
        self.n = int(math.ceil(duration * FPS)) + 1
        self.t = np.arange(self.n) / FPS  # frame f (from 1) shows time (f - 1) / FPS

    def frames(self, a: float, b: float) -> slice:
        return slice(max(int(math.floor(a * FPS)), 0), min(int(math.ceil(b * FPS)) + 1, self.n))


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def hit_frames(times):
    """Hit times snapped to the frame that shows them (several hits in one
    frame count once)."""
    return sorted({int(math.floor(te * FPS)) for te in times})


def strike_curve(clk: Clock, times, lift=1.0, rest=0.25, windup=0.45, settle=0.5):
    """Hammer height over time: 0 = touching the target at each hit. The
    motion is continuous, with no jumps: after a hit the head rebounds and
    eases up to its rest height, hovers, then winds up and drops onto the
    next hit. Hits too close for that make one smooth arc from hit to hit,
    lower the faster they come."""
    y = np.full(clk.n, rest * lift)
    hits = hit_frames(times)
    if not hits:
        return y

    def windup_to(b):
        w = min(int(round(windup * FPS)), b)
        u = np.arange(w + 1) / max(w, 1)
        y[b - w:b + 1] = np.where(u < 0.75, rest * lift + (lift - rest * lift) * smoothstep(u / 0.75),
                                  lift * (1 - ((u - 0.75) / 0.25) ** 2))

    def settle_from(a, b=None):
        n = int(round(settle * FPS))
        b = min(a + n, clk.n - 1) if b is None else b
        x = np.arange(b - a + 1) / n
        y[a:b + 1] = rest * lift * (1 - (1 - x) ** 2)

    windup_to(hits[0])
    for a, b in zip(hits, hits[1:]):
        g = (b - a) / FPS
        if g > windup + settle:
            settle_from(a)
            windup_to(b)
        else:
            u = np.arange(b - a + 1) / (b - a)
            y[a:b + 1] = lift * min(1.0, g / 0.5) * 4 * u * (1 - u)
    settle_from(hits[-1])
    return y


def hermite(clk: Clock, keys):
    """Evaluate a C1 path through (time, value, velocity) keys; holds the
    first and last values outside them."""
    keys = sorted(keys)
    kt = np.array([k[0] for k in keys])
    kp = np.array([k[1] for k in keys])
    kv = np.array([k[2] for k in keys])
    t = clk.t
    i = np.clip(np.searchsorted(kt, t, side="right") - 1, 0, len(kt) - 2)
    h = np.maximum(kt[i + 1] - kt[i], 1e-6)
    u = np.clip((t - kt[i]) / h, 0, 1)
    h00, h10 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u
    h01, h11 = -2 * u**3 + 3 * u**2, u**3 - u**2
    return h00 * kp[i] + h10 * h * kv[i] + h01 * kp[i + 1] + h11 * h * kv[i + 1]


def pick_curve(clk: Clock, times, reach=0.18, full_gap=0.3):
    """Alternate picking: the pick sweeps through the string at each picked
    note (0 = on the string), coming to rest on the far side (+1 above /
    -1 below) and starting back in time for the next note, which it plays
    in the other direction. Fast notes make shorter strokes. Position and
    velocity are continuous, so acceleration stays finite."""
    hits = [f / FPS for f in hit_frames(times)]
    if not hits:
        return np.ones(clk.n)
    side = 1.0                                   # starts above: a downstroke
    gaps = np.diff(hits)
    keys = [(hits[0] - reach, side, 0.0)]
    for k, te in enumerate(hits):
        before = gaps[k - 1] if k else 2 * reach
        after = gaps[k] if k < len(gaps) else 2 * reach
        hb, ha = min(before / 2, reach), min(after / 2, reach)
        ab, aa = min(1.0, before / full_gap), min(1.0, after / full_gap)
        # crossing speed of a half-sine stroke, averaged over both sides
        v = -side * min(np.pi / 4 * (ab / hb + aa / ha), 2.5 * min(ab / hb, aa / ha))
        keys.append((te, 0.0, v))
        side = -side
        keys.append((te + ha, side * aa, 0.0))  # rest on the far side
        if k < len(gaps) and gaps[k] > 2 * reach:
            keys.append((hits[k + 1] - ha, side * aa, 0.0))
    return hermite(clk, keys)


def ring_curve(clk: Clock, hits, decay=0.3, attack=0.01):
    """Sum of decaying envelopes; `hits` are (time, amplitude)."""
    y = np.zeros(clk.n)
    for te, a in hits:
        s = clk.frames(te, te + 6 * decay)
        x = clk.t[s] - te
        y[s] += a * np.where(x < 0, 0, np.minimum(x / attack, 1) * np.exp(-np.maximum(x, 0) / decay))
    return y


def hold_curve(clk: Clock, notes, attack=0.03, release=0.15, sustain=1.0, decay=0.4):
    """Envelope that follows held notes; `notes` are (time, dur, amplitude)."""
    y = np.zeros(clk.n)
    for te, d, a in notes:
        s = clk.frames(te, te + d + 5 * release)
        x = clk.t[s] - te
        on = np.minimum(np.maximum(x, 0) / attack, 1)
        body = sustain + (1 - sustain) * np.exp(-np.maximum(x, 0) / decay)
        off = np.where(x > d, np.exp(-(x - d) / release), 1.0)
        y[s] = np.maximum(y[s], a * on * body * off * (x >= 0))
    return y


def since(clk: Clock, times):
    """Seconds since the most recent hit at each frame (large before the first)."""
    times = np.sort(np.asarray(times, float))
    k = np.searchsorted(times, clk.t, side="right") - 1
    return np.where(k >= 0, clk.t - times[np.maximum(k, 0)], 1e3)


def wobble(clk: Clock, env, rate, times, phase=0.0):
    """Swaying that starts from rest at each hit, so a struck object is
    exactly where the stick lands and only moves afterwards."""
    return env * np.sin(TAU * rate * since(clk, times) + phase) * (since(clk, times) < 1e3)


def shimmer(clk: Clock, env, rate=11.0):
    """A string 'blur': alternating thickness so a vibrating string reads on screen."""
    return env * (0.65 + 0.35 * np.sin(TAU * rate * clk.t) ** 2)


# ============================================================== keyframing

def _fcurves(id_data):
    ad = id_data.animation_data
    act = ad.action
    try:
        from bpy_extras.anim_utils import action_get_channelbag_for_slot
        return action_get_channelbag_for_slot(act, ad.action_slot).fcurves
    except Exception:
        return act.fcurves


def animate(id_data, path: str, values, index: int = -1, eps=1e-4):
    """Write one value per frame (frame 1 = t 0), dropping repeats."""
    values = np.asarray(values, dtype=np.float64)
    if index >= 0:
        getattr(id_data, path)[index] = values[0]
        id_data.keyframe_insert(path, index=index, frame=1)
    else:
        id_data.keyframe_insert(path, frame=1)
    fc = _fcurves(id_data).find(path, index=max(index, 0))
    keep = np.ones(len(values), bool)
    same = np.abs(np.diff(values)) < eps
    keep[1:-1] = ~(same[:-1] & same[1:])
    frames = np.nonzero(keep)[0]
    kp = fc.keyframe_points
    kp.add(len(frames) - 1)
    co = np.empty(2 * len(frames))
    co[0::2] = frames + 1
    co[1::2] = values[frames]
    kp.foreach_set("co", co)
    kp.foreach_set("interpolation", [1] * len(frames))  # LINEAR
    fc.update()


def animate_glow(obj, values):
    obj["glow"] = float(values[0])
    animate(obj, '["glow"]', values)


# =============================================================== materials

MATS = {}


def material(name, color, metal=0.0, rough=0.4, glow=None, strength=12.0, coat=0.0, alpha=1.0):
    """Principled material; if `glow` is set the object's 'glow' property
    (0..1+) drives an emission of that colour, so each object lights on its own."""
    if name in MATS:
        return MATS[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Roughness"].default_value = rough
    if coat:
        bsdf.inputs["Coat Weight"].default_value = coat
    if alpha < 1:
        bsdf.inputs["Alpha"].default_value = alpha
        try:
            m.surface_render_method = "BLENDED"
        except Exception:
            pass
    if glow is not None:
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_type = "OBJECT"
        attr.attribute_name = "glow"
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = strength
        nt.links.new(attr.outputs["Fac"], mul.inputs[0])
        bsdf.inputs["Emission Color"].default_value = (*glow, 1)
        nt.links.new(mul.outputs[0], bsdf.inputs["Emission Strength"])
    MATS[name] = m
    return m


def mats():
    return dict(
        chrome=material("chrome", (0.9, 0.9, 0.92), 1.0, 0.12),
        steel=material("steel", (0.55, 0.57, 0.6), 1.0, 0.3),
        brass=material("brass", (0.95, 0.7, 0.32), 1.0, 0.18),
        copper=material("copper", (0.95, 0.5, 0.35), 1.0, 0.22),
        black=material("black", (0.02, 0.02, 0.025), 0.0, 0.25, coat=1.0),
        wood=material("wood", (0.35, 0.14, 0.05), 0.0, 0.35, coat=0.8),
        red=material("red", (0.6, 0.03, 0.03), 0.0, 0.3, coat=1.0),
        blue=material("blue", (0.03, 0.12, 0.55), 0.0, 0.3, coat=1.0),
        ivory=material("ivory", (0.85, 0.82, 0.72), 0.0, 0.35),
        drumhead=material("drumhead", (0.85, 0.85, 0.8), 0.0, 0.55, glow=(1.0, 0.85, 0.6), strength=3),
        cymbal=material("cymbal", (0.95, 0.72, 0.3), 1.0, 0.22, glow=(1.0, 0.75, 0.3), strength=4),
        string=material("string", (0.8, 0.8, 0.85), 1.0, 0.2, glow=(1.0, 0.55, 0.15), strength=25),
        bass_string=material("bass_string", (0.6, 0.6, 0.6), 1.0, 0.3, glow=(0.3, 0.6, 1.0), strength=20),
        harp_string=material("harp_string", (0.7, 0.7, 0.75), 1.0, 0.25, glow=(0.6, 0.4, 1.0), strength=30),
        tube=material("tube", (0.75, 0.78, 0.8), 1.0, 0.15, glow=(0.4, 1.0, 0.8), strength=6),
        horn_glow=material("horn_glow", (0.2, 0.08, 0.02), 0.0, 0.5, glow=(1.0, 0.45, 0.1), strength=18),
        pad=material("pad", (0.05, 0.05, 0.07), 0.0, 0.3, glow=(1.0, 0.1, 0.5), strength=14),
        pad2=material("pad2", (0.05, 0.05, 0.07), 0.0, 0.3, glow=(0.1, 0.8, 1.0), strength=14),
        resonator=material("resonator", (0.1, 0.12, 0.15), 0.0, 0.05, glow=(0.2, 0.5, 1.0), strength=10,
                           alpha=0.55),
        lamp=material("lamp", (0.1, 0.1, 0.1), 0.0, 0.4, glow=(1.0, 0.25, 0.1), strength=30),
        eye=material("eye", (0.02, 0.02, 0.02), 0.0, 0.2, glow=(0.3, 1.0, 0.3), strength=20),
        coil=material("coil", (0.6, 0.35, 0.2), 1.0, 0.3, glow=(0.5, 0.7, 1.0), strength=20),
        floor=material("floor", (0.012, 0.014, 0.022), 0.0, 0.18),
        plinth=material("plinth", (0.05, 0.055, 0.07), 0.3, 0.3),
    )


# ============================================================== geometry

def _finish(obj, mat, parent, smooth=True, bevel=0.0):
    if mat is not None:
        obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    if smooth:
        for p in obj.data.polygons:
            p.use_smooth = True
    if bevel:
        m = obj.modifiers.new("bevel", "BEVEL")
        m.width = bevel
        m.segments = 3
        m.limit_method = "ANGLE"
    return obj


def cube(loc, size, mat=None, parent=None, rot=(0, 0, 0), bevel=0.02):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc, rotation=rot)
    o = bpy.context.object
    o.scale = size
    return _finish(o, mat, parent, smooth=False, bevel=bevel)


def cyl(loc, r, depth, mat=None, parent=None, rot=(0, 0, 0), verts=48, smooth=True):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=depth, location=loc,
                                        rotation=rot)
    o = _finish(bpy.context.object, mat, parent, smooth=False)
    if smooth:  # smooth the sides, keep the caps flat
        for p in o.data.polygons:
            p.use_smooth = len(p.vertices) == 4
    return o


def cone(loc, r1, r2, depth, mat=None, parent=None, rot=(0, 0, 0), verts=48):
    bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=r1, radius2=r2, depth=depth,
                                    location=loc, rotation=rot)
    o = _finish(bpy.context.object, mat, parent, smooth=False)
    for p in o.data.polygons:
        p.use_smooth = len(p.vertices) == 4
    return o


def sphere(loc, r, mat=None, parent=None, scale=(1, 1, 1)):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=loc, segments=32, ring_count=16)
    o = bpy.context.object
    o.scale = scale
    return _finish(o, mat, parent)


def torus(loc, major, minor, mat=None, parent=None, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_torus_add(major_radius=major, minor_radius=minor, location=loc,
                                     rotation=rot, major_segments=64, minor_segments=16)
    return _finish(bpy.context.object, mat, parent)


def empty(loc, parent=None, rot=(0, 0, 0)):
    o = bpy.data.objects.new("pivot", None)
    bpy.context.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = rot
    if parent is not None:
        o.parent = parent
    return o


def rod_between(a, b, r, mat, parent=None):
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    length = float(np.linalg.norm(d))
    mid = (a + b) / 2
    o = cyl(tuple(mid), r, length, mat, parent, verts=16)
    o.rotation_mode = "QUATERNION"
    z = np.array([0, 0, 1.0])
    axis = np.cross(z, d / length)
    s = np.linalg.norm(axis)
    angle = math.atan2(s, float(np.dot(z, d / length)))
    if s < 1e-9:
        axis = np.array([1.0, 0, 0])
    else:
        axis /= s
    o.rotation_quaternion = (math.cos(angle / 2), *(axis * math.sin(angle / 2)))
    return o


def plinth(x, y, r, h=0.12):
    cyl((x, y, h / 2), r, h, MATS["plinth"])
    torus((x, y, h), r, 0.025, MATS["chrome"])


# ================================================================ machines

def built_since(before: set):
    return [o for o in bpy.data.objects if o.name not in before]


def scaled(fn, origin, scale, *args, **kw):
    """Build a machine, then scale everything it made about its floor centre."""
    before = {o.name for o in bpy.data.objects}
    fn(*args, origin=origin, **kw)
    root = empty((origin[0], origin[1], 0))
    root.name = fn.__name__
    bpy.context.view_layer.update()
    for o in built_since(before):
        if o.parent is None and o is not root:
            o.parent = root
            o.matrix_parent_inverse = root.matrix_world.inverted()
    root.scale = (scale, scale, scale)

def by_kind(events, *kinds, **match):
    return [e for e in events if e["kind"] in kinds
            and all(e.get(k) == v for k, v in match.items())]


CONTACTS = []  # (striker head, contact empty, hit times), checked after building
TRACKS = {}    # machine -> (frames, 3) point where its sound is coming from (local coords)


def striker(contact, pivot, head_r, rod_mat, head_mat, rod_r=0.015, parent=None, head_scale=None):
    """A stick, beater or hammer on a pivot, aimed so its head touches
    `contact` (a point on the target's surface) exactly when the swing is 0.
    The head centre sits one head radius off the surface, along the rod.
    Returns the swing empty: rotating it about its local X lifts the head up
    and away in the vertical plane of the rod."""
    P = np.array(pivot, float)
    C = np.array(contact, float)
    d = C - P
    d /= np.linalg.norm(d)
    head = C - d * head_r          # head centre, just touching the surface
    length = float(np.linalg.norm(head - P))
    y = -d                          # local -Y points along the rod to the head
    x = np.cross(y, (0, 0, 1.0))
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    if z[2] < 0:                    # local +Z up-ish, so negative X rotation lifts
        x, z = -x, -z
    from mathutils import Matrix
    rot = Matrix(((x[0], y[0], z[0]), (x[1], y[1], z[1]), (x[2], y[2], z[2]))).to_euler()
    mount = empty(tuple(P), parent, rot=tuple(rot))
    sw = empty((0, 0, 0), mount)
    cyl((0, 0, 0), max(rod_r * 2.4, 0.03), 0.08, MATS["steel"], mount, rot=(0, math.pi / 2, 0),
        verts=20)
    cyl((0, -length / 2, 0), rod_r, length, rod_mat, sw, rot=(math.pi / 2, 0, 0), verts=16)
    h = sphere((0, -length, 0), head_r, head_mat, sw)
    if head_scale:
        h.scale = head_scale
    tip = empty(tuple(C), parent)
    tip.name = "contact"
    sw["contact"] = tip.name
    return sw, h, tip


def swing(sw, curve, angle_up):
    """curve 0 = head on the target; 1 = lifted by angle_up radians."""
    animate(sw, "rotation_euler", -angle_up * np.asarray(curve), index=0)


def strike(clk, contact, pivot, head_r, rod_mat, head_mat, times, angle=0.7, rod_r=0.015,
           parent=None, **curve_kw):
    sw, h, tip = striker(contact, pivot, head_r, rod_mat, head_mat, rod_r, parent)
    swing(sw, strike_curve(clk, times, **curve_kw), angle)
    CONTACTS.append((h, tip, list(times), head_r))
    return sw


def check_contacts():
    """Measure the gap between each head and its target at real hit times."""
    sc = bpy.context.scene
    worst = []
    for h, tip, times, r in CONTACTS:
        for t in times[:: max(len(times) // 6, 1)][:6]:
            f = int(math.floor(t * FPS)) + 1
            sc.frame_set(f)
            gap = (h.matrix_world.translation - tip.matrix_world.translation).length
            scale = h.matrix_world.to_scale()[0]
            worst.append((abs(gap - r * scale), h.parent.parent.name if h.parent.parent else "", t))
    worst.sort(reverse=True)
    print(f"contact check: {len(worst)} hits, worst gap {worst[0][0] * 100:.1f} cm" if worst
          else "contact check: no strikers")


# -------------------------------------------------------------- lead guitar

def lead_guitar(clk, events, origin=(0.0, 0.0)):
    """The slide-ray: one long string over a chrome neck. A glowing slide
    carriage travels to each pitch; a pick arm at the bridge flicks each
    picked note; hammer-ons and slides just move the carriage."""
    ox, oy = origin
    notes = by_kind(events, "guitar")
    lo, hi, x0, x1 = 55, 92, -2.6, 2.4
    xpos = lambda m: x0 + (np.asarray(m, float) - lo) / (hi - lo) * (x1 - x0)
    z = 1.35
    plinth(ox, oy, 1.6)
    for x in (-2.4, 2.4):
        cyl((ox + x * 0.8, oy, z / 2), 0.07, z - 0.1, MATS["chrome"], verts=24)
    cube((ox - 0.15, oy, z - 0.08), (5.9, 0.34, 0.12), MATS["wood"])
    for k in range(1, 20):  # inlaid markers at the semitone positions
        x = float(xpos(lo + 2 * k))
        if x < x1:
            cube((ox + x, oy - 0.1, z - 0.015), (0.015, 0.1, 0.01), MATS["ivory"], bevel=0)
    cube((ox + 2.75, oy, z + 0.05), (0.18, 0.3, 0.12), MATS["chrome"])   # bridge
    cube((ox - 3.05, oy, z + 0.05), (0.18, 0.3, 0.12), MATS["chrome"])   # nut
    string = cyl((ox - 0.15, oy, z + 0.1), 0.012, 5.8, MATS["string"], rot=(0, math.pi / 2, 0),
                 verts=12)
    # bridge pickup and amp-like body
    cube((ox + 2.2, oy, z - 0.25), (0.6, 0.5, 0.32), MATS["red"])
    cube((ox + 2.2, oy - 0.05, z + 0.02), (0.12, 0.28, 0.04), MATS["black"], bevel=0.01)

    # slide carriage
    carriage = empty((ox, oy, z + 0.1))
    torus((0, 0, 0), 0.07, 0.025, MATS["chrome"], carriage, rot=(0, math.pi / 2, 0))
    cube((0, 0, 0.17), (0.12, 0.2, 0.22), MATS["chrome"], carriage)
    glow_ball = sphere((0, 0, 0.32), 0.06, MATS["lamp"], carriage)
    rod_between((0, 0.1, 0.17), (0, 0.45, 0.6), 0.02, MATS["steel"], carriage)

    # pitch track: slides glide at the onset; picked notes jump just before
    pitch = np.full(clk.n, np.nan)
    env_notes, picks = [], []
    prev_end, prev_m = None, None
    for e in notes:
        t, d, m = e["t"], e["dur"], e["midi"]
        s = clk.frames(t, t + d)
        pitch[s] = m
        if prev_m is not None and not e["picked"]:
            g = 0.07 if "slide" in e["flags"] else 0.03
            sg = clk.frames(t, t + g)
            pitch[sg] = prev_m + (m - prev_m) * smoothstep((clk.t[sg] - t) / g)
        if e["picked"]:
            picks.append(t)
            if prev_m is not None:  # travel during the gap before the note
                gap = max(t - prev_end, 1e-3)
                w = min(0.12, gap)
                sg = clk.frames(t - w, t)
                pitch[sg] = prev_m + (m - prev_m) * smoothstep((clk.t[sg] - (t - w)) / w)
        if d > 0.22:  # vibrato wiggle on long notes
            sv = clk.frames(t + 0.15, t + d)
            pitch[sv] += 0.3 * np.sin(TAU * 5.5 * (clk.t[sv] - t))
        if "dip" in e["flags"] and d > 0.4:
            w = min(0.35, d / 2)
            sd = clk.frames(t + d - w, t + d)
            pitch[sd] -= 1.2 * np.sin(np.pi * np.clip((clk.t[sd] - (t + d - w)) / w, 0, 1))
        env_notes.append((t, d, 1.0 if e["picked"] else 0.75))
        prev_end, prev_m = t + d, m
    idx = np.where(np.isnan(pitch), 0, np.arange(clk.n))
    np.maximum.accumulate(idx, out=idx)
    pitch = pitch[idx]
    pitch[np.isnan(pitch)] = notes[0]["midi"]
    animate(carriage, "location", ox + xpos(pitch), index=0)
    TRACKS["lead_guitar"] = np.stack([ox + xpos(pitch), np.full(clk.n, oy),
                                      np.full(clk.n, z + 0.1)], 1)
    env = hold_curve(clk, env_notes, attack=0.01, release=0.12, sustain=0.6, decay=0.5)
    animate_glow(string, env * 1.2)
    animate_glow(glow_ball, 0.15 + env)
    animate(string, "scale", 1 + 2.5 * shimmer(clk, env), index=0)
    animate(string, "scale", 1 + 2.5 * shimmer(clk, env, 13), index=1)

    # pick on a pendulum above the string near the bridge: it sweeps across
    # the string (parallel to the neck, like a picking hand), down and up
    # strokes in turn, and passes through the string at each picked note
    sz, arm = z + 0.1, 0.62
    px = ox + 2.45
    for dy in (-0.3, 0.3):
        rod_between((px - 0.05, oy + dy, z - 0.02), (px - 0.05, oy + dy, sz + arm + 0.05), 0.018,
                    MATS["chrome"])
    rod_between((px - 0.05, oy - 0.3, sz + arm + 0.05), (px - 0.05, oy + 0.3, sz + arm + 0.05),
                0.018, MATS["chrome"])
    mount = empty((px, oy, sz + arm))
    cyl((0, 0, 0), 0.035, 0.1, MATS["steel"], mount, rot=(0, math.pi / 2, 0), verts=20)
    sw = empty((0, 0, 0), mount)
    cyl((0, 0, -arm / 2), 0.012, arm, MATS["chrome"], sw, verts=16)
    head = sphere((0, 0, -arm), 0.05, MATS["red"], sw, scale=(1.0, 0.22, 1.25))
    tip = empty((px, oy, sz))
    tip.name = "contact"
    animate(sw, "rotation_euler", 0.3 * pick_curve(clk, picks), index=0)
    CONTACTS.append((head, tip, picks, 0.0))


# ---------------------------------------------------------------- fretless

def fretless_bass(clk, events, origin=(-5.6, 1.2)):
    """A long fretless neck with one fat string; a felt finger glides to each
    pitch and a spinning plucker wheel at the bridge flicks every note."""
    ox, oy = origin
    rig = empty((ox, oy, 0), rot=(0, 0, math.radians(18)))
    plinth(ox, oy, 1.7)
    z = 1.0
    lo, hi, x0, x1 = 30, 52, -1.8, 1.4
    xpos = lambda m: x0 + (np.asarray(m, float) - lo) / (hi - lo) * (x1 - x0)
    for x in (-1.8, 1.5):
        cyl((x, 0, z / 2), 0.08, z, MATS["chrome"], rig, verts=24)
    cube((-0.2, 0, z), (4.0, 0.4, 0.14), MATS["black"], rig)
    for k in range(0, 23, 2):
        cube((float(xpos(lo + k)), -0.21, z), (0.012, 0.012, 0.1), MATS["ivory"], rig, bevel=0)
    cube((2.0, 0, z), (0.9, 0.7, 0.4), MATS["blue"], rig)
    string = cyl((0.1, 0, z + 0.11), 0.022, 4.4, MATS["bass_string"], rig, rot=(0, math.pi / 2, 0),
                 verts=12)
    finger = empty((0, 0, z + 0.14), rig)
    sphere((0, 0, 0.05), 0.08, MATS["ivory"], finger, scale=(1, 1, 0.6))
    cyl((0, 0, 0.35), 0.03, 0.55, MATS["steel"], finger, verts=16)
    sphere((0, 0, 0.65), 0.05, MATS["chrome"], finger)

    notes = by_kind(events, "fretless")
    pitch = np.full(clk.n, np.nan)
    prev = None
    for e in notes:
        t, d, m = e["t"], e["note"], e["midi"]
        s = clk.frames(t, t + max(d, 0.05))
        x = clk.t[s] - t
        start = prev if prev is not None else m
        pitch[s] = m + (start - m) * np.exp(-x / 0.05 * 3)
        prev = m
    idx = np.where(np.isnan(pitch), 0, np.arange(clk.n))
    np.maximum.accumulate(idx, out=idx)
    pitch = pitch[idx]
    pitch[np.isnan(pitch)] = notes[0]["midi"] if notes else 40
    animate(finger, "location", xpos(pitch), index=0)
    env = hold_curve(clk, [(e["t"], e["note"], 1.0) for e in notes], 0.01, 0.1, 0.7, 0.4)
    animate_glow(string, env)
    animate(string, "scale", 1 + 2 * shimmer(clk, env, 7), index=0)
    animate(string, "scale", 1 + 2 * shimmer(clk, env, 9), index=1)
    # plucker wheel: four paddles, a quarter turn per note
    wheel = empty((1.75, -0.02, z + 0.11 + 0.022 + 0.19), rig, rot=(0, 0, 0))
    cyl((0, 0, 0), 0.06, 0.1, MATS["chrome"], wheel, rot=(math.pi / 2, 0, 0), verts=24)
    for k in range(4):
        a = k * math.pi / 2
        rod_between((0, 0, 0), (0.2 * math.cos(a), 0, 0.2 * math.sin(a)), 0.018, MATS["copper"],
                    wheel)
    turns = np.zeros(clk.n)
    for e in notes:  # rest between paddles (45 deg); a paddle sweeps the string on the onset
        s = clk.frames(e["t"] - 0.06, e["t"] + 0.06)
        u = np.clip((clk.t[s] - (e["t"] - 0.06)) / 0.12, 0, 1)
        turns[s] = np.maximum(turns[s], u)
        turns[clk.frames(e["t"] + 0.06, 1e9)] += 1
    animate(wheel, "rotation_euler", math.pi / 4 + turns * math.pi / 2, index=1)


# --------------------------------------------------------------- synth bass

def synth_bass(clk, events, origin=(5.2, 6.6)):
    """Twelve glass resonator tubes, one per pitch class, each with a
    pneumatic plunger that drops on its notes."""
    ox, oy = origin
    plinth(ox, oy, 2.6)
    cube((ox, oy, 0.25), (4.6, 0.8, 0.3), MATS["black"])
    notes = by_kind(events, "synthbass")
    tubes = {}
    for k in range(12):
        x = ox - 2.1 + k * 0.38
        h = 2.6 - 0.11 * k
        tube = cyl((x, oy, 0.4 + h / 2), 0.14, h, MATS["resonator"], verts=32)
        torus((x, oy, 0.4 + h), 0.15, 0.02, MATS["chrome"])
        torus((x, oy, 0.42), 0.15, 0.03, MATS["chrome"])
        plunger = empty((x, oy, 0.4 + h))
        cyl((0, 0, 0.35), 0.02, 0.7, MATS["chrome"], plunger, verts=12)
        cyl((0, 0, 0), 0.12, 0.08, MATS["copper"], plunger, verts=32)
        tubes[k] = (tube, plunger, h)
    root = min((e["midi"] for e in notes), default=31)
    for k, (tube, plunger, h) in tubes.items():
        mine = [e for e in notes if (e["midi"] - root) % 12 == k]
        env = hold_curve(clk, [(e["t"], e["dur"] * 0.6, 0.5 + 0.5 * e["accent"]) for e in mine],
                         0.005, 0.12, 0.5, 0.15)
        octave = hold_curve(clk, [(e["t"], e["dur"] * 0.6, 1.0) for e in mine if e["midi"] - root >= 12],
                            0.005, 0.12, 1, 1)
        animate_glow(tube, env * (1 + 0.8 * octave))
        dip = strike_curve(clk, [e["t"] for e in mine], lift=1, rest=1, windup=0.15, settle=0.25)
        animate(plunger, "location", 0.4 + h - 0.5 * (1 - dip) - 0.1, index=2)


# -------------------------------------------------------------------- kit

def drum(loc, r, depth, shell, rot=(0, 0, 0)):
    p = empty(loc, rot=rot)
    cyl((0, 0, 0), r, depth, shell, p)
    head = cyl((0, 0, depth / 2 + 0.003), r * 0.97, 0.006, MATS["drumhead"], p)
    torus((0, 0, depth / 2), r, 0.018, MATS["chrome"], p)
    torus((0, 0, -depth / 2), r, 0.018, MATS["chrome"], p)
    for k in range(8):  # lugs
        a = k * TAU / 8
        cube((r * math.cos(a), r * math.sin(a), 0), (0.03, 0.03, depth * 0.5), MATS["chrome"], p,
             rot=(0, 0, a), bevel=0.005)
    return p, head


def cymbal_point(loc, r, tilt, at):
    """World point on a cymbal's top surface, `at` = (x, y) in the cymbal's plane."""
    rho = math.hypot(*at)
    zl = 0.025 - 0.05 * max(rho - 0.04, 0) / (r - 0.04) + 0.003
    x, y = at
    return (loc[0] + x, loc[1] + y * math.cos(tilt) - zl * math.sin(tilt),
            loc[2] + y * math.sin(tilt) + zl * math.cos(tilt))


def cymbal(loc, r, tilt=0.15, stand=True):
    if stand:
        cyl((loc[0], loc[1], loc[2] / 2), 0.02, loc[2], MATS["chrome"], verts=12)
    p = empty(loc, rot=(tilt, 0, 0))
    c = cone((0, 0, 0), r, 0.04, 0.05, MATS["cymbal"], p, verts=64)
    sphere((0, 0, 0.025), 0.05, MATS["cymbal"], p, scale=(1, 1, 0.5))
    return p, c


def acoustic_kit(clk, events, origin=(5.4, 1.4)):
    ox, oy = origin
    kit = [e for e in events if e.get("kit") == "kit" or e["kind"] in
           ("tom", "ride", "bell", "crash")]
    plinth(ox, oy + 0.6, 2.6)

    # kick: big drum facing the camera, beater swings from above
    kick, kick_head = drum((ox, oy + 0.9, 0.62), 0.5, 0.45, MATS["red"], rot=(math.pi / 2, 0, 0))
    kicks = [e["t"] for e in by_kind(kit, "kick")]
    front = oy + 0.9 - 0.225 - 0.006   # the head facing the camera
    strike(clk, (ox, front, 0.72), (ox, front - 0.45, 0.12), 0.07, MATS["chrome"], MATS["ivory"],
           kicks, angle=0.8, rod_r=0.02, windup=0.25, settle=0.3, rest=0.3)
    env = ring_curve(clk, [(t, 1) for t in kicks], 0.15)
    animate_glow(kick_head, env)
    animate(kick, "scale", 1 + 0.04 * env, index=2)

    # snare with two stick arms (they alternate on ghost notes)
    snare, snare_head = drum((ox - 1.1, oy + 0.1, 0.92), 0.3, 0.16, MATS["red"])
    cyl((ox - 1.1, oy + 0.1, 0.42), 0.02, 0.84, MATS["chrome"], verts=12)
    snares = by_kind(kit, "snare")
    left = [e["t"] for k, e in enumerate(snares) if e["gain"] > 0.2 or k % 2 == 0]
    right = [e["t"] for k, e in enumerate(snares) if not (e["gain"] > 0.2 or k % 2 == 0)]
    for side, hits in ((-1, left), (1, right)):
        strike(clk, (ox - 1.1 + 0.1 * side, oy + 0.05, 1.006), (ox - 1.1 + 0.2 * side, oy + 0.6, 1.4),
               0.025, MATS["wood"], MATS["wood"], hits, angle=0.8, rod_r=0.012,
               windup=0.3, settle=0.4, rest=0.35)
    animate_glow(snare_head, ring_curve(clk, [(e["t"], min(e["gain"] * 2.2, 1)) for e in snares],
                                        0.12))

    # toms on an arc, each with its own mallet
    toms = by_kind(kit, "tom")
    for k, m in enumerate((55, 52, 50, 47, 45, 43)):
        a = math.radians(140 - k * 20)
        x, y = ox + 1.45 * math.cos(a), oy + 1.2 + 0.9 * math.sin(a)
        r = 0.17 + 0.025 * k
        p, head = drum((x, y, 1.35 - 0.06 * k), r, 0.25, MATS["blue"], rot=(0.35, 0, 0))
        cyl((x, y, (1.35 - 0.06 * k) / 2), 0.015, 1.35 - 0.06 * k, MATS["chrome"], verts=12)
        hits = [e["t"] for e in toms if e["midi"] == m]
        zc = 1.35 - 0.06 * k
        tilt = 0.35    # heads tipped toward the camera
        nrm = np.array((0, -math.sin(tilt), math.cos(tilt)))
        top = np.array((x, y, zc)) + nrm * (0.125 + 0.006)
        strike(clk, tuple(top), (x + 0.05, y + 0.55, zc + 0.5), 0.05, MATS["wood"], MATS["ivory"],
               hits, angle=0.8, rod_r=0.012, windup=0.35, rest=0.25)
        animate_glow(head, ring_curve(clk, [(t, 1) for t in hits], 0.18))

    # ride (bell hits land near the cup), hats, crash
    ride, ride_c = cymbal((ox + 1.45, oy + 0.25, 1.55), 0.42, tilt=-0.25)
    rides = by_kind(kit, "ride", "bell")
    renv = ring_curve(clk, [(e["t"], 0.6 + (0.6 if e["kind"] == "bell" else 0)) for e in rides], 0.5)
    rtimes = [e["t"] for e in rides]
    animate(ride, "rotation_euler", -0.25 + 0.05 * wobble(clk, renv, 2.3, rtimes), index=0)
    animate_glow(ride_c, 0.5 * renv)
    strike(clk, cymbal_point((ox + 1.45, oy + 0.25, 1.55), 0.42, -0.25, (0.0, -0.26)),
           (ox + 1.85, oy - 0.15, 2.0), 0.02, MATS["wood"], MATS["wood"], rtimes, angle=0.5,
           rod_r=0.012, windup=0.22, rest=0.4)

    hats = by_kind(kit, "hat")
    cyl((ox - 1.9, oy + 0.6, 0.6), 0.02, 1.2, MATS["chrome"], verts=12)
    _, bottom = cymbal((ox - 1.9, oy + 0.6, 1.2), 0.24, tilt=0, stand=False)
    top, top_c = cymbal((ox - 1.9, oy + 0.6, 1.36), 0.24, tilt=0.05, stand=False)
    chick = strike_curve(clk, [e["t"] for e in hats], windup=0.3, rest=1.0, settle=0.3)
    animate(top, "location", 1.25 + 0.14 * chick, index=2)  # closed: resting on the bottom
    animate_glow(top_c, ring_curve(clk, [(e["t"], 0.8) for e in hats], 0.1))

    crashes = by_kind(kit, "crash")
    crash, crash_c = cymbal((ox - 1.3, oy + 1.6, 2.1), 0.5, tilt=0.35)
    cenv = ring_curve(clk, [(e["t"], 1) for e in crashes], 1.0)
    ctimes = [e["t"] for e in crashes]
    animate(crash, "rotation_euler", 0.35 + 0.18 * wobble(clk, cenv, 1.7, ctimes), index=0)
    animate(crash, "rotation_euler", 0.12 * wobble(clk, cenv, 1.3, ctimes), index=1)
    animate_glow(crash_c, cenv)
    strike(clk, cymbal_point((ox - 1.3, oy + 1.6, 2.1), 0.5, 0.35, (0.0, -0.4)),
           (ox - 1.0, oy + 1.0, 2.75), 0.02, MATS["wood"], MATS["wood"], ctimes, angle=0.6,
           rod_r=0.012, windup=0.4, rest=0.6)


def electronic_kit(clk, events, origin=(9.4, 4.0)):
    """A tilted pad tower: each pad sinks and flares when its sound fires;
    the kick also pumps a big speaker cone; the clap is two paddles."""
    ox, oy = origin
    e_kit = [e for e in events if e.get("kit") == "e" or e["kind"] == "clap"]
    rig = empty((ox, oy, 0), rot=(0, 0, math.radians(-35)))
    plinth(ox, oy, 2.0)
    cube((0, 0.2, 1.4), (2.6, 0.3, 2.6), MATS["black"], rig)
    pads = {"kick": (0, 0.5, "pad"), "snare": (-0.7, 1.4, "pad2"), "clap": (0.7, 1.4, "pad2"),
            "hat": (-0.7, 2.25, "pad"), "ohat": (0.7, 2.25, "pad")}
    for kind, (x, z, mat) in pads.items():
        hits = [(e["t"], min(1.0, 0.4 + e["gain"] * 1.2)) for e in e_kit if e["kind"] == kind]
        if kind == "kick":
            spk = empty((x, 0, z + 0.2), rig, rot=(math.pi / 2, 0, 0))
            torus((0, 0, 0.0), 0.5, 0.05, MATS["chrome"], spk)
            c = cone((0, 0, 0.05), 0.48, 0.12, 0.18, MATS["pad"], spk, verts=48)
            sphere((0, 0, 0.12), 0.12, MATS["chrome"], spk, scale=(1, 1, 0.5))
            env = ring_curve(clk, hits, 0.12)
            animate(c, "location", 0.05 - 0.08 * env, index=2)
            animate_glow(c, env)
            continue
        p = cube((x, -0.02, z), (0.6, 0.12, 0.6), MATS[mat], rig, bevel=0.04)
        env = ring_curve(clk, hits, 0.09 if kind != "ohat" else 0.3)
        animate(p, "location", -0.02 + 0.06 * env, index=1)
        animate_glow(p, env)
    # clap paddles above the tower
    claps = [e["t"] for e in e_kit if e["kind"] == "clap"]
    for side in (-1, 1):
        hinge = empty((0.021 * side, 0, 2.85), rig)
        cube((0.0, 0, 0.35), (0.04, 0.35, 0.6), MATS["copper"], hinge)
        curve = strike_curve(clk, claps, windup=0.25, rest=1.0, settle=0.3)
        animate(hinge, "rotation_euler", side * 0.6 * curve, index=1)


# -------------------------------------------------------------------- clank

def clank_tubes(clk, events, origin=(-5.2, 6.0)):
    """Hanging steel tubes, longer for lower pitches, struck by swinging hammers."""
    ox, oy = origin
    plinth(ox, oy, 2.0)
    top = 3.9
    for x in (-1.6, 1.6):
        cyl((ox + x, oy, top / 2), 0.06, top, MATS["chrome"], verts=24)
    cyl((ox, oy, top), 0.06, 3.3, MATS["chrome"], rot=(0, math.pi / 2, 0), verts=24)
    clanks = by_kind(events, "clank")
    pitches = sorted({e["midi"] for e in clanks})
    for k, m in enumerate(pitches):
        x = ox - 1.1 + k * 2.2 / max(len(pitches) - 1, 1)
        length = 2.6 * 2 ** (-(m - pitches[0]) / 24)
        hang = empty((x, oy, top - 0.05))
        rod_between((0, 0, 0), (0, 0, -0.25), 0.006, MATS["steel"], hang)
        tube = cyl((0, 0, -0.25 - length / 2), 0.09, length, MATS["tube"], hang, verts=32)
        hits = [(e["t"], 1.0) for e in clanks if e["midi"] == m]
        env = ring_curve(clk, hits, 0.35)
        times = [t for t, _ in hits]
        # the tube swings away from the hammer (about the hanger) after each hit
        animate(hang, "rotation_euler",
                0.08 * np.abs(wobble(clk, ring_curve(clk, hits, 1.2), 0.45, times)), index=0)
        animate_glow(tube, env)
        zc = top - 0.05 - 0.25 - length * 0.35
        strike(clk, (x, oy - 0.09, zc), (x, oy - 0.75, zc + 0.45), 0.07, MATS["steel"],
               MATS["brass"], times, angle=0.9, rod_r=0.018, windup=0.4, rest=0.3)


# --------------------------------------------------------------------- harp

def harp(clk, events, origin=(0.0, 7.5)):
    """The chromatic harp: a great arched frame of strings, one per semitone;
    the volume-swelled guitar chords make their notes glow and shimmer."""
    ox, oy = origin
    lo, hi = 45, 84
    plinth(ox, oy, 4.2)
    n = hi - lo + 1
    width = 7.2
    cube((ox, oy, 0.35), (width + 0.4, 0.5, 0.4), MATS["wood"])
    xs = [ox - width / 2 + width * k / (n - 1) for k in range(n)]
    tops = [1.6 + 3.2 * math.sin(math.pi * (0.12 + 0.76 * k / (n - 1))) for k in range(n)]
    for k in range(n - 1):
        rod_between((xs[k], oy, tops[k] + 0.1), (xs[k + 1], oy, tops[k + 1] + 0.1), 0.07,
                    MATS["brass"])
    for x in (xs[0], xs[-1]):
        cyl((x, oy, 1.0), 0.09, 1.4, MATS["brass"], verts=24)
    swells = by_kind(events, "swell")
    strings = {}
    for k in range(n):
        m = lo + k
        h = tops[k] - 0.55
        black = m % 12 in (1, 3, 6, 8, 10)
        s = cyl((xs[k], oy + (0.06 if black else 0), 0.55 + h / 2), 0.012, h, MATS["harp_string"],
                verts=8)
        strings[m] = s
    by_note = {m: [] for m in strings}
    for e in swells:
        for m in e["notes"]:
            while m > hi:
                m -= 12
            while m < lo:
                m += 12
            by_note[m].append(e)
    for m, s in strings.items():
        env = np.zeros(clk.n)
        for e in by_note[m]:
            sl = clk.frames(e["t"], e["t"] + e["dur"])
            x = clk.t[sl] - e["t"]
            rise = smoothstep(x / e["attack"])
            fall = np.clip((e["dur"] - x) / 1.2, 0, 1) ** 2
            env[sl] = np.maximum(env[sl], rise * fall * min(1, e["gain"] * 2.2))
        animate_glow(s, env)
        animate(s, "scale", 1 + 2.2 * shimmer(clk, env, 6 + (m % 5)), index=0)


# ------------------------------------------------------------------- voices

def horns(clk, events, origin=(-9.2, 3.8)):
    """A bank of brass horns on a stepped rack: the sampled voices sing
    through them, low voices from the big bells; each bell flares and glows
    with its syllables, choir notes swell slowly."""
    ox, oy = origin
    plinth(ox, oy, 2.3)
    voices = by_kind(events, "voice", "choir")
    cube((ox, oy + 0.3, 0.45), (3.6, 1.4, 0.7), MATS["wood"])
    cube((ox, oy + 0.75, 1.1), (3.6, 0.7, 0.7), MATS["wood"])
    edges = [0, 58, 62, 66, 70, 74, 78, 82, 200]
    bells, envs = [], []
    for k in range(8):
        row, col = divmod(k, 4)        # back row: the four low horns
        row = 1 - row
        size = 0.48 - 0.035 * k
        x = ox - 1.3 + col * 0.87
        y = oy + (0.75 if row else -0.05)
        z = (1.45 if row else 0.8) + 0.55 + size * 0.2
        p = empty((x, y, z), rot=(math.radians(75), 0, math.radians((col - 1.5) * 8)))
        cyl((0, 0, -0.55), 0.05, 0.6, MATS["brass"], p, verts=16)
        torus((0, 0, -0.25), 0.065, 0.02, MATS["chrome"], p)
        cone((0, 0, 0.1), 0.06, size, 0.7 * size + 0.15, MATS["brass"], p, verts=48)
        torus((0, 0, 0.1 + (0.7 * size + 0.15) / 2), size, 0.025, MATS["brass"], p)
        inner = cone((0, 0, 0.12), 0.04, size * 0.92, 0.7 * size + 0.12, MATS["horn_glow"], p,
                     verts=48)
        cyl((0, 0.1, -0.95), 0.04, 0.5, MATS["steel"], p, rot=(-math.radians(75), 0, 0), verts=12)
        mine = [e for e in voices if edges[k] <= e["midi"] < edges[k + 1]]
        notes = [(e["t"], e["dur"], min(1, 0.3 + e["gain"] * (5 if e["kind"] == "choir" else 1.6)))
                 for e in mine]
        env = hold_curve(clk, notes, attack=0.03, release=0.18, sustain=0.75, decay=0.2)
        animate_glow(inner, env)
        animate(p, "scale", 1 + 0.15 * env, index=0)
        animate(p, "scale", 1 + 0.15 * env, index=1)
        bells.append((x, y, z))
        envs.append(env)
    # the camera looks at the bells that are singing (and stays on the last)
    w = np.array(envs)
    total = w.sum(0)
    track = (w.T @ np.array(bells)) / np.maximum(total, 1e-9)[:, None]
    idx = np.where(total > 0.05, np.arange(clk.n), 0)
    np.maximum.accumulate(idx, out=idx)
    track = track[idx]
    track[total[idx] <= 0.05] = (ox, oy + 0.3, 1.8)
    TRACKS["horns"] = track


def radio(clk, events, origin=(-10.5, 9.0)):
    """The radio mast: found speech crackles out of its speaker; a dish turns
    and the beacon flickers while anyone is talking."""
    ox, oy = origin
    plinth(ox, oy, 1.8)
    for a in range(3):
        ang = a * TAU / 3
        rod_between((ox + 1.0 * math.cos(ang), oy + 1.0 * math.sin(ang), 0.1), (ox, oy, 5.2),
                    0.035, MATS["steel"])
    for h in (1.5, 2.8, 4.0):
        torus((ox, oy, h), 0.9 * (1 - h / 5.4), 0.02, MATS["steel"])
    beacon = sphere((ox, oy, 5.35), 0.14, MATS["lamp"])
    dish = empty((ox, oy, 4.6))
    c = cone((0, -0.5, 0), 0.05, 0.6, 0.3, MATS["chrome"], dish, rot=(math.pi / 2, 0, 0))
    rod_between((0, 0, 0), (0, -0.5, 0), 0.03, MATS["steel"], dish)
    cube((ox, oy - 1.0, 0.9), (1.4, 0.6, 1.4), MATS["wood"])
    cab = empty((ox, oy - 1.31, 0.95), rot=(math.pi / 2, 0, 0))
    torus((0, 0, 0), 0.45, 0.04, MATS["chrome"], cab)
    cone_o = cone((0, 0, 0.04), 0.42, 0.1, 0.15, MATS["horn_glow"], cab)

    talk = by_kind(events, "speech", "laugh")
    rng = np.random.default_rng(5)
    level = np.zeros(clk.n)
    for e in talk:
        s = clk.frames(e["t"], e["t"] + e["dur"])
        x = clk.t[s] - e["t"]
        syll = np.abs(np.sin(TAU * (4.5 if e["kind"] == "speech" else 7) * x + rng.uniform(0, 6)))
        level[s] = np.maximum(level[s], syll ** 0.7 * (0.6 + 0.4 * rng.random(len(x))))
    animate_glow(cone_o, level)
    animate(cone_o, "location", 0.04 + 0.07 * level, index=2)
    animate_glow(beacon, 0.15 + level * (rng.random(clk.n) > 0.3))
    spin = np.cumsum(0.004 + 0.05 * hold_curve(clk, [(e["t"], e["dur"], 1) for e in talk], 0.3, 1.0))
    animate(dish, "rotation_euler", spin, index=2)


def birds(clk, events, perch):
    """Two clockwork birds on the harp: chirps flutter a beak, whoops make
    both stretch up and sing."""
    calls = by_kind(events, "chirp")
    whoops = by_kind(events, "whoop")
    for k, (x, y, z) in enumerate(perch):
        side = -1 if k == 0 else 1
        body = empty((x, y, z), rot=(0, 0, side * 0.6))
        sphere((0, 0, 0.2), 0.22, MATS["copper"], body, scale=(0.8, 1.2, 0.9))
        cone((0, 0.32, 0.18), 0.12, 0.0, 0.25, MATS["brass"], body, rot=(-math.pi / 2, 0, 0))
        head = empty((0, -0.15, 0.4), body)
        sphere((0, 0, 0), 0.14, MATS["copper"], head)
        for s in (-1, 1):
            sphere((0.08 * s, -0.08, 0.04), 0.035, MATS["eye"], head)
        lower = empty((0, -0.12, -0.02), head)
        cone((0, -0.09, 0), 0.04, 0.0, 0.18, MATS["brass"], lower, rot=(math.pi / 2, 0, 0))
        upper = empty((0, -0.12, 0.02), head)
        cone((0, -0.09, 0), 0.045, 0.0, 0.2, MATS["brass"], upper, rot=(math.pi / 2, 0, 0))
        for s in (-1, 1):
            cube((0.2 * s, 0.05, 0.22), (0.04, 0.3, 0.16), MATS["brass"], body, bevel=0.01)
        cyl((0, 0, -0.1), 0.02, 0.2, MATS["steel"], body, verts=12)
        mine = [e for j, e in enumerate(calls) if j % 2 == k]
        trill = np.zeros(clk.n)
        for e in mine + whoops:
            s = clk.frames(e["t"], e["t"] + e["dur"])
            x = clk.t[s] - e["t"]
            rate = 9 if e["kind"] == "chirp" else 3
            trill[s] = np.maximum(trill[s], np.abs(np.sin(TAU * rate * x)))
        sing = hold_curve(clk, [(e["t"], e["dur"], 1) for e in mine + whoops], 0.05, 0.2)
        animate(upper, "rotation_euler", 0.35 * trill, index=0)
        animate(lower, "rotation_euler", -0.35 * trill, index=0)
        animate(head, "rotation_euler", -0.4 * sing + 0.1 * np.sin(TAU * 0.3 * clk.t + k), index=0)
        animate(head, "rotation_euler", 0.25 * np.sin(TAU * 0.13 * clk.t + 2 * k), index=2)
        stretch = hold_curve(clk, [(e["t"], e["dur"], 1) for e in whoops], 0.15, 0.3)
        animate(head, "location", 0.4 + 0.15 * stretch, index=2)


# ---------------------------------------------------------- gong and coil

def gong(clk, events, origin=(0.0, 13.0)):
    ox, oy = origin
    plinth(ox, oy, 2.6)
    for x in (-2.4, 2.4):
        cyl((ox + x, oy, 2.7), 0.12, 5.4, MATS["wood"], verts=24)
    cyl((ox, oy, 5.4), 0.13, 5.2, MATS["wood"], rot=(0, math.pi / 2, 0), verts=24)
    hang = empty((ox, oy, 5.3))
    for x in (-0.8, 0.8):
        rod_between((x, 0, 0), (x * 0.9, 0, -0.75), 0.01, MATS["steel"], hang)
    disc = empty((0, 0, -2.65), hang, rot=(math.pi / 2, 0, 0))
    plate = cyl((0, 0, 0), 1.9, 0.05, MATS["cymbal"], disc, verts=96)
    sphere((0, 0, -0.03), 0.4, MATS["cymbal"], disc, scale=(1, 1, 0.25))
    torus((0, 0, 0), 1.9, 0.06, MATS["brass"], disc)
    booms = [e["t"] for e in by_kind(events, "boom")]
    env = ring_curve(clk, [(t, 1) for t in booms], 2.5)
    animate(hang, "rotation_euler", 0.06 * np.abs(wobble(clk, env, 0.3, booms)), index=0)
    animate_glow(plate, 0.05 + env * (0.8 + 0.2 * np.sin(TAU * 5 * clk.t)))
    boss = oy - 0.07            # front of the boss in the middle of the plate
    strike(clk, (ox, boss, 2.65), (ox, oy - 1.4, 5.2), 0.28, MATS["wood"], MATS["red"], booms,
           angle=0.9, rod_r=0.04, windup=1.4, settle=1.2, rest=0.2)


def coil(clk, events, origin=(4.2, 11.5)):
    """The riser: rings up a copper coil light one after another, and the
    crown sparks at the top just as the next section lands."""
    ox, oy = origin
    plinth(ox, oy, 1.2)
    cyl((ox, oy, 1.6), 0.25, 3.0, MATS["black"], verts=32)
    rings = []
    for k in range(14):
        rings.append(torus((ox, oy, 0.3 + k * 0.21), 0.32 - 0.006 * k, 0.04, MATS["coil"]))
    crown = torus((ox, oy, 3.4), 0.55, 0.12, MATS["coil"])
    risers = by_kind(events, "riser")
    for k, r in enumerate(rings):
        env = np.zeros(clk.n)
        for e in risers:
            on = e["t"] + e["dur"] * (k / len(rings)) * 0.95
            s = clk.frames(e["t"], e["t"] + e["dur"] + 1.0)
            x = clk.t[s]
            env[s] = np.maximum(env[s], np.clip((x - on) * 8, 0, 1)
                                * np.where(x > e["t"] + e["dur"], np.exp(-(x - e["t"] - e["dur"]) * 3), 1))
        animate_glow(r, env)
    animate_glow(crown, ring_curve(clk, [(e["t"] + e["dur"], 1.5) for e in risers], 0.6)
                 + 0.03 * np.ones(clk.n))


# ================================================================== stage

def stage(m):
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, 0))
    _finish(bpy.context.object, m["floor"], None)
    world = bpy.context.scene.world or bpy.data.worlds.new("world")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.004, 0.006, 0.014, 1)
    bg.inputs["Strength"].default_value = 1.0

    def light(kind, loc, energy, color=(1, 1, 1), size=4.0, target=(0, 4, 0), spot=None):
        d = bpy.data.lights.new(kind, kind)
        d.energy = energy
        d.color = color
        if kind == "AREA":
            d.size = size
        if spot:
            d.spot_size = spot
            d.spot_blend = 0.6
        o = bpy.data.objects.new(kind, d)
        bpy.context.collection.objects.link(o)
        o.location = loc
        c = o.constraints.new("TRACK_TO")
        c.target = empty(target)
        c.track_axis = "TRACK_NEGATIVE_Z"
        c.up_axis = "UP_Y"
        return o

    light("AREA", (0, -8, 12), 4000, (1.0, 0.95, 0.9), 10, (0, 4, 0))
    light("AREA", (-14, 2, 8), 1500, (0.6, 0.75, 1.0), 8, (-6, 5, 1))
    light("AREA", (14, 2, 8), 1500, (1.0, 0.75, 0.6), 8, (6, 4, 1))
    light("AREA", (0, 20, 10), 2500, (0.5, 0.55, 1.0), 12, (0, 8, 1))
    tints = [(1, 0.85, 0.7), (0.7, 0.8, 1), (1, 0.8, 0.7), (0.7, 1, 0.9), (0.85, 0.75, 1),
             (1, 0.8, 0.6), (0.7, 0.8, 1), (1, 0.7, 0.9)]
    for k, (name, (x, y)) in enumerate(CENTRES.items()):
        light("SPOT", (x * 0.9, y - 3.5, 9), 1600, tints[k % len(tints)], target=(x, y, 0.8),
              spot=math.radians(42))


# ================================================================== camera

def smooth(x, tau):
    """Zero-lag smoothing (two one-pole passes each way): steps in `x`
    become S-curves about `tau` seconds wide with continuous velocity and
    acceleration, centred on the step, so moves start a little early."""
    y = np.array(x, float)
    a = 1 - math.exp(-1 / (tau * FPS))
    for rev in (False, False, True, True):
        y = y[::-1] if rev else y
        for i in range(1, len(y)):
            y[i] = y[i - 1] + a * (y[i] - y[i - 1])
        y = y[::-1] if rev else y
    return y


LEADS = [  # event kinds -> machine, priority when several play at once
    (("guitar",), "lead_guitar", 3),
    (("voice", "choir"), "horns", 2),
    (("speech", "laugh"), "radio", 1),
]
FRAMINGS = {  # machine -> (yaw degrees, distance, height above the look point)
    "lead_guitar": [(-18, 4.6, 1.9), (16, 4.0, 1.5), (36, 5.4, 2.4), (-34, 5.0, 2.1),
                    (2, 3.5, 1.1), (24, 7.0, 3.0)],
    "horns": [(-20, 6.0, 1.4), (14, 5.2, 1.0), (-36, 7.0, 2.2)],
    "radio": [(-25, 8.0, 1.5)],
}
FOLLOW = {"lead_guitar": 0.7, "horns": 0.5, "radio": 0.0}  # how far the camera trucks along


def lead_timeline(clk, events, t0, t1, hold=2.5, join=1.5):
    """Which machine has the lead at each frame: phrases of each lead
    instrument (notes less than `join` s apart), the highest priority one
    wins; between phrases the last lead keeps the camera. Leads shorter
    than `hold` s are absorbed by their neighbours."""
    best = np.full(clk.n, -1)
    names = [m for _, m, _ in LEADS]
    for kinds, machine, prio in LEADS:
        evs = sorted((e for e in events if e["kind"] in kinds), key=lambda e: e["t"])
        phrases = []
        for e in evs:
            if phrases and e["t"] - phrases[-1][1] < join:
                phrases[-1][1] = max(phrases[-1][1], e["t"] + e["dur"])
            else:
                phrases.append([e["t"], e["t"] + e["dur"]])
        for a, b in phrases:
            sl = clk.frames(a, b)
            cur = best[sl]
            take = (cur < 0) | (np.array([LEADS[c][2] if c >= 0 else -1 for c in cur]) < prio)
            cur[take] = names.index(machine)
            best[sl] = cur
    lo, hi = clk.frames(t0, t1).start, clk.frames(t0, t1).stop
    lead = best[lo:hi].copy()
    first = next((v for v in lead if v >= 0), 0)
    for i in range(len(lead)):                      # hold the last lead through gaps
        lead[i] = lead[i] if lead[i] >= 0 else (lead[i - 1] if i else first)
    # runs: absorb short ones
    runs = []
    for i, v in enumerate(lead):
        if runs and runs[-1][2] == v:
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1, v])
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for k, (a, b, v) in enumerate(runs):
            if (b - a) / FPS < hold:
                nb = runs[k - 1] if k else runs[k + 1]
                nb[0], nb[1] = min(nb[0], a), max(nb[1], b)
                runs.pop(k)
                merged = []
                for r in runs:
                    if merged and merged[-1][2] == r[2]:
                        merged[-1][1] = r[1]
                    else:
                        merged.append(r)
                runs[:] = merged
                changed = True
                break
    return [(lo + a, lo + b, names[v]) for a, b, v in runs]


def world(name, pts):
    """Machine-local points -> world (machines are scaled about their floor centre)."""
    for fn, (x, y), sc in LAYOUT:
        if fn.__name__ == name:
            o = np.array([x, y, 0.0])
            return o + sc * (np.asarray(pts, float) - o)
    return np.asarray(pts, float)


def camera(clk, bars, events):
    """Animusic-style camera: never cuts, always gliding. The intro and
    outro are scripted wide moves; in between, a director follows the lead
    instrument: the look point tracks where its sound is (the guitar's slide
    as it travels the neck, the horn bells that are singing), the camera
    trucks along with it, and the framing changes every few bars on long
    leads. All of it is smoothed, so moves ease in and out."""
    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = 32
    cam_data.dof.use_dof = True
    cam_data.dof.aperture_fstop = 4.0
    cam = bpy.data.objects.new("cam", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    target = empty((0, 4, 1))
    c = cam.constraints.new("TRACK_TO")
    c.target = target
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"
    cam_data.dof.focus_object = target

    span = {}
    for b in bars:
        span.setdefault(b["section"], [b["t"], b["t"]])[1] = b["t"]
    end = clk.t[-1]
    starts = sorted(span.items(), key=lambda kv: kv[1][0])
    sec_start = {k: v[0] for k, v in starts}
    sec_end = {}
    for (k, _), nxt in zip(starts, starts[1:] + [(None, [end])]):
        sec_end[k] = nxt[1][0]

    def s(name, frac=0.0):
        return sec_start[name] + frac * (sec_end[name] - sec_start[name])

    # ---- scripted intro and outro
    shots = []

    def at(t, cam_xyz, tgt_xyz):
        shots.append((t, cam_xyz, tgt_xyz))

    def orbit(t, name, yaw, dist, height, look=1.2, dx=0.0, dy=0.0):
        x, y = CENTRES[name]
        x, y = x + dx, y + dy
        a = math.radians(yaw)
        at(t, (x + dist * math.sin(a), y - dist * math.cos(a), height), (x, y, look))

    at(0.0, (0, -30, 15), (0, 7, 1))
    orbit(s("intro", 0.33), "horns", -25, 9, 4.5, 1.8, dy=3)      # radio and birds behind
    orbit(s("intro", 0.66), "harp", 12, 9.5, 4.0, 3.2)
    orbit(s("intro", 1.0), "lead_guitar", -18, 6.5, 3.8, 1.25)
    at(s("outro", 0.0), (0, -9, 4.5), (0, 3, 1.5))
    at(s("outro", 0.5), (-4, -18, 9), (0, 6, 2))
    at(end, (0, -32, 18), (0, 7, 2))
    times = np.array([x[0] for x in shots])
    order = np.argsort(times)
    times = times[order]
    cams = np.array([shots[i][1] for i in order], float)
    tgts = np.array([shots[i][2] for i in order], float)

    def ease(points):
        """Cubic Hermite through the shots (Catmull-Rom tangents)."""
        k = np.clip(np.searchsorted(times, clk.t, side="right") - 1, 0, len(times) - 2)
        u = np.clip((clk.t - times[k]) / (times[k + 1] - times[k]), 0, 1)[:, None]
        p0, p1 = points[k], points[k + 1]
        m0 = 0.5 * (p1 - points[np.maximum(k - 1, 0)])
        m1 = 0.5 * (points[np.minimum(k + 2, len(points) - 1)] - p0)
        h00, h10 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u
        h01, h11 = -2 * u**3 + 3 * u**2, u**3 - u**2
        return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1

    pc, pt = ease(cams), ease(tgts)

    # ---- the director, from the head to the outro
    t0, t1 = s("head", 0.0), s("outro", 0.0)
    bar_t = np.array([b["t"] for b in bars])
    used = {}
    raw_c, raw_t = pc.copy(), pt.copy()
    leads = lead_timeline(clk, events, t0, t1)
    print("leads:", ", ".join(f"{clk.t[a]:.1f} {n}" for a, _, n in leads))
    for a, b, name in leads:
        x, y = CENTRES[name]
        centre = np.array([x, y, 0.0])
        if name in TRACKS:
            look = world(name, TRACKS[name][a:b])
        else:
            look = np.tile(world(name, (x, y, 1.8)), (b - a, 1))
        anchor = centre + FOLLOW[name] * (look - centre)
        anchor[:, 2] = look[:, 2]
        # new framing every 4 bars (on leads long enough to need it)
        ta, tb = clk.t[a], clk.t[b - 1]
        cuts = [ta] + [bt for bt in bar_t[::4] if ta + 6 < bt < tb - 6] + [tb + 1e-3]
        for c0, c1 in zip(cuts, cuts[1:]):
            m = (clk.t[a:b] >= c0) & (clk.t[a:b] < c1)
            k = used.get(name, 0)
            used[name] = k + 1
            yaw, dist, h = FRAMINGS[name][k % len(FRAMINGS[name])]
            drift = (1 if k % 2 else -1) * 8 * (clk.t[a:b][m] - c0) / max(c1 - c0, 1)
            yr = np.radians(yaw + drift)
            off = np.stack([dist * np.sin(yr), -dist * np.cos(yr), np.full(m.sum(), h)], 1)
            raw_c[a:b][m] = anchor[m] + off
            raw_t[a:b][m] = look[m]

    pc = np.stack([smooth(raw_c[:, i], 0.6) for i in range(3)], 1)
    pt = np.stack([smooth(raw_t[:, i], 0.3) for i in range(3)], 1)
    for i in range(3):
        animate(cam, "location", pc[:, i], index=i)
        animate(target, "location", pt[:, i], index=i)
    return cam


# ============================================================== rendering

def setup_render(opts, clk):
    sc = bpy.context.scene
    for engine in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try:
            sc.render.engine = engine
            break
        except TypeError:
            continue
    w, h = (int(v) for v in opts["res"].split("x"))
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.resolution_percentage = 100
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end = 1, clk.n
    ee = sc.eevee
    ee.taa_render_samples = int(opts["samples"])
    for attr, val in (("use_raytracing", True), ("use_shadows", True),
                      ("use_gtao", True), ("use_bloom", True)):
        if hasattr(ee, attr):
            setattr(ee, attr, val)
    if hasattr(ee, "ray_tracing_options"):
        ee.ray_tracing_options.resolution_scale = "2"
    try:
        sc.view_settings.view_transform = "AgX"
        sc.view_settings.look = "AgX - Punchy"
    except TypeError:
        pass
    sc.render.image_settings.file_format = "PNG"
    _bloom(sc)


def _bloom(sc):
    """Compositor glare for the glowing parts (Blender 4.x and 5.x APIs)."""
    try:
        if hasattr(sc, "compositing_node_group"):
            tree = bpy.data.node_groups.new("comp", "CompositorNodeTree")
            sc.compositing_node_group = tree
            out = tree.nodes.new("NodeGroupOutput")
            tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        else:
            sc.use_nodes = True
            tree = sc.node_tree
            for n in list(tree.nodes):
                if n.bl_idname == "CompositorNodeComposite":
                    out = n
            tree.nodes.remove(next(n for n in tree.nodes if n.bl_idname == "CompositorNodeGlare")) \
                if any(n.bl_idname == "CompositorNodeGlare" for n in tree.nodes) else None
        rl = tree.nodes.new("CompositorNodeRLayers")
        glare = tree.nodes.new("CompositorNodeGlare")
        for name, val in (("glare_type", "BLOOM"), ("quality", "HIGH"), ("threshold", 0.8),
                          ("size", 7), ("mix", 0.0)):
            if hasattr(glare, name):
                try:
                    setattr(glare, name, val)
                except Exception:
                    pass
        for name, val in (("Type", "Bloom"), ("Threshold", 0.8), ("Strength", 0.6), ("Size", 0.6)):
            if name in glare.inputs:
                try:
                    glare.inputs[name].default_value = val
                except Exception:
                    pass
        tree.links.new(rl.outputs["Image"], glare.inputs["Image"])
        tree.links.new(glare.outputs["Image"] if "Image" in glare.outputs else glare.outputs[0],
                       out.inputs[0])
    except Exception as exc:  # bloom is a nicety; render without it
        print("bloom disabled:", exc)


LAYOUT = [  # machine, floor centre, scale
    (lead_guitar, (0.0, 0.0), 0.85),
    (fretless_bass, (-5.8, 1.2), 1.0),
    (acoustic_kit, (5.0, 1.0), 1.45),
    (electronic_kit, (9.8, 5.0), 1.25),
    (synth_bass, (5.2, 8.0), 1.0),
    (clank_tubes, (-5.4, 6.6), 1.0),
    (harp, (0.0, 7.5), 1.0),
    (horns, (-9.6, 3.2), 1.15),
    (radio, (-11.0, 9.5), 1.0),
    (gong, (5.0, 13.5), 1.0),
    (coil, (-4.2, 12.0), 1.0),
]
CENTRES = {fn.__name__: (o[0], o[1]) for fn, o, _ in LAYOUT}


def inspect(out, opts):
    """Close-ups of every striker at a real hit, seen side-on to its swing."""
    sc = bpy.context.scene
    cam = sc.camera
    cam.constraints.clear()
    cam.animation_data_clear()
    cam.data.dof.use_dof = False
    cam.data.lens = 50
    from mathutils import Vector
    for k, (h, tip, times, r) in enumerate(CONTACTS):
        t = times[len(times) // 2]
        sc.frame_set(int(math.floor(t * FPS)) + 1)
        c = tip.matrix_world.translation
        mount = h.parent.parent.matrix_world
        side = (mount.to_3x3() @ Vector((1, 0, 0))).normalized()
        dist = 1.2 + 3 * r
        cam.location = c + side * dist + Vector((0, -0.3, 0.15))
        cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = str(out / f"hit_{k:02d}.png")
        bpy.ops.render.render(write_still=True)


def main():
    opts = parse_args()
    data = json.loads(Path(opts["events"]).read_text())
    events, bars = data["events"], data["bars"]
    clk = Clock(data["duration"])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    m = mats()
    stage(m)
    for fn, origin, scale in LAYOUT:
        scaled(fn, origin, scale, clk, events)
    birds(clk, events, [(-2.0, 7.5, 4.62), (2.2, 7.5, 4.58)])
    camera(clk, bars, events)
    setup_render(opts, clk)
    check_contacts()

    sc = bpy.context.scene
    out = Path(opts["out"])
    out.mkdir(parents=True, exist_ok=True)
    if opts["blend"]:
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(opts["blend"]).resolve()))
    if opts.get("inspect"):
        inspect(out, opts)
        return
    if opts["still"] is not None:
        for t in str(opts["still"]).split(","):
            f = int(round(float(t) * FPS)) + 1
            sc.frame_set(f)
            sc.render.filepath = str(out / f"still_{float(t):06.1f}.png")
            bpy.ops.render.render(write_still=True)
        return
    sc.frame_start = int(opts["start"] or 1)
    sc.frame_end = int(opts["end"] or clk.n)
    sc.render.filepath = str(out / "f_")
    sc.render.use_overwrite = False  # resume where a stopped render left off
    bpy.ops.render.render(animation=True)


main()
