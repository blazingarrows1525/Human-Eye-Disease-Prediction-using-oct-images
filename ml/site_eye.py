"""The opened eye on the website's home page: a human eye at true size, taken apart and rendered with Blender's Cycles.

Lengths are millimeters. The eye looks along +z, +y is up, and the middle of the eyeball is at zero. The iris and the
retina wear the photographs the site already shows. All other parts are modeled.

    uv run --python 3.13 --with bpy==5.2.6 --with pillow --with scipy python ml/site_eye.py --out <folder>
"""

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import site_eye_skin as skin

PUBLIC = Path(__file__).parents[1] / "apps/web/public"
GLOBE = 11.6  # outer radius of the sclera
LIMBUS = 5.9  # radius of the circle where the white turns into the cornea
OPEN = math.radians(61)  # where the shell is cut open, from the front: just before the muscles take hold
IRIS, PUPIL = 6.0, 2.34
LENS, LENS_AT = 4.8, 7.35
NERVE = math.radians(24.5)  # from the back pole toward the nose
#: The straight muscles: angle around the eye, how far behind the limbus each takes hold, and how long its tendon is.
MUSCLES = {"lateral": (0, 6.9, 8.0), "superior": (90, 7.7, 5.8), "medial": (180, 6.3, 3.9), "inferior": (270, 6.5, 5.5)}


def smooth(low, high, x):
    return skin.smooth(low, high, np.asarray(x, dtype=float))


#: How much of the eye the picture of the white shows, from the front.
WHITE = math.radians(105)
#: The same for the pictures of the back, which reach to the front end of the retina.
REACH = math.radians(113)


def bowl(far):
    """The inner coats end where the retina does. Toward the camera they are cut lower, to look inside."""
    return lambda around: math.radians(90) + math.radians(22) * np.cos(around - far)


# ---------------------------------------------------------------- materials


class Shader:
    """A few lines for what would be a page of node wiring."""

    def __init__(self, name):
        self.material = bpy.data.materials.new(name)
        self.material.use_nodes = True
        self.nodes, self.links = self.material.node_tree.nodes, self.material.node_tree.links
        self.surface = self.nodes["Principled BSDF"]

    def add(self, kind, inputs=None, **settings):
        node = self.nodes.new(kind)
        for key, value in settings.items():
            setattr(node, key, value)
        for key, value in (inputs or {}).items():
            self.plug(node.inputs[key], value)
        return node

    def plug(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.links.new(value, socket)
        else:
            socket.default_value = value

    def set(self, **inputs):
        for key, value in inputs.items():
            self.plug(self.surface.inputs[key.replace("_", " ")], value)
        return self

    def picture(self, path, place=None):
        image = bpy.data.images.load(str(path), check_existing=True)
        node = self.add("ShaderNodeTexImage", image=image, interpolation="Cubic")
        if place:
            self.plug(node.inputs["Vector"], self.add("ShaderNodeUVMap", uv_map=place).outputs[0])
        return node.outputs["Color"]

    def mix(self, share, one, other):
        return self.add("ShaderNodeMix", {"Factor": share, 6: one, 7: other}, data_type="RGBA").outputs[2]

    def noise(self, scale, detail=6.0, stretch=None, roughness=0.55, source="Object"):
        where = self.add("ShaderNodeTexCoord").outputs[source]
        if stretch:
            where = self.add("ShaderNodeMapping", {"Vector": where, "Scale": stretch}).outputs["Vector"]
        return self.add(
            "ShaderNodeTexNoise", {"Vector": where, "Scale": scale, "Detail": detail, "Roughness": roughness}
        ).outputs["Fac"]

    def ramp(self, value, *stops):
        node = self.add("ShaderNodeValToRGB", {"Fac": value})
        while len(node.color_ramp.elements) < len(stops):
            node.color_ramp.elements.new(0.5)
        for element, (at, color) in zip(node.color_ramp.elements, stops, strict=True):
            element.position, element.color = at, (*color, 1)
        return node.outputs["Color"]

    def bump(self, height, distance, normal=None):
        inputs = {"Height": height, "Distance": distance, "Strength": 1.0}
        if normal:
            inputs["Normal"] = normal
        return self.add("ShaderNodeBump", inputs).outputs["Normal"]

    def attribute(self, name):
        return self.add("ShaderNodeAttribute", attribute_name=name)


def tissue(name, color, *, rough=0.42, wet=0.6, soft=0.15, depth=0.5, grain=(3.0, 0.03), normal=None):
    """Living tissue: light sinks in a little, and a thin film of water lies on top."""
    shader = Shader(name)
    color = shader.picture(color) if isinstance(color, Path) else color
    bumps = normal(shader) if normal else shader.bump(shader.noise(grain[0]), grain[1])
    shader.set(
        Base_Color=color,
        Roughness=rough,
        Subsurface_Weight=soft,
        Subsurface_Radius=(1.0, 0.35, 0.2),
        Subsurface_Scale=depth,
    )
    shader.set(Normal=bumps, Coat_Weight=wet, Coat_Roughness=0.09, Coat_IOR=1.34)
    shader.plug(shader.surface.inputs["Coat Normal"], shader.bump(shader.noise(0.8, 3.0), 0.05))
    return shader.material


def clear(name, tint, ior, *, rough=0.0, bumps=None):
    shader = Shader(name)
    shader.set(Base_Color=(*tint, 1), Roughness=rough, IOR=ior, Transmission_Weight=1.0)
    if bumps:
        shader.set(Normal=shader.bump(shader.noise(bumps[0], 2.0), bumps[1]))
    return shader.material


# ---------------------------------------------------------------- shapes


def mesh(name, points, faces, materials, *, map_to=None, also=None, slots=None, colors=None):
    data = bpy.data.meshes.new(name)
    data.from_pydata(points.reshape(-1, 3).tolist(), [], faces.tolist())
    data.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    for material in materials:
        data.materials.append(material)
    if slots is not None:
        data.polygons.foreach_set("material_index", slots.astype(np.int32))
    corners = np.empty(len(data.loops), np.int32)
    data.loops.foreach_get("vertex_index", corners)
    for title, place in (("UVMap", map_to), ("front", also)):
        if place is not None:
            layer = data.uv_layers.new(name=title)
            layer.data.foreach_set("uv", place.reshape(-1, 2)[corners].astype(np.float32).ravel())
    if colors is not None:
        layer = data.color_attributes.new("tone", "FLOAT_COLOR", "POINT")
        layer.data.foreach_set("color", colors.reshape(-1, 4).astype(np.float32).ravel())
    data.update()
    thing = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(thing)
    return thing


def sheet(rows, columns, *, around=True, closed=False):
    """Faces of a grid of points whose columns run around the eye. ``closed`` joins the last row to the first."""
    i, j = np.meshgrid(
        np.arange(rows if closed else rows - 1), np.arange(columns if around else columns - 1), indexing="ij"
    )
    a, b = (i * columns + j).ravel(), (i * columns + (j + 1) % columns).ravel()
    c, d = (((i + 1) % rows) * columns + (j + 1) % columns).ravel(), (((i + 1) % rows) * columns + j).ravel()
    return np.stack([a, b, c, d], axis=1)


def turned(r, z, columns):
    """A profile spun around the axis of the eye."""
    angle = np.linspace(0, 2 * np.pi, columns, endpoint=False)
    return np.stack(
        [np.outer(r, np.cos(angle)), np.outer(r, np.sin(angle)), np.repeat(z[:, None], columns, 1)], axis=-1
    )


def flat_map(points, widest, back):
    """Where a point of the shell lies on a picture that looks straight at one end of the eye."""
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    angle = np.arctan2(np.hypot(x, y), -z if back else z) / widest
    around = np.arctan2(y, x)
    # From behind, left and right trade places, but the retina is always seen from the front.
    return np.stack([0.5 + 0.5 * angle * np.cos(around), 0.5 + 0.5 * angle * np.sin(around)], axis=-1)


def shell(name, outside, inside, start, stop, materials, *, back, widest=None, columns=512, ragged=0.03, seed=0):
    """A piece of a hollow ball between two angles from one end. ``stop`` may differ around the eye.

    Its materials are: outside, inside, cut edge.
    """
    rng = np.random.default_rng(seed)
    turn = np.linspace(0, 2 * np.pi, columns, endpoint=False)
    stops = np.broadcast_to(stop(turn) if callable(stop) else stop, turn.shape)
    # No scissors cut a perfect line.
    stops = (
        stops
        + sum(rng.normal(0, ragged / k**0.7) * np.sin(k * turn + rng.uniform(0, 6.28)) for k in range(3, 30)) / GLOBE
    )
    steps, lip = 150, np.linspace(0, 1, 9)[1:-1]
    share = np.linspace(0, 1, steps)
    polar = start + share[:, None] * (stops - start)
    outer, inner = np.broadcast_to(outside(polar), polar.shape), np.broadcast_to(inside(polar), polar.shape)
    outer = outer - 0.07 * np.exp(-(((stops - polar) / 0.012) ** 2))
    rim = np.repeat(stops[None], len(lip), 0)
    radius = np.concatenate([outer, outer[-1] + (inner[-1] - outer[-1]) * lip[:, None], inner[::-1]])
    polar = np.concatenate([polar, rim, polar[::-1]])
    points = radius[..., None] * direction(polar, np.repeat(turn[None], len(polar), 0))
    if back:
        points[..., 2] *= -1
    slots = np.concatenate([np.zeros(steps - 1), np.full(len(lip) + 1, 2), np.ones(steps - 1)])
    closed = start > 0
    faces = sheet(len(points), columns, closed=closed)
    slots = np.repeat(np.append(slots, 2) if closed else slots, columns)
    if back:
        faces = faces[:, ::-1]
    return mesh(
        name,
        points,
        faces,
        materials,
        map_to=flat_map(points, widest or stops.max(), back),
        also=flat_map(points, WHITE, False),
        slots=slots,
    )


def direction(polar, around):
    return np.stack([np.sin(polar) * np.cos(around), np.sin(polar) * np.sin(around), np.cos(polar)], axis=-1)


def tubes(name, lines, widths, material, resolution=3):
    data = bpy.data.curves.new(name, "CURVE")
    data.dimensions, data.bevel_depth, data.bevel_resolution, data.use_fill_caps = "3D", 1.0, resolution, True
    for line, width in zip(lines, widths, strict=True):
        spline = data.splines.new("POLY")
        spline.points.add(len(line) - 1)
        spline.points.foreach_set("co", np.column_stack([line, np.ones(len(line))]).astype(np.float32).ravel())
        spline.points.foreach_set("radius", np.broadcast_to(np.asarray(width) / 2, len(line)).astype(np.float32))
        spline.use_smooth = True
    data.materials.append(material)
    thing = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(thing)
    return thing


# ---------------------------------------------------------------- the parts of the eye


def cornea():
    outer, inner = 7.8, 6.9
    middle = math.sqrt(GLOBE**2 - LIMBUS**2) - math.sqrt(outer**2 - LIMBUS**2)
    top = middle + outer
    r = np.linspace(0, 1, 90) ** 0.8 * (LIMBUS + 0.05)
    front = middle + np.sqrt(outer**2 - r**2)
    behind = np.minimum(top - 0.54 - inner + np.sqrt(inner**2 - r**2), front - 0.30)
    glass = Shader("cornea")
    away = glass.add("ShaderNodeSeparateXYZ", {"Vector": glass.add("ShaderNodeTexCoord").outputs["Object"]}).outputs
    squares = [glass.add("ShaderNodeMath", {0: away[k], 1: 2.0}, operation="POWER").outputs[0] for k in "XY"]
    radius = glass.add(
        "ShaderNodeMath",
        {0: glass.add("ShaderNodeMath", {0: squares[0], 1: squares[1]}).outputs[0], 1: 0.5},
        operation="POWER",
    ).outputs[0]
    # At its edge the cornea turns milky and grows into the white.
    milky = glass.add(
        "ShaderNodeMapRange",
        {"Value": radius, "From Min": LIMBUS - 0.42, "From Max": LIMBUS + 0.02, "To Min": 1.0, "To Max": 0.25},
        interpolation_type="SMOOTHSTEP",
    ).outputs[0]
    tint = glass.ramp(milky, (0.25, (0.44, 0.41, 0.34)), (0.75, (0.80, 0.82, 0.80)), (1.0, (0.97, 0.985, 0.98)))
    glass.set(Base_Color=tint, Roughness=0.0, IOR=1.376, Transmission_Weight=milky)
    r, z = np.concatenate([r, r[::-1]]), np.concatenate([front, behind[::-1]])
    points = turned(r, z, 256)
    return [mesh("cornea", points, sheet(len(r), 256)[:, ::-1], [glass.material])]


def muscle_skin():
    meat = Shader("muscle")
    tone = meat.add("ShaderNodeSeparateColor", {"Color": meat.attribute("tone").outputs["Color"]}).outputs
    strands = meat.noise(1.0, 10.0, stretch=(1.6, 60.0, 1.0), roughness=0.72, source="UV")
    red = meat.ramp(strands, (0.30, (0.115, 0.012, 0.010)), (0.52, (0.30, 0.034, 0.024)), (0.78, (0.50, 0.12, 0.085)))
    cord = meat.ramp(strands, (0.25, (0.66, 0.47, 0.34)), (0.75, (0.93, 0.79, 0.61)))
    color = meat.add("ShaderNodeMix", {"Factor": tone["Red"], 6: red, 7: cord}, data_type="RGBA")
    meat.set(
        Base_Color=color.outputs[2],
        Roughness=0.42,
        Subsurface_Weight=0.2,
        Subsurface_Radius=(1.0, 0.3, 0.2),
        Subsurface_Scale=0.6,
    )
    meat.set(Normal=meat.bump(strands, 0.13), Coat_Weight=0.35, Coat_Roughness=0.28, Alpha=tone["Green"])
    return meat.material


def muscles():
    """Each straight muscle takes hold of the eye with a flat white tendon, and turns red and thick toward the back."""
    skin_of, made = muscle_skin(), []
    rows, columns, length = 170, 128, 25.0
    ring = np.linspace(0, 2 * np.pi, columns, endpoint=False)
    across, height = np.sign(np.cos(ring)) * np.abs(np.cos(ring)) ** 0.85, np.sin(ring)
    for name, (around, distance, tendon) in MUSCLES.items():
        around = math.radians(around)
        rng = np.random.default_rng(len(name))
        gone = np.linspace(0, 1, rows) ** 1.2 * length
        # It lies on the globe as far as just behind the equator, and then bends away toward the tip of the orbit.
        hold = math.asin(LIMBUS / GLOBE) + distance / GLOBE
        contact = smooth(math.radians(130), math.radians(92), hold + gone / GLOBE)
        polar = hold + np.concatenate([[0], np.cumsum(np.diff(gone) * (contact[1:] + contact[:-1]) / 2)]) / GLOBE
        steps = np.diff(gone, prepend=0)
        out = np.stack([np.cos(polar), -np.sin(polar)])
        middle = np.array([[GLOBE * math.sin(hold)], [GLOBE * math.cos(hold)]]) + np.cumsum(out * steps, axis=1)
        normal = np.stack([np.sin(polar), np.cos(polar)])
        wide = np.interp(gone, [0, 2.5, 6, 13, 20, 25], [10.4, 9.2, 8.6, 9.2, 8.2, 7.4])[:, None] / 2 * across
        belly = smooth(0.55 * tendon, 2.0 * tendon, gone)
        thick = 0.05 + 0.30 * smooth(0, 3.0, gone) + 2.2 * belly
        lumps = sum(rng.normal(0, 0.05) * np.sin(k * ring + rng.uniform(0, 6)) for k in range(2, 9))
        rise = -0.10 + thick[:, None] * (0.5 + 0.5 * height * (1 - 0.85 * np.abs(across) ** 3)) + belly[:, None] * lumps
        # Its sides hug the globe, and the line where it takes hold is a shallow arc.
        rise = rise - (GLOBE - np.sqrt(GLOBE**2 - wide**2)) * (0.35 + 0.65 * contact)[:, None]
        slide = -0.055 * GLOBE * across[None] ** 2 * smooth(3.0, 0, gone)[:, None]
        r = middle[0][:, None] + normal[0][:, None] * rise + out[0][:, None] * -slide
        z = middle[1][:, None] + normal[1][:, None] * rise + out[1][:, None] * -slide
        c, d = math.cos(around), math.sin(around)
        points = np.stack([r * c - wide * d, r * d + wide * c, z], -1)
        onward = np.array([out[0][-1] * c, out[0][-1] * d, out[1][-1]])
        stump = points[-1].mean(0)
        inward = np.linspace(1, 0.02, 12)[1:, None, None]
        cap = stump + inward * (points[-1] - stump) + 0.7 * np.sqrt(1 - inward**2) * onward
        points = np.concatenate([points, cap])
        cord = np.concatenate([smooth(1.35 * tendon, 0.62 * tendon, gone), np.zeros(11)])
        cord = (
            cord[:, None] * np.ones(columns)
            + 0.7 * (np.sin(23 * ring) * 0.5 + np.sin(41 * ring + 1) * 0.3)[None] * (cord * (1 - cord))[:, None]
        )
        seen = np.concatenate([smooth(0, 1.6, gone), np.ones(11)])[:, None] * np.ones(columns)
        colors = np.stack([cord.clip(0, 1), seen, seen, np.ones_like(seen)], -1)
        along = np.concatenate([gone, length + 0.2 * np.arange(1, 12)])
        place = np.stack(np.broadcast_arrays(along[:, None] / 10 + len(name), np.linspace(0, 1, columns)[None]), -1)
        made.append(mesh(name, points, sheet(rows + 11, columns), [skin_of], map_to=place, colors=colors))
    return made


def front_white(skins):
    ivory = tissue("white", skins / "white.png", rough=0.40, wet=0.55, soft=0.28, depth=0.9, grain=(2.2, 0.03))
    inner = tissue("white inside", (0.42, 0.31, 0.22, 1), rough=0.6, wet=0.4)
    edge = tissue("white edge", (0.80, 0.74, 0.64, 1), rough=0.5, wet=0.4, soft=0.3)
    start = math.asin(LIMBUS / GLOBE)
    thickness = lambda a: np.interp(a, [start, start + 0.10, OPEN], [0.36, 0.62, 0.55])  # noqa: E731
    return [
        shell(
            "front white",
            lambda a: np.full_like(a, GLOBE),
            lambda a: GLOBE - thickness(a),
            start,
            OPEN,
            [ivory, inner, edge],
            back=False,
            widest=WHITE,
            seed=1,
        )
    ]


def iris(size=1.0):
    photo = np.asarray(Image.open(PUBLIC / "eye/iris-2048.webp").convert("L"), dtype=float) / 255
    columns, rows = 1100, 240
    r = np.linspace(PUPIL, IRIS, rows)
    ring = turned(r, np.zeros(rows), columns)
    at = 0.5 + ring[..., :2] / (2 * 6.04)
    look = photo[(2047 * (1 - at[..., 1])).astype(int), (2047 * at[..., 0]).astype(int)]
    look = skin.ndimage.gaussian_filter(look, (1.2, 1.6), mode=("nearest", "wrap"))
    lean = 0.34 * smooth(IRIS, 3.0, r) - 0.10 * smooth(3.1, PUPIL, r)
    front = (
        9.05
        + lean[:, None]
        + 0.17 * (look - 0.5) * smooth(PUPIL, PUPIL + 0.35, r)[:, None] * smooth(IRIS, IRIS - 0.3, r)[:, None]
    )
    behind = 9.05 + lean - np.interp(r, [PUPIL, PUPIL + 0.25, 4.5, IRIS], [0.10, 0.36, 0.42, 0.30])
    points = np.concatenate(
        [
            np.concatenate([ring[..., :2], front[..., None]], -1),
            np.concatenate([ring[..., :2], np.repeat(behind[:, None, None], columns, 1)], -1)[::-1],
        ]
    )
    points[..., :2] *= size
    fibers = Shader("iris")
    color = fibers.picture(PUBLIC / "eye/iris-2048.webp")
    fibers.set(
        Base_Color=color,
        Roughness=0.55,
        Subsurface_Weight=0.08,
        Subsurface_Scale=0.2,
        Coat_Weight=0.35,
        Coat_Roughness=0.25,
    )
    dark = tissue("iris back", (0.020, 0.012, 0.008, 1), rough=0.6, wet=0.3, soft=0.0)
    slots = np.repeat(np.concatenate([np.zeros(rows - 1), np.ones(rows + 1)]), columns)
    place = np.concatenate([at, at[::-1]])
    return [
        mesh("iris", points, sheet(2 * rows, columns, closed=True), [fibers.material, dark], map_to=place, slots=slots)
    ]


def ciliary():
    """A ring of muscle. Its dark inner side carries some seventy folds, from which fine threads hold the lens."""
    folds, columns, rows = 72, 72 * 26, 110
    rng = np.random.default_rng(5)
    s = np.linspace(0, 1, rows)
    around = np.linspace(0, 2 * np.pi, columns, endpoint=False)
    teeth = 0.012 * np.abs(np.sin(24 * around + 0.9 * np.sin(3 * around) + 0.5 * np.sin(7 * around))) ** 2.2
    polar = math.radians(32.5) + s[:, None] * (math.radians(35.5) + teeth[None])
    outer = 10.82 * direction(polar, np.repeat(around[None], rows, 0))
    drift = 0.35 * np.interp(
        around, np.linspace(0, 2 * np.pi, folds + 1), np.append(d := rng.uniform(-1, 1, folds), d[0])
    )
    tall = np.interp(around, np.linspace(0, 2 * np.pi, folds + 1), np.append(h := rng.uniform(0.75, 1.1, folds), h[0]))
    ridge = (0.5 + 0.5 * np.cos(folds * around + drift)) ** 2.2 * tall
    crest = smooth(0.03, 0.13, s) * smooth(0.46, 0.25, s)
    thick = np.interp(s, [0, 0.10, 0.28, 0.45, 1], [0.85, 1.25, 0.75, 0.26, 0.16])
    wrinkle = 0.05 * np.sin(folds * 3 * around)[None] * smooth(0.40, 0.6, s)[:, None] * smooth(1, 0.8, s)[:, None]
    depth = thick[:, None] + 1.25 * crest[:, None] * ridge[None] + 0.4 * wrinkle
    inner = outer - depth[..., None] * direction(polar, np.repeat(around[None], rows, 0))
    # The folds reach inward, toward the lens, more than back into the eye.
    inner[..., 2] += 0.42 * crest[:, None] * ridge[None]
    points = np.concatenate([outer, inner[::-1]])
    pale = crest[:, None] * ridge[None] ** 1.4
    brown = np.array([0.055, 0.030, 0.019]) + pale[..., None] * np.array([0.66, 0.50, 0.37])
    brown = brown * (1 + 0.25 * smooth(0.45, 0.7, s)[:, None, None])
    # Outside lies the muscle itself, with fibers that run from front to back, darker where it thins out.
    grain = skin.ndimage.gaussian_filter(rng.standard_normal((rows, columns)), (14, 1.3), mode=("nearest", "wrap"))
    grain /= grain.std()
    tan = (
        np.array([0.44, 0.31, 0.24])
        * (1 + 0.10 * grain[..., None])
        * (1 - 0.62 * smooth(0.42, 0.95, s)[:, None, None] * np.array([0.8, 1, 1.05]))
    )
    outer = outer + (0.007 * grain * smooth(0, 0.05, s)[:, None] * smooth(1, 0.9, s)[:, None])[..., None] * direction(
        polar, np.repeat(around[None], rows, 0)
    )
    points = np.concatenate([outer, inner[::-1]])
    colors = np.concatenate([np.concatenate([tan, brown[::-1]]), np.ones((2 * rows, columns, 1))], -1)
    flesh = Shader("ciliary body")
    flesh.set(
        Base_Color=flesh.attribute("tone").outputs["Color"],
        Roughness=0.4,
        Subsurface_Weight=0.15,
        Subsurface_Radius=(1.0, 0.4, 0.25),
        Subsurface_Scale=0.35,
    )
    flesh.set(Normal=flesh.bump(flesh.noise(5.0), 0.018), Coat_Weight=0.4, Coat_Roughness=0.24)
    ring = mesh("ciliary body", points, sheet(2 * rows, columns, closed=True), [flesh.material], colors=colors)

    lines = []
    for k in range(folds * 6):
        a = 2 * np.pi * (k + rng.uniform(-0.4, 0.4)) / (folds * 6)
        low = k % 3 - 1
        begin = 9.35 * direction(np.array(math.radians(49 + rng.uniform(-3, 5))), np.array(a))
        end = np.array(
            [
                (LENS + 0.02) * math.cos(a + rng.normal(0, 0.012)),
                (LENS + 0.02) * math.sin(a),
                LENS_AT + 0.42 * low + rng.normal(0, 0.06),
            ]
        )
        t = np.linspace(0, 1, 9)[:, None]
        lines.append(begin + (end - begin) * t + np.array([0, 0, -0.10]) * np.sin(np.pi * t))
    silk = Shader("zonules")
    silk.set(Base_Color=(0.93, 0.92, 0.88, 1), Roughness=0.25, Transmission_Weight=0.35, Alpha=0.85)
    return [ring, tubes("zonules", lines, [0.034] * len(lines), silk.material, 1)]


def lens():
    t = np.linspace(0, np.pi, 200)
    r = LENS * np.sin(t) ** 0.92
    z = LENS_AT + np.where(t < np.pi / 2, 1.66 * np.abs(np.cos(t)) ** 1.12, -2.36 * np.abs(np.cos(t)) ** 1.05)
    jelly = clear("lens", (1.0, 0.96, 0.84), 1.42, bumps=(0.35, 0.02))
    whole = mesh("lens", turned(r, z, 256), sheet(200, 256)[:, ::-1], [jelly])
    return [whole]


def vitreous():
    ball = np.linspace(0, math.radians(110.5), 200)
    edge = 10.32
    r, z = edge * np.sin(ball), -edge * np.cos(ball)
    # In front it rounds off, and the lens has left its print.
    u = np.linspace(0, 1, 120)[1:]
    r = np.concatenate([r, r[-1] * (1 - u)])
    dent = 0.30 * np.exp(-((r[200:] / 4.6) ** 2))
    z = np.concatenate([z, z[199] + 1.35 * np.sin(np.pi / 2 * np.minimum(1, u * 2.3)) ** 1.2 - dent])
    z[190:225] = skin.ndimage.gaussian_filter1d(z, 6)[190:225]
    r[190:225] = skin.ndimage.gaussian_filter1d(r, 6)[190:225]
    points = turned(np.maximum(r, 0), z, 320)
    rng = np.random.default_rng(3)
    sag = sum(0.05 / k * np.sin(k * points[..., (k + 1) % 3] * 0.5 + rng.uniform(0, 6)) for k in range(1, 6))
    points += sag[..., None] * points / 10
    # Its faces look inward on purpose. Light then bends as in a bubble, which shows the rim and the print of the lens.
    gel = clear("vitreous", (0.98, 0.995, 0.99), 1.12, bumps=(0.30, 0.06))
    return [mesh("vitreous", points, sheet(len(r), 320)[:, ::-1], [gel])]


def retina(skins, far):
    photo = tissue("retina", skins / "retina.png", rough=0.34, wet=0.9, soft=0.10, depth=0.3, grain=(1.6, 0.05))
    film = tissue("retina outside", (0.62, 0.30, 0.22, 1), rough=0.45, wet=0.6, soft=0.35)
    return [
        shell(
            "retina",
            lambda a: np.full_like(a, 10.55),
            lambda a: 10.55 - 0.27 * np.ones_like(a),
            0,
            bowl(far),
            [film, photo, film],
            back=True,
            widest=REACH,
            ragged=0.05,
            seed=2,
        )
    ]


def pigment(skins, far):
    dark = tissue("pigment layer", skins / "pigment.png", rough=0.62, wet=0.30, soft=0.0, grain=(26.0, 0.012))
    return [
        shell(
            "pigment layer",
            lambda a: np.full_like(a, 10.68),
            lambda a: np.full_like(a, 10.58),
            0,
            bowl(far),
            [dark] * 3,
            back=True,
            widest=REACH,
            ragged=0.05,
            seed=4,
        )
    ]


def choroid(skins, far):
    """Almost nothing but blood vessels. They run together in four whirls, where the veins leave the eye."""
    bed = tissue("choroid", skins / "choroid.png", rough=0.45, wet=0.7, soft=0.2)
    under = tissue("choroid outside", (0.26, 0.062, 0.042, 1), rough=0.5, wet=0.6)
    parts = [
        shell(
            "choroid",
            lambda a: np.full_like(a, 10.88),
            lambda a: np.full_like(a, 10.70),
            0,
            bowl(far),
            [under, bed, bed],
            back=True,
            widest=REACH,
            ragged=0.05,
            seed=5,
        )
    ]
    rng = np.random.default_rng(21)
    edge = bowl(far)
    whirls = [
        direction(np.array(math.pi - 1.02 + rng.uniform(-0.06, 0.06)), np.array(math.radians(a + rng.uniform(-9, 9))))
        for a in (45, 135, 225, 315)
    ]
    veins, wide = [], []
    for k in range(1500):
        around = rng.uniform(0, 2 * np.pi)
        p = direction(np.array(math.pi - edge(around) * rng.uniform(0, 1) ** 0.62), np.array(around))
        home = whirls[int(np.argmax([p @ w for w in whirls]))] if rng.uniform() > 0.10 else whirls[rng.integers(4)]
        hand = 1 if k % 2 else -1
        line, size, thin = [], [], rng.uniform(0.07, 0.17)
        for _ in range(260):
            toward = home - p * (p @ home)
            left = np.linalg.norm(toward)
            if left < 0.045 or -p[2] < math.cos(edge(math.atan2(p[1], p[0])) - 0.02):
                break
            side = np.cross(p, toward / left)
            lean = 0.55 * hand * np.exp(-left / 0.35) + 0.22 * np.sin(9 * left + k)
            p = p + 0.012 * (toward / left + lean * side)
            p /= np.linalg.norm(p)
            line.append(p.copy())
            size.append(thin * (1 + 1.5 * np.exp(-left / 0.30)))
        if len(line) > 8:
            size = np.array(size) * np.minimum(1, np.arange(len(line)) / 6 + 0.35)
            veins.append(np.array(line) * (10.86 + 0.30 * size[:, None] + rng.uniform(0, 0.05)))
            wide.append(size)
    blood = Shader("choroid vessels")
    mottled = blood.noise(1.1, 5.0)
    blood.set(
        Base_Color=blood.ramp(
            mottled, (0.25, (0.28, 0.036, 0.032)), (0.55, (0.48, 0.075, 0.058)), (0.85, (0.62, 0.17, 0.12))
        ),
        Roughness=0.33,
    )
    blood.set(Subsurface_Weight=0.15, Subsurface_Scale=0.25, Coat_Weight=0.9, Coat_Roughness=0.12)
    return [*parts, tubes("choroid vessels", veins, wide, blood.material, 2)]


def back_white(skins):
    cream = Shader("sclera")
    height = cream.add("ShaderNodeSeparateXYZ", {"Vector": cream.add("ShaderNodeTexCoord").outputs["Object"]}).outputs[
        "Z"
    ]
    forward = cream.add(
        "ShaderNodeMapRange", {"Value": height, "From Min": -3.5, "From Max": 3.5}, interpolation_type="SMOOTHSTEP"
    ).outputs[0]
    color = cream.mix(forward, cream.picture(skins / "back.png", "UVMap"), cream.picture(skins / "white.png", "front"))
    cream.set(
        Base_Color=color,
        Roughness=0.42,
        Subsurface_Weight=0.28,
        Subsurface_Radius=(1.0, 0.35, 0.2),
        Subsurface_Scale=0.9,
    )
    cream.set(Normal=cream.bump(cream.noise(2.2), 0.03), Coat_Weight=0.5, Coat_Roughness=0.12, Coat_IOR=1.34)
    cream = cream.material
    fusca = Shader("sclera inside")
    stain = fusca.noise(0.28, 9.0, roughness=0.62)
    fusca.set(
        Base_Color=fusca.ramp(
            stain, (0.30, (0.20, 0.115, 0.070)), (0.52, (0.44, 0.31, 0.21)), (0.75, (0.60, 0.46, 0.33))
        ),
        Roughness=0.5,
    )
    fusca.set(
        Normal=fusca.bump(fusca.noise(3.0), 0.03),
        Coat_Weight=0.5,
        Coat_Roughness=0.15,
        Subsurface_Weight=0.15,
        Subsurface_Scale=0.5,
    )
    inner = fusca.material
    edge = tissue("sclera edge", (0.82, 0.76, 0.66, 1), rough=0.5, wet=0.4, soft=0.3)
    thickness = lambda a: np.interp(a, [0, 0.5, 1.4, 2.1], [1.0, 0.85, 0.60, 0.55])  # noqa: E731
    return [
        shell(
            "sclera",
            lambda a: np.full_like(a, GLOBE),
            lambda a: GLOBE - thickness(a) * 0.98,
            0,
            math.pi - OPEN,
            [cream, inner, edge],
            back=True,
            seed=6,
        )
    ]


def nerve():
    """The optic nerve in its sheath, cut off nine millimeters behind the eye."""
    start = -direction(np.array(NERVE), np.array(0.0))
    start = np.array([-math.sin(NERVE), 0, -math.cos(NERVE)]) * (GLOBE - 0.5)
    t = np.linspace(0, 1, 60)[:, None]
    handle = start + np.array([-math.sin(NERVE), 0, -math.cos(NERVE)]) * 4.5
    end = start + np.array([-1.6, 0.4, -9.8])
    path = (1 - t) ** 2 * start + 2 * t * (1 - t) * handle + t**2 * end
    ahead = np.gradient(path, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    side = np.cross(ahead, [0, 1, 0])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up = np.cross(side, ahead)
    around = np.linspace(0, 2 * np.pi, 96, endpoint=False)

    def tube(radius, first=0, last=60):
        ring = (
            np.cos(around)[None, :, None] * side[first:last, None]
            + np.sin(around)[None, :, None] * up[first:last, None]
        )
        return path[first:last, None] + radius[first:last, None, None] * ring

    flare = 1.95 + 0.75 * np.exp(-t[:, 0] / 0.055) + 0.04 * np.sin(9 * t[:, 0])
    sheath = tissue(
        "nerve sheath",
        (0.80, 0.71, 0.60, 1),
        rough=0.45,
        wet=0.6,
        soft=0.3,
        normal=lambda s: s.bump(s.noise(1.6, 8.0, stretch=(6, 6, 0.8)), 0.09),
    )
    skin_tube = tube(flare)
    lip = np.stack([tube(np.full(60, k), 59, 60)[0] for k in (1.95, 1.86, 1.72)])
    hollow = tube(np.full(60, 1.70), 52, 60)[::-1]
    outside = np.concatenate([skin_tube, lip, hollow])
    parts = [mesh("nerve sheath", outside, sheet(len(outside), 96)[:, ::-1], [sheath])]
    core = Shader("nerve")
    cells = core.add(
        "ShaderNodeTexVoronoi",
        {"Vector": core.add("ShaderNodeTexCoord").outputs["Object"], "Scale": 4.6},
        feature="DISTANCE_TO_EDGE",
    ).outputs["Distance"]
    core.set(
        Base_Color=core.ramp(cells, (0.0, (0.55, 0.36, 0.28)), (0.10, (0.90, 0.80, 0.66)), (1.0, (0.95, 0.88, 0.76))),
        Roughness=0.4,
        Subsurface_Weight=0.4,
        Subsurface_Scale=0.5,
    )
    core.set(Normal=core.bump(cells, 0.10), Coat_Weight=0.8, Coat_Roughness=0.15)
    body = tube(np.full(60, 1.55), 50, 60)
    dome = np.stack(
        [
            path[-1]
            + 0.22 * ahead[-1] * (1 - k**2)
            + 1.55 * k * (np.cos(around)[:, None] * side[-1] + np.sin(around)[:, None] * up[-1])
            for k in np.linspace(1, 0.001, 14)
        ]
    )
    bundle = np.concatenate([body, dome])
    parts.append(mesh("nerve", bundle, sheet(len(bundle), 96)[:, ::-1], [core.material]))
    red = tissue("nerve vessel", (0.42, 0.03, 0.025, 1), rough=0.3, wet=0.9)
    parts.append(
        tubes(
            "nerve vessel", [np.stack([path[-1] + ahead[-1] * k for k in (0.0, 0.30)]) + 0.16 * side[-1]], [0.34], red
        )
    )
    parts.append(
        tubes(
            "nerve vessel two",
            [np.stack([path[-1] + ahead[-1] * k for k in (0.0, 0.27)]) - 0.22 * side[-1] + 0.1 * up[-1]],
            [0.26],
            red,
        )
    )
    return parts


# ---------------------------------------------------------------- the studio


def view(axis, turn):
    """The camera's right, up and backward, once the eye has turned this far: left on wide screens, up on tall."""
    c, s = math.cos(turn), math.sin(turn)
    if axis == "wide":
        lift = 0.21 * turn / math.radians(48)
        toward = np.array([s * math.cos(lift), math.sin(lift), c * math.cos(lift)])
        right = np.cross([0, 1, 0], toward)
        right /= np.linalg.norm(right)
        return right, np.cross(toward, right), toward
    return np.array([1.0, 0, 0]), np.array([0, c, s]), np.array([0, -s, c])


def studio(samples):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    preferences = bpy.context.preferences.addons["cycles"].preferences
    preferences.compute_device_type = "OPTIX"
    preferences.get_devices()
    for device in preferences.devices:
        device.use = device.type == "OPTIX"
    cycles = scene.cycles
    cycles.device, cycles.samples, cycles.use_denoising, cycles.denoiser = "GPU", samples, True, "OPENIMAGEDENOISE"
    cycles.max_bounces, cycles.transmission_bounces, cycles.transparent_max_bounces = 14, 12, 16
    cycles.film_transparent_glass, cycles.sample_clamp_indirect = True, 6.0
    scene.render.film_transparent = True
    scene.render.image_settings.file_format, scene.render.image_settings.color_mode = "PNG", "RGBA"
    scene.view_settings.view_transform, scene.view_settings.look = "Standard", "None"

    # One warm lamp from the upper left, and the faint brown glow of the room it stands in.
    world = bpy.data.worlds.new("room")
    scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    where = nodes.new("ShaderNodeTexCoord")
    turn = nodes.new("ShaderNodeMapping")
    turn.name = "turn"
    tilt = nodes.new("ShaderNodeVectorMath")
    tilt.operation = "DOT_PRODUCT"
    tilt.inputs[1].default_value = (-0.40, 0.42, 0.10)
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = (
        (0.030, 0.023, 0.014, 1),
        (0.21, 0.150, 0.075, 1),
    )
    shift = nodes.new("ShaderNodeMath")
    shift.operation, shift.inputs[1].default_value = "ADD", 0.42
    links.new(where.outputs["Generated"], turn.inputs["Vector"])
    links.new(turn.outputs["Vector"], tilt.inputs[0])
    links.new(tilt.outputs["Value"], shift.inputs[0])
    links.new(shift.outputs[0], ramp.inputs["Fac"])
    # For clear parts there is a second room: dark behind them and bright at the sides, as photographers light glass.
    flat = nodes.new("ShaderNodeVectorMath")
    flat.operation, flat.inputs[1].default_value = "MULTIPLY", (1, 1, 0)
    aside = nodes.new("ShaderNodeVectorMath")
    aside.operation = "LENGTH"
    sides = nodes.new("ShaderNodeMapRange")
    sides.interpolation_type = "SMOOTHSTEP"
    sides.inputs["From Min"].default_value, sides.inputs["From Max"].default_value = 0.42, 1.0
    panel = nodes.new("ShaderNodeValToRGB")
    panel.color_ramp.elements[0].color, panel.color_ramp.elements[1].color = (
        (0.10, 0.085, 0.062, 1),
        (1.05, 0.83, 0.55, 1),
    )
    lit = nodes.new("ShaderNodeVectorMath")
    lit.operation = "SCALE"
    room = nodes.new("ShaderNodeMix")
    room.name, room.data_type = "room", "RGBA"
    room.inputs["Factor"].default_value = 0
    links.new(turn.outputs["Vector"], flat.inputs[0])
    links.new(flat.outputs["Vector"], aside.inputs[0])
    links.new(aside.outputs["Value"], sides.inputs["Value"])
    links.new(shift.outputs[0], panel.inputs["Fac"])
    links.new(panel.outputs["Color"], lit.inputs[0])
    links.new(sides.outputs[0], lit.inputs["Scale"])
    links.new(ramp.outputs["Color"], room.inputs[6])
    links.new(lit.outputs["Vector"], room.inputs[7])
    links.new(room.outputs[2], nodes["Background"].inputs["Color"])
    nodes["Background"].inputs["Strength"].default_value = 0.55

    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.type = "ORTHO"
    camera.data.clip_end = 400
    scene.collection.objects.link(camera)
    scene.camera = camera
    lamps = []
    for name, at, size, power, color in (
        ("key", (-40, 40, 34), 34, 36000, (1.0, 0.80, 0.54)),
        ("window", (-22, 27, 58), 9, 2600, (1.0, 0.88, 0.70)),
        ("edge", (34, 22, -44), 14, 5200, (1.0, 0.62, 0.32)),
    ):
        lamp = bpy.data.objects.new(name, bpy.data.lights.new(name, "AREA"))
        lamp.data.size, lamp.data.energy, lamp.data.color = size, power, color
        lamp.data.shape = "SQUARE" if name == "window" else "DISK"
        scene.collection.objects.link(lamp)
        lamps.append((lamp, np.array(at, dtype=float)))
    return scene, camera, lamps


def aim(camera, lamps, axis, turn, middle=(0, 0, 0)):
    """Camera and lamps keep their places. It is the eye that turns, but moving them instead comes to the same."""
    right, up, toward = view(axis, turn)
    frame = Matrix(np.column_stack([right, up, toward]).tolist())
    middle = np.asarray(middle, dtype=float)
    bpy.context.scene.world.node_tree.nodes["turn"].inputs["Rotation"].default_value = frame.transposed().to_euler()
    camera.matrix_world = Matrix.Translation(middle + 150 * toward) @ frame.to_4x4()
    for lamp, at in lamps:
        place = middle + np.column_stack([right, up, toward]) @ at
        z = place - middle
        z /= np.linalg.norm(z)
        x = np.cross([0.1, 1, 0.05], z)
        x /= np.linalg.norm(x)
        lamp.matrix_world = (
            Matrix.Translation(place) @ Matrix(np.column_stack([x, np.cross(z, x), z]).tolist()).to_4x4()
        )


def closed(skins):
    """What only the closed eye shows: one skin without a cut, and water behind the cornea instead of air."""
    curve, stop = 7.8, GLOBE * math.sin(math.radians(69))
    r = np.concatenate(
        [
            np.linspace(0, 1, 90) ** 0.8 * 5.2,
            np.linspace(5.2, 7.0, 90)[1:],
            np.linspace(7.0, stop, 90)[1:],
            [stop + 1e-4],
        ]
    )
    dome = math.sqrt(GLOBE**2 - LIMBUS**2) - math.sqrt(curve**2 - LIMBUS**2) + np.sqrt(np.maximum(curve**2 - r**2, 0))
    ball = np.sqrt((GLOBE + 0.01) ** 2 - r**2)
    dome = np.where(r < 7, dome, ball - 1)
    # A shallow furrow, not a crease, lies between the cornea and the white.
    z = 0.5 * (dome + ball + np.sqrt((dome - ball) ** 2 + 0.05**2 * np.exp(-(((r - LIMBUS) / 0.7) ** 2))))
    polar = np.linspace(math.radians(69), math.asin(5.72 / GLOBE), 40)
    points = turned(np.append(r, (GLOBE - 0.35) * np.sin(polar)), np.append(z, (GLOBE - 0.35) * np.cos(polar)), 512)

    eye = Shader("closed eye")
    away = eye.add("ShaderNodeSeparateXYZ", {"Vector": eye.add("ShaderNodeTexCoord").outputs["Object"]}).outputs
    squares = [eye.add("ShaderNodeMath", {0: away[k], 1: 2.0}, operation="POWER").outputs[0] for k in "XY"]
    radius = eye.add(
        "ShaderNodeMath",
        {0: eye.add("ShaderNodeMath", {0: squares[0], 1: squares[1]}).outputs[0], 1: 0.5},
        operation="POWER",
    ).outputs[0]
    # No line parts the clear cornea from the white. One turns into the other within a millimeter.
    ragged = eye.add(
        "ShaderNodeMath",
        {0: radius, 1: eye.add("ShaderNodeMath", {0: eye.noise(1.4, 4.0), 1: 0.45}, operation="MULTIPLY").outputs[0]},
    ).outputs[0]
    clear_share = eye.add(
        "ShaderNodeMapRange",
        {"Value": ragged, "From Min": LIMBUS - 0.45, "From Max": LIMBUS + 0.25, "To Min": 1.0, "To Max": 0.0},
        interpolation_type="SMOOTHSTEP",
    ).outputs[0]
    white_share = eye.add("ShaderNodeMath", {0: 1.0, 1: clear_share}, operation="SUBTRACT").outputs[0]
    share = lambda value: eye.add("ShaderNodeMath", {0: white_share, 1: value}, operation="MULTIPLY").outputs[0]  # noqa: E731
    eye.set(
        Base_Color=eye.mix(clear_share, eye.picture(skins / "white.png"), (1, 1, 1, 1)),
        Roughness=share(0.40),
        IOR=1.336,
    )
    eye.set(
        Transmission_Weight=clear_share,
        Subsurface_Weight=share(0.28),
        Subsurface_Radius=(1.0, 0.35, 0.2),
        Subsurface_Scale=0.9,
    )
    grain = eye.add("ShaderNodeBump", {"Height": eye.noise(2.2), "Distance": 0.03, "Strength": white_share}).outputs[
        "Normal"
    ]
    eye.set(Normal=grain, Coat_Weight=share(0.55), Coat_Roughness=0.09, Coat_IOR=1.34)
    eye.plug(eye.surface.inputs["Coat Normal"], eye.bump(eye.noise(0.8, 3.0), 0.05))
    # The lamp shines straight through the clear part. Otherwise the iris would lie in the shadow of its own window.
    lamp = eye.add(
        "ShaderNodeMath",
        {0: eye.add("ShaderNodeLightPath").outputs["Is Shadow Ray"], 1: clear_share},
        operation="MULTIPLY",
    ).outputs[0]
    mixed = eye.add(
        "ShaderNodeMixShader", {0: lamp, 1: eye.surface.outputs[0], 2: eye.add("ShaderNodeBsdfTransparent").outputs[0]}
    )
    eye.links.new(mixed.outputs[0], eye.nodes["Material Output"].inputs["Surface"])
    inner = tissue("angle", (0.16, 0.11, 0.07, 1), rough=0.6, wet=0.3)
    slots = np.repeat(np.append(np.zeros(len(r) - 1), np.ones(40)), 512)
    faces = sheet(len(r) + 40, 512)[:, ::-1]
    thing = mesh("closed eye", points, faces, [eye.material, inner], map_to=flat_map(points, WHITE, False), slots=slots)
    # Through the cornea the iris looks larger. This one is smaller by as much, to match the photo on the page.
    return [thing, *iris(0.9)]


def stopper():
    """Shut, an eye is black inside. Without this, light would leak in through the walls."""
    black = Shader("black")
    black.set(Base_Color=(0, 0, 0, 1), Roughness=1.0, Specular_IOR_Level=0.0)
    return [mesh("stopper", turned(np.linspace(0, 5.2, 8), np.full(8, 8.35), 96), sheet(8, 96), [black.material])]


def build(skins, axis):
    """All parts. ``axis`` says from which side the camera will look into the bowls."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    far = math.pi if axis == "wide" else math.pi / 2
    return {
        "cornea": cornea(),
        "front": front_white(skins),
        "iris": iris(),
        "ciliary": ciliary(),
        "lens": lens(),
        "vitreous": vitreous(),
        "retina": retina(skins, far),
        "pigment": pigment(skins, far),
        "choroid": choroid(skins, far),
        "sclera": back_white(skins) + muscles() + nerve(),
        "stopper": stopper(),
        "closed": closed(skins),
    }


def paint(skins):
    skins.mkdir(parents=True, exist_ok=True)
    if not (skins / "choroid.png").exists():
        skin.retina(skins / "retina.png", 6.45 / (10.28 * REACH))
        skin.white(
            skins / "white.png", math.asin(LIMBUS / GLOBE) / WHITE, [math.radians(a) for a, *_ in MUSCLES.values()]
        )
        skin.back(skins / "back.png", (-NERVE / (math.pi - OPEN), 0.0))
        skin.velvet(skins / "pigment.png", (0.34, 0.185, 0.105), 3, 0.55)
        skin.velvet(skins / "choroid.png", (0.40, 0.125, 0.085), 4, 0.25, vessels=520)


# ---------------------------------------------------------------- the pictures

#: From the back of the picture to the front. "near" is the wall of the sclera on the camera's side, which covers what
#: is still inside.
ORDER = [
    "sclera",
    "choroid",
    "pigment",
    "retina",
    "vitreous",
    "near",
    "lens",
    "ciliary",
    "stopper",
    "iris",
    "front",
    "cornea",
]
TURN = math.radians(48)


def shoot(scene, camera, folder, name, wide, tall, scale):
    """Render a field of so many millimeters, from the camera."""
    scene.render.resolution_x, scene.render.resolution_y = round(wide * scale), round(tall * scale)
    camera.data.ortho_scale = max(wide, tall)
    scene.render.filepath = str(folder / f"{name}.png")
    bpy.ops.render.render(write_still=True)
    return np.asarray(Image.open(scene.render.filepath).convert("RGBA"), dtype=np.float64) / 255


#: Clear parts are seen by the light they catch. This much of their own color stays where they catch none.
CLEAR = {"cornea": (0.05, (200, 205, 200)), "lens": (0.16, (222, 178, 104)), "vitreous": (0.07, (186, 204, 206))}


def glass(scene, shot, name):
    """Render a clear part so that whatever lies behind it on the page shines through."""
    mix = scene.world.node_tree.nodes["room"].inputs["Factor"]
    mix.default_value, scene.cycles.film_transparent_glass = 1.0, False
    pixels = shot()
    mix.default_value, scene.cycles.film_transparent_glass = 0.0, True
    share, own = CLEAR[name]
    light, inside = pixels[..., :3] * pixels[..., 3:], pixels[..., 3:]
    alpha = np.clip(1.1 * light.max(axis=2, keepdims=True), 0, 1)
    whole = alpha + share * inside * (1 - alpha)
    color = (light + np.array(own) / 255 * share * inside * (1 - alpha)) / np.maximum(whole, 1e-4)
    return np.concatenate([color.clip(0, 1), whole], -1)


def only(parts, *names):
    for name, things in parts.items():
        for thing in things:
            thing.hide_render = name not in names


def near_side(parts, axis):
    """The sclera painted white where its outside faces the camera, and black elsewhere."""
    white, black = Shader("white mask"), Shader("black mask")
    for shader, value in ((white, 1.0), (black, 0.0)):
        shader.set(
            Base_Color=(0, 0, 0, 1),
            Specular_IOR_Level=0.0,
            Emission_Color=(value, value, value, 1),
            Emission_Strength=1.0,
        )
    rim = Shader("rim mask")
    split = rim.add("ShaderNodeSeparateXYZ", {"Vector": rim.add("ShaderNodeTexCoord").outputs["Object"]}).outputs
    side = (
        split["X"]
        if axis == "wide"
        else rim.add("ShaderNodeMath", {0: split["Y"], 1: -1.0}, operation="MULTIPLY").outputs[0]
    )
    step = rim.add("ShaderNodeMath", {0: side, 1: 1.5}, operation="GREATER_THAN").outputs[0]
    rim.set(Base_Color=(0, 0, 0, 1), Specular_IOR_Level=0.0, Emission_Color=step, Emission_Strength=1.0)
    kept = []
    for thing in parts["sclera"]:
        slots = thing.data.materials
        kept.append((thing, list(slots)))
        for i in range(len(slots)):
            slots[i] = [rim, black, rim][i].material if thing.name == "sclera" else white.material
    return kept


def store(pixels, folder, name, scale, sizes):
    """Cut away the empty margin and save. Gives back where the picture belongs, in millimeters."""
    height, width = pixels.shape[:2]
    rows, columns = np.flatnonzero(pixels[..., 3].max(1) > 0.004), np.flatnonzero(pixels[..., 3].max(0) > 0.004)
    top, bottom, left, right = rows[0] - 2, rows[-1] + 3, columns[0] - 2, columns[-1] + 3
    top, left, bottom, right = max(0, top), max(0, left), min(height, bottom), min(width, right)
    cut = pixels[top:bottom, left:right]
    alpha = cut[..., 3:].clip(0, 1)
    color = np.where(alpha > 1e-4, cut[..., :3], 0)
    whole = Image.fromarray((np.concatenate([color, alpha], -1).clip(0, 1) * 255).round().astype(np.uint8))
    for tag, share in sizes.items():
        size = (max(1, round(whole.width * share)), max(1, round(whole.height * share)))
        whole.resize(size, Image.LANCZOS).save(folder / f"{name}{tag}.webp", quality=80, method=6, alpha_quality=90)
    return {
        "x": round((left - width / 2) / scale, 3),
        "y": round((top - height / 2) / scale, 3),
        "width": round((right - left) / scale, 3),
        "height": round((bottom - top) / scale, 3),
    }


def tell(out, target=Path(__file__).parents[1] / "apps/web/src/components/opening/places.ts"):
    """Where each picture belongs, for the page."""
    lines = [
        "// Written by ml/site_eye.py together with the pictures in public/opening/eye. Lengths are millimeters.",
        "",
        "/** Left and top edge from the middle of the eye, then width and height. */",
        "export type Place = readonly [number, number, number, number];",
        "",
    ]
    for axis in ("wide", "tall"):
        facts = json.loads((out / axis / "places.json").read_text())
        place = lambda p: "[" + ", ".join(f"{p[k]:g}" for k in ("x", "y", "width", "height")) + "]"  # noqa: E731
        lines += [f"export const {axis.upper()} = {{", "  /** Which way the front of the eye points on the screen. */"]
        lines += [f"  away: [{facts['away'][0]:g}, {facts['away'][1]:g}],", "  parts: {"]
        lines += [f"    {name}: {place(p)}," for name, p in facts["parts"].items()]
        lines += ["  },", "  turn: ["] + [f"    {place(p)}," for p in facts["turn"]] + ["  ],", "} as const;", ""]
    target.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def portray(axis, args):
    """All pictures for one shape of screen."""
    folder = args.web / axis
    folder.mkdir(parents=True, exist_ok=True)
    parts = build(args.out / "skins", axis)
    scene, camera, lamps = studio(args.samples)
    raw = args.out / axis
    raw.mkdir(exist_ok=True)
    aim(camera, lamps, axis, TURN)
    right, up, _ = view(axis, TURN)
    known = raw / "places.json"
    facts = json.loads(known.read_text()) if known.exists() else {"parts": {}}
    facts["away"] = [round(float(right[2]), 4), round(float(-up[2]), 4)]
    field = 62
    for name in [part for part in ORDER if not args.only or part in args.only]:
        if name == "near":
            only(parts, "sclera")
            kept = near_side(parts, axis)
            scene.cycles.samples, scene.cycles.use_denoising = 24, False
            mask = shoot(scene, camera, raw, "near", field, field, args.scale)
            scene.cycles.samples, scene.cycles.use_denoising = args.samples, True
            for thing, slots in kept:
                for i, material in enumerate(slots):
                    thing.data.materials[i] = material
            pixels = np.asarray(Image.open(raw / "sclera.png").convert("RGBA"), dtype=np.float64) / 255
            share = np.where(mask[..., 3] > 1e-3, mask[..., 0] / np.maximum(mask[..., 3], 1e-3), 0).clip(0, 1)
            pixels[..., 3] *= share
        else:
            only(parts, name)

            def shot(name=name):
                return shoot(scene, camera, raw, name, field, field, args.scale)

            pixels = glass(scene, shot, name) if name in CLEAR else shot()
        facts["parts"][name] = store(pixels, folder, name, args.scale, {"": 0.5, "-2x": 1.0})
    facts["parts"] = {name: facts["parts"][name] for name in ORDER if name in facts["parts"]}
    if not args.only or "turn" in args.only:
        only(parts, "sclera", "ciliary", "stopper", "closed")
        facts["turn"] = []
        for k in range(args.frames):
            aim(camera, lamps, axis, TURN * k / (args.frames - 1))
            # The camera is close when the eye appears, and the last picture gives way to the sharp parts.
            scale = args.scale * (1 if k in (0, args.frames - 1) else 0.6)
            pixels = shoot(scene, camera, raw, f"turn-{k:02}", field, field, scale)
            facts["turn"].append(store(pixels, folder, f"turn-{k:02}", scale, {"": 1.0}))
    known.write_text(json.dumps(facts, indent=1))


def main():
    options = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    options.add_argument("--out", type=Path, required=True, help="where textures and raw renders go")
    options.add_argument("--web", type=Path, default=PUBLIC / "opening/eye")
    options.add_argument("--axis", choices=["wide", "tall"], nargs="+", default=["wide", "tall"])
    options.add_argument("--samples", type=int, default=320)
    options.add_argument("--scale", type=float, default=40, help="pixels per millimeter of the parts")
    options.add_argument("--frames", type=int, default=30)
    options.add_argument("--only", nargs="*", help="just these parts, or 'turn' for the closed eye")
    args = options.parse_args(sys.argv[1:])
    paint(args.out / "skins")
    for axis in args.axis:
        portray(axis, args)
    if all((args.out / axis / "places.json").exists() for axis in ("wide", "tall")):
        tell(args.out)


if __name__ == "__main__":
    main()
