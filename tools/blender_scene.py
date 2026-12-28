"""Runs inside Blender for render.py: frames of one half of the video, as numbered PNG files.

    blender -b --factory-startup -P blender_scene.py -- <directory of render.py> <human|robot>

The studio is the one of the videos on lean-retarget.github.io: Cycles, three large soft lights, the AgX view, and exact white
behind the hands, the objects and the tabletop. Frames that exist are kept.
"""

import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector
import numpy as np

SAMPLES = 64
SKIN, TABLE = "b9805f", "9ea3ad"


def linear(code):
    values = [int(code[i:i + 2], 16) / 255 for i in (0, 2, 4)] if isinstance(code, str) else code
    return [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in values]


def principled(name, color, roughness, metallic=0.):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    shader = material.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (*linear(color), 1)
    shader.inputs["Roughness"].default_value, shader.inputs["Metallic"].default_value = roughness, metallic
    return material, shader


def skin():
    material, shader = principled("skin", SKIN, .48)
    shader.inputs["Subsurface Weight"].default_value = .08  # more of it blurs the gaps between the fingers
    shader.inputs["Subsurface Radius"].default_value = (1., .42, .25)
    shader.inputs["Subsurface Scale"].default_value = .004
    return material


def painted(name, maps, spec):
    """The maps of looks.py on the object. Their coordinates are computed for every point, so the mesh needs none."""
    material, shader = principled(name, (1, 1, 1), .5)
    nodes, links = material.node_tree.nodes, material.node_tree.links

    def math_node(operation, *values):
        node = nodes.new("ShaderNodeMath")
        node.operation = operation
        for slot, value in zip(node.inputs, values):
            if isinstance(value, (int, float)):
                slot.default_value = value
            else:
                links.new(value, slot)
        return node.outputs[0]

    def picture(label, values):
        rows, columns = values.shape[:2]
        pixels = np.ones((rows, columns, 4), dtype=np.float32)
        pixels[..., :3] = values if values.ndim == 3 else values[..., None]
        image = bpy.data.images.new(f"{name} {label}", columns, rows, float_buffer=True, is_data=True)
        image.pixels.foreach_set(pixels.ravel())
        node = nodes.new("ShaderNodeTexImage")
        node.image, node.extension = image, "EXTEND"
        links.new(place.outputs[0], node.inputs[0])
        return node.outputs[0]

    where, split, place = nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeSeparateXYZ"), nodes.new("ShaderNodeCombineXYZ")
    links.new(where.outputs["Object"], split.inputs[0])
    axis, low, high = (spec["mapping"][key] for key in ("axis", "low", "high"))
    along, first, second = (split.outputs[(axis + k) % 3] for k in range(3))
    if spec["mapping"]["kind"] == "sphere":
        length = nodes.new("ShaderNodeVectorMath")
        length.operation = "LENGTH"
        links.new(where.outputs["Object"], length.inputs[0])
        along = math_node("ARCSINE", math_node("DIVIDE", along, length.outputs["Value"]))
    if spec["mapping"]["kind"] == "plane":
        along, column = second, math_node("DIVIDE", math_node("SUBTRACT", first, low), high - low)
    else:
        column = math_node("MULTIPLY_ADD", math_node("ARCTAN2", second, first), 1 / (2 * math.pi), .5)
    links.new(column, place.inputs[0])
    links.new(math_node("DIVIDE", math_node("SUBTRACT", along, low), high - low), place.inputs[1])

    color, height = picture("colour", maps["color"]), picture("height", maps["height"])
    if noise := spec["extra"].get("noise"):  # fuzz, except where the map `off` is 1
        grain = nodes.new("ShaderNodeTexNoise")
        grain.inputs["Scale"].default_value, grain.inputs["Detail"].default_value = noise["scale"], 4
        links.new(where.outputs["Object"], grain.inputs["Vector"])
        amount = math_node("MULTIPLY", grain.outputs[0], math_node("SUBTRACT", 1., picture("fuzz", maps["off"])))
        height = math_node("MULTIPLY_ADD", amount, noise["height"], height)
        shade = nodes.new("ShaderNodeHueSaturation")
        links.new(color, shade.inputs["Color"])
        links.new(math_node("MULTIPLY_ADD", amount, 2 * noise["color"], 1 - noise["color"]), shade.inputs["Value"])
        color = shade.outputs[0]
    links.new(color, shader.inputs["Base Color"])
    links.new(picture("roughness", maps["roughness"]), shader.inputs["Roughness"])
    links.new(picture("metalness", maps["metallic"]), shader.inputs["Metallic"])
    shader.inputs["Sheen Weight"].default_value = spec["extra"].get("sheen", 0.)
    shader.inputs["Coat Weight"].default_value, shader.inputs["Coat Roughness"].default_value = spec["extra"].get("coat", 0.), .12
    if np.ptp(maps["height"]) or noise:
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = 1.  # heights are metres
        links.new(height, bump.inputs["Height"])
        links.new(bump.outputs[0], shader.inputs["Normal"])
    return material


def add_mesh(scene, name, vertices, faces, material):
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(vertices))
    mesh.vertices.foreach_set("co", vertices.ravel())
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set("vertex_index", faces.ravel())
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    mesh.update(calc_edges=True)
    mesh.materials.append(material)
    item = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(item)
    return item


def soften(item, width):
    bevel = item.modifiers.new("Soft edge", "BEVEL")
    bevel.width, bevel.segments = width, 3
    item.modifiers.new("Planar normals", "WEIGHTED_NORMAL")


def studio(scene, camera, table, lowest):
    """Camera, lights and floor. All sizes follow the distance of the camera."""
    centre, distance = Vector(camera["lookat"]), camera["distance"]
    azimuth, elevation = math.radians(camera["azimuth"]), math.radians(camera["elevation"])
    towards = Vector((math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth), math.sin(elevation)))

    def aimed(name, data, location):
        item = bpy.data.objects.new(name, data)
        scene.collection.objects.link(item)
        item.location = location
        item.rotation_euler = (centre - location).to_track_quat("-Z", "Y").to_euler()
        return item

    lens = bpy.data.cameras.new("Camera")
    lens.sensor_fit, lens.clip_start = "VERTICAL", .001
    lens.lens = lens.sensor_height / (2 * math.tan(math.radians(camera["fovy"]) / 2))
    scene.camera = aimed("Camera", lens, centre - towards * distance)
    side, front, up = Vector((math.sin(azimuth), -math.cos(azimuth), 0)), Vector((-math.cos(azimuth), -math.sin(azimuth), 0)), Vector((0, 0, 1))
    for name, offset, power, size, color in (("Key", -side * .65 + front * .65 + up * 1.2, 42, .78, (1, .94, .86)),
                                             ("Fill", side * .95 + front * .35 + up * .65, 21, 1.05, (.82, .9, 1)),
                                             ("Rim", side * .25 - front * .8 + up * 1.15, 48, .84, (1, .98, .93))):
        light = bpy.data.lights.new(name, "AREA")
        light.energy, light.shape, light.size, light.color = power * distance ** 2, "DISK", size * distance, color
        aimed(name, light, centre + offset * distance)
    if table:
        bpy.ops.mesh.primitive_cube_add(size=1, location=table["pos"])
        block = bpy.context.object
        block.dimensions = [2 * half for half in table["half"]]
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        block.data.materials.append(principled("tabletop", TABLE, .6)[0])
        soften(block, .002)
    under = [lowest - .005] + ([table["pos"][2] - table["half"][2] - .06 * distance] if table else [])
    bpy.ops.mesh.primitive_plane_add(size=200, location=(centre.x, centre.y, min(under)))
    floor = bpy.context.object  # it only reflects light
    floor.data.materials.append(principled("floor", "c4c7c5", .72)[0])
    floor.visible_camera = False
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value, background.inputs["Strength"].default_value = (.74, .8, .89, 1), .32


def white_background(scene):
    """AgX on the picture without its transparency, then exact white behind it; the other way round, edges get a pale outline."""
    scene.render.film_transparent = scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    layers, straight, view, over, result = (tree.nodes.new(f"CompositorNode{kind}") for kind in
                                            ("RLayers", "PremulKey", "ConvertColorSpace", "AlphaOver", "Composite"))
    straight.mapping = "PREMUL_TO_STRAIGHT"
    view.from_color_space, view.to_color_space = "Linear Rec.709", "AgX Base sRGB"
    over.use_premultiply = True
    over.inputs[1].default_value = (1, 1, 1, 1)
    for source, target in ((layers.outputs["Image"], straight.inputs[0]), (straight.outputs[0], view.inputs["Image"]),
                           (view.outputs["Image"], over.inputs[2]), (over.outputs["Image"], result.inputs["Image"])):
        tree.links.new(source, target)
    scene.view_settings.view_transform = "Raw"


def use_gpu(scene):
    preferences = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "METAL", "HIP"):
        try:
            preferences.compute_device_type = kind
        except TypeError:  # not in this build of Blender
            continue
        preferences.refresh_devices()
        found = [device for device in preferences.devices if device.type == kind]
        if found:
            for device in preferences.devices:
                device.use = device == found[0]
            scene.cycles.device = "GPU"
            return
    print("No GPU for Cycles, rendering on the CPU", flush=True)


def main():
    folder, half = Path(sys.argv[-2]), sys.argv[-1]
    data = json.loads((folder / "scene.json").read_text())
    arrays = np.load(folder / f"{half}.npz")
    looks = {name: np.load(folder / f"look_{name}.npz") for name in data["looks"]}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    use_gpu(scene)
    cycles, render = scene.cycles, scene.render
    cycles.use_denoising, cycles.denoiser, cycles.denoising_use_gpu = True, "OPENIMAGEDENOISE", True
    cycles.samples, cycles.adaptive_min_samples, cycles.adaptive_threshold = SAMPLES, 8, .02
    cycles.max_bounces, cycles.use_light_tree = 8, True
    render.use_persistent_data = True
    render.resolution_x, render.resolution_y = data["size"]
    render.image_settings.file_format, render.image_settings.color_mode, render.image_settings.compression = "PNG", "RGB", 30

    materials, items, poses = {}, [], arrays["poses"]
    for index, actor in enumerate(data[half]):
        key = json.dumps(actor["material"], sort_keys=True)
        if key not in materials:
            kind = actor["material"]
            materials[key] = (painted(kind["look"], looks[kind["look"]], data["looks"][kind["look"]]) if "look" in kind else
                              principled(actor["name"], kind["color"], kind["roughness"], kind["metallic"])[0])
        item = add_mesh(scene, actor["name"], arrays[f"vertices_{index}"], arrays[f"faces_{index}"], materials[key])
        item.data.set_sharp_from_angle(angle=math.radians(38))
        if width := data["looks"].get(actor["material"].get("look"), {}).get("extra", {}).get("bevel"):
            soften(item, width)
        items.append(item)
    hands, flesh = [], skin()
    for side in data["hands"] if half == "human" else ():
        vertices = arrays[f"hand_{side}_vertices"]
        hand = add_mesh(scene, f"{side}_hand", vertices[0], arrays[f"hand_{side}_faces"], flesh)
        smooth = hand.modifiers.new("Smooth surface", "SUBSURF")  # MANO has only 778 vertices
        smooth.levels = smooth.render_levels = 2
        hands.append((hand, vertices))
    studio(scene, data["camera"], data["table"], data["lowest"])
    white_background(scene)

    output = folder / half
    output.mkdir(exist_ok=True)
    for frame in data["frames"]:
        png = output / f"{frame:05d}.png"
        if png.exists():
            continue
        for item, pose in zip(items, poses[frame]):
            item.matrix_world = Matrix(pose.tolist()).to_4x4()
        for hand, vertices in hands:
            hand.data.vertices.foreach_set("co", vertices[frame].ravel())
            hand.data.update()
        partial = png.with_suffix(".partial.png")
        render.filepath = str(partial)
        bpy.ops.render.render(write_still=True)
        partial.replace(png)


main()
