"""Materials. Each one writes raw data passes the pixel shader consumes:
AOV 'alb' = flat colour, AOV 'aux' = (light, view depth, part id)."""
import bpy

SKIN, HAIR, JERSEY, SHORTS, SOCK, BOOT, SLEEVE, ARM, HAND, FACE, TRIM = range(1, 12)
EMISSIVE = 15


def lin(h):
    if not isinstance(h, str):
        return (*h[:3], 1)
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return (*[x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c], 1)


def material(name, color=None, image=None, attr=None, part=0, uv=None, alpha_image=False, interp="Closest"):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    out = N("ShaderNodeOutputMaterial")
    if image is not None:
        c = N("ShaderNodeTexImage")
        c.image, c.interpolation = image, interp
        if uv:
            u = N("ShaderNodeUVMap")
            u.uv_map = uv
            L(u.outputs[0], c.inputs[0])
        col = c.outputs["Color"]
    elif attr:
        c = N("ShaderNodeVertexColor")
        c.layer_name = attr
        col = c.outputs["Color"]
    else:
        c = N("ShaderNodeRGB")
        c.outputs[0].default_value = lin(color)
        m.diffuse_color = lin(color)
        col = c.outputs[0]
    if part == EMISSIVE:
        light = N("ShaderNodeValue")
        light.outputs[0].default_value = 1.0
        lo = light.outputs[0]
    else:
        d = N("ShaderNodeBsdfDiffuse")
        d.inputs["Color"].default_value = (1, 1, 1, 1)
        s = N("ShaderNodeShaderToRGB")
        L(d.outputs[0], s.inputs[0])
        bw = N("ShaderNodeRGBToBW")
        L(s.outputs[0], bw.inputs[0])
        lo = bw.outputs[0]
    cam, obj = N("ShaderNodeCameraData"), N("ShaderNodeObjectInfo")
    mul = N("ShaderNodeMath")
    mul.operation = "MULTIPLY_ADD"
    L(obj.outputs["Object Index"], mul.inputs[0])
    mul.inputs[1].default_value, mul.inputs[2].default_value = 16, part
    comb = N("ShaderNodeCombineXYZ")
    L(lo, comb.inputs[0])
    L(cam.outputs["View Z Depth"], comb.inputs[1])
    L(mul.outputs[0], comb.inputs[2])
    for nm, src in (("alb", col), ("aux", comb.outputs[0])):
        a = N("ShaderNodeOutputAOV")
        a.aov_name = nm
        L(src, a.inputs["Color"])
    # Viewport look: simple cel shading, so the .blend is pleasant to edit.
    ramp = N("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    e = ramp.color_ramp.elements
    e[0].color, e[1].color, e[1].position = (0.3, 0.28, 0.5, 1), (1, 1, 1, 1), 0.65
    L(lo, ramp.inputs[0])
    mix = N("ShaderNodeVectorMath")
    mix.operation = "MULTIPLY"
    L(col, mix.inputs[0])
    L(ramp.outputs[0], mix.inputs[1])
    em = N("ShaderNodeEmission")
    L(mix.outputs[0], em.inputs[0])
    L(em.outputs[0], out.inputs["Surface"])
    return m


def image_from_array(name, arr):
    """uint8 HxWx3 (top row first) -> packed Blender image."""
    import numpy as np
    h, w = arr.shape[:2]
    im = bpy.data.images.new(name, w, h)
    px = np.ones((h, w, 4), np.float32)
    px[..., :3] = arr[::-1] / 255.0
    im.pixels.foreach_set(px.ravel())
    im.update()
    im.pack()
    return im
