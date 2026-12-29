"""Fast keyframe writing for Blender's layered actions."""
import numpy as np
import bpy
from bpy_extras import anim_utils


def write(ob, path, values, frames=None, idblock=None):
    """values: frames x channels; one linear key per frame."""
    values = np.atleast_2d(np.asarray(values, float))
    d = idblock or ob
    ad = d.animation_data or d.animation_data_create()
    if ad.action is None:
        ad.action = bpy.data.actions.new(d.name + "_anim")
        ad.action_slot = ad.action.slots.new(d.id_type, d.name)
    bag = anim_utils.action_ensure_channelbag_for_slot(ad.action, ad.action_slot)
    n = len(values)
    fr = np.arange(n) if frames is None else np.asarray(frames)
    for c in range(values.shape[1]):
        fc = bag.fcurves.new(path, index=c)
        fc.keyframe_points.add(n)
        fc.keyframe_points.foreach_set("co", np.column_stack([fr, values[:, c]]).ravel())
        fc.keyframe_points.foreach_set("interpolation", [1] * n)
        fc.update()
