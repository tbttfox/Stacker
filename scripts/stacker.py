"""Helpers for building stacker deformer stacks.

    import stacker
    stk = stacker.create('pCube1')
    smooth = stacker.add_layer(stk, 'stackerSmooth')
    stacker.set_falloff(stk, 0, 'primitiveFalloff1.outputWeightFunction')
"""
from maya import cmds


def create(geometry, name=None):
    """Create a stacker deformer on the given geometry."""
    kwargs = {"name": name} if name else {}
    return cmds.deformer(geometry, type="stacker", **kwargs)[0]


def layer_indices(stacker):
    return cmds.getAttr(stacker + ".stack", multiIndices=True) or []


def add_layer(stacker, deformer_type, name=None, component_tags=None, index=None):
    """Create a stacker deformer node and append it to the stack (or put it at `index`).

    Returns (deformer_node, layer_index).
    """
    if index is None:
        indices = layer_indices(stacker)
        index = indices[-1] + 1 if indices else 0
    node = cmds.createNode(deformer_type, name=name) if name else cmds.createNode(deformer_type)
    layer = "{}.stack[{}]".format(stacker, index)
    cmds.connectAttr(node + ".outFunction", layer + ".layerFunction", force=True)
    if component_tags:
        cmds.setAttr(layer + ".layerComponentTags", component_tags, type="string")
    return node, index


def _source(plug):
    src = cmds.listConnections(plug, source=True, destination=False, plugs=True)
    return src[0] if src else None


def set_falloff(stacker, layer_index, falloff_plug, geometry_index=0):
    """Drive a layer's weights from a falloff function, via a falloffEval node.

    The falloff is evaluated on the geometry *entering* the stacker, so falloffs that
    depend on mid-stack geometry are not supported. Returns the falloffEval node.
    """
    in_geo = _source("{}.input[{}].inputGeometry".format(stacker, geometry_index))
    if not in_geo:
        raise RuntimeError("{} has no input geometry at index {}".format(stacker, geometry_index))
    orig_geo = _source("{}.originalGeometry[{}]".format(stacker, geometry_index)) or in_geo

    feval = cmds.createNode("falloffEval")
    cmds.connectAttr(in_geo, feval + ".currentGeometry")
    cmds.connectAttr(orig_geo, feval + ".originalGeometry")
    cmds.connectAttr(falloff_plug, feval + ".weightFunction[0]")
    cmds.connectAttr(
        feval + ".perFunctionWeights[0].perFunctionVertexWeights",
        "{}.stack[{}].layerWeightList[{}].layerWeights".format(
            stacker, layer_index, geometry_index
        ),
        force=True,
    )
    return feval
