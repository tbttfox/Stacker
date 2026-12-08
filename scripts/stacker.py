"""Helpers for building stacker deformer stacks.

    import stacker
    stk = stacker.create('pCube1')
    smooth = stacker.add_layer(stk, 'stackerSmooth')
    stacker.set_falloff(stk, 0, 'primitiveFalloff1.outputWeightFunction')
    skin, idx = stacker.skin_from_skincluster(stk, 'skinCluster1')
"""
import re

from maya import cmds
from maya.api import OpenMaya as om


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


# ----------------------------------------------------------------------------------------
# Skinning
#
# stackerSkin composes every influence matrix from local (.matrix * .offsetParentMatrix)
# matrices, up to a "skin space": by default the closest common ancestor of the mesh and the
# influences. The parent links are plain ints set here once, so nothing above the skin space is
# connected, and moving it can't dirty or change the skin.
# ----------------------------------------------------------------------------------------


def _long(node):
    return cmds.ls(node, long=True)[0]


def _path(node):
    """DAG path components of a node, root first."""
    return [p for p in _long(node).split("|") if p]


def _skin_space(nodes):
    """Long name of the closest common strict ancestor of `nodes`, or None for the world."""
    parents = [_path(n)[:-1] for n in nodes]
    common = []
    for parts in zip(*parents):
        if any(p != parts[0] for p in parts):
            break
        common.append(parts[0])
    return "|" + "|".join(common) if common else None


def _matrix(plug):
    return om.MMatrix(cmds.getAttr(plug))


def _set_matrix(plug, m):
    cmds.setAttr(plug, *list(m), type="matrix")


def deformed_transform(stacker, geometry_index=0):
    shape = cmds.deformer(stacker, query=True, geometry=True)[geometry_index]
    return _long(cmds.listRelatives(shape, parent=True, fullPath=True)[0])


def use_local_input(stacker, geometry_index=0):
    """Feed the deformer chain the original shape's local geometry, not its world geometry.

    cmds.deformer connects ``origShape.worldMesh``, which depends on the transform, so moving
    the mesh dirties every deformer on it. Walks up the chain and swaps it for ``outMesh``
    (``local`` for NURBS). Returns the plug now feeding the chain, or None if nothing changed.
    """
    dst = "{}.input[{}].inputGeometry".format(stacker, geometry_index)
    for _ in range(1000):
        src = _source(dst)
        if not src:
            return None
        node, attr = src.split(".", 1)
        local = {"worldMesh": "outMesh", "worldSpace": "local"}.get(re.sub(r"\[.*", "", attr))
        if local:
            cmds.connectAttr("{}.{}".format(node, local), dst, force=True)
            return "{}.{}".format(node, local)
        m = re.match(r"outputGeometry\[(\d+)\]$", attr)
        if m and cmds.attributeQuery("input", node=node, exists=True):
            dst = "{}.input[{}].inputGeometry".format(node, m.group(1))  # deformer
        elif cmds.attributeQuery("inputGeometry", node=node, exists=True):
            dst = node + ".inputGeometry"  # groupParts and friends
        else:
            return None
    return None


def add_skin(stacker, influences, space=None, geometry_index=0, local_input=True, **kwargs):
    """Add a stackerSkin layer driven by `influences` (any transforms or joints).

    Influence k gets hierarchy index k, which is what ``weightList[v].weights[k]`` refers to.
    `space` defaults to the closest common ancestor of the mesh and the influences. The skin
    is bound to the current pose (see rebind_skin). Extra kwargs go to add_layer.

    If every top-level entry (child of the skin space) has its offsetParentMatrix driven by
    the same plug, that shared transform is left out: it cancels exactly, so a head and its
    skeleton that follow the same driver through offsetParentMatrix never re-skin.

    Returns (skin_node, layer_index).
    """
    mesh = deformed_transform(stacker, geometry_index)
    influences = [_long(i) for i in influences]
    if space is None:
        space = _skin_space(influences + [mesh])
    else:
        space = _long(space)
    prefix = (space or "") + "|"

    # Influences first, then the ancestors (and the mesh) needed to reach the skin space.
    entries = []
    index = {}

    def add(node):
        if node in index:
            return
        if not node.startswith(prefix):
            raise RuntimeError("{} is not below the skin space {}".format(node, space))
        index[node] = len(entries)
        entries.append(node)

    for node in influences:
        add(node)
    for node in influences + [mesh]:
        while node and node != space:
            add(node)
            node = node.rsplit("|", 1)[0]

    def parent_of(node):
        p = node.rsplit("|", 1)[0]
        return index.get(p, -1) if p and p != space else -1

    top = [n for n in entries if parent_of(n) == -1]
    shared_opm = {_source(n + ".offsetParentMatrix") for n in top}
    skip_opm = len(shared_opm) == 1 and None not in shared_opm

    skin, layer = add_layer(stacker, "stackerSkin", **kwargs)
    for i, node in enumerate(entries):
        h = "{}.hierarchy[{}]".format(skin, i)
        cmds.connectAttr(node + ".matrix", h + ".localMatrix")
        if not (skip_opm and parent_of(node) == -1):
            cmds.connectAttr(node + ".offsetParentMatrix", h + ".offsetParentMatrix")
        cmds.setAttr(h + ".parentIndex", parent_of(node))
    cmds.setAttr(skin + ".geomIndex", index[mesh])
    rebind_skin(skin)
    if local_input:
        use_local_input(stacker, geometry_index)
    return skin, layer


def _relative_matrices(skin):
    """Every hierarchy entry relative to the skin space, composed like the node does."""
    local, parent = {}, {}
    for i in cmds.getAttr(skin + ".hierarchy", multiIndices=True) or []:
        h = "{}.hierarchy[{}]".format(skin, i)
        local[i] = _matrix(h + ".localMatrix") * _matrix(h + ".offsetParentMatrix")
        parent[i] = cmds.getAttr(h + ".parentIndex")
    rel = {}

    def get(i, depth=0):
        if i not in local or depth > len(local):
            return om.MMatrix()
        if i not in rel:
            rel[i] = local[i] * get(parent[i], depth + 1)
        return rel[i]

    for i in local:
        get(i)
    return rel


def rebind_skin(skin):
    """Make the current pose the bind pose, from the same local matrices the node reads."""
    rel = _relative_matrices(skin)
    gi = cmds.getAttr(skin + ".geomIndex")
    mesh = rel.get(gi, om.MMatrix())
    for i, m in rel.items():
        _set_matrix("{}.hierarchy[{}].bindPreMatrix".format(skin, i), mesh * m.inverse())


def set_skin_weights(skin, weights):
    """Set weights from {vertex: {influence_index: weight}}. Replaces the existing weights."""
    node = om.MSelectionList().add(skin).getDependNode(0)
    wl = om.MFnDependencyNode(node).findPlug("weightList", False)
    mod = om.MDGModifier()
    for v in cmds.getAttr(skin + ".weightList", multiIndices=True) or []:
        cmds.removeMultiInstance("{}.weightList[{}]".format(skin, v), b=True)
    for v, row in weights.items():
        w = wl.elementByLogicalIndex(v).child(0)
        for j, value in row.items():
            if value:
                mod.newPlugValueFloat(w.elementByLogicalIndex(j), value)
    mod.doIt()


def skin_from_skincluster(stacker, skin_cluster, space=None, geometry_index=0, **kwargs):
    """Add a stackerSkin with the influences, weights and bind pose of a skinCluster.

    The skinCluster isn't changed. Returns (skin_node, layer_index).
    """
    sc = skin_cluster
    logical = cmds.getAttr(sc + ".matrix", multiIndices=True) or []
    sources = {m: _source("{}.matrix[{}]".format(sc, m)) for m in logical}
    order = [m for m in logical if sources[m]]
    influences = [sources[m].split(".")[0] for m in order]
    to_index = {m: k for k, m in enumerate(order)}

    skin, layer = add_skin(stacker, influences, space, geometry_index, **kwargs)

    # Bind: meshAtBind * inverse(influenceAtBind). The skin space cancels out of this product,
    # so the skinCluster's world-space bind matrices can be used directly.
    geom = _matrix(sc + ".geomMatrix")
    for m in order:
        _set_matrix(
            "{}.hierarchy[{}].bindPreMatrix".format(skin, to_index[m]),
            geom * _matrix("{}.bindPreMatrix[{}]".format(sc, m)),
        )

    weights = {}
    wl = om.MFnDependencyNode(om.MSelectionList().add(sc).getDependNode(0)).findPlug(
        "weightList", False
    )
    for k in range(wl.evaluateNumElements()):
        row = wl.elementByPhysicalIndex(k)
        w = row.child(0)
        values = {}
        for n in range(w.evaluateNumElements()):
            e = w.elementByPhysicalIndex(n)
            if e.logicalIndex() in to_index and e.asFloat():
                values[to_index[e.logicalIndex()]] = e.asFloat()
        weights[row.logicalIndex()] = values
    set_skin_weights(skin, weights)
    return skin, layer
