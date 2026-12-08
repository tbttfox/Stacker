"""Integration tests. Run with mayapy:

    mayapy tests/test_stacker.py path/to/stacker.mll
"""
import os
import sys
import tempfile

import maya.standalone
maya.standalone.initialize()
import maya.cmds as mc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
mc.loadPlugin(sys.argv[1])
import stacker

def pts(shape):
    n = mc.polyEvaluate(shape, v=True)
    return [tuple(round(c,4) for c in mc.pointPosition('%s.vtx[%d]'%(shape,i), local=True)) for i in range(n)]

def fresh():
    mc.file(new=True, force=True)
    cube = mc.polyCube(sx=2, sy=2, sz=2, n='cube')[0]
    shp = mc.listRelatives(cube, s=True)[0]
    # tag the top row (y=+0.5) before deforming
    top = [i for i,p in enumerate(pts(shp)) if abs(p[1]-0.5)<1e-4]
    mc.setAttr(shp+'.componentTags[0].componentTagName', 'top', type='string')
    comps = ['vtx[%d]'%i for i in top]
    mc.setAttr(shp+'.componentTags[0].componentTagContents', len(comps), *comps, type='componentList')
    base = pts(shp)
    stk = stacker.create(cube)
    return cube, shp, stk, base, top

ok = True
def check(name, cond):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name)

# 1. offset on all points
cube, shp, stk, base, top = fresh()
off, i0 = stacker.add_layer(stk, 'stackerOffset')
mc.setAttr(off+'.offset', 0, 1, 0)
p = pts(shp)
check('offset moves all points +1y', all(abs(a[1]-b[1]-1)<1e-4 for a,b in zip(p, base)))

# 2. layer envelope
mc.setAttr(stk+'.stack[0].layerEnvelope', 0.5)
p = pts(shp)
check('layer envelope 0.5 -> +0.5y', all(abs(a[1]-b[1]-0.5)<1e-4 for a,b in zip(p, base)))
mc.setAttr(stk+'.stack[0].layerEnvelope', 1)

# 3. component tags restrict layer
mc.setAttr(stk+'.stack[0].layerComponentTags', 'top', type='string')
p = pts(shp)
moved = [i for i,(a,b) in enumerate(zip(p,base)) if abs(a[1]-b[1])>1e-4]
check('tags: only top verts moved (%d of %d)' % (len(moved), len(top)), sorted(moved)==sorted(top))

# 4. disable layer, stacker envelope
mc.setAttr(stk+'.stack[0].layerEnabled', 0)
check('disabled layer = no change', pts(shp)==base)
mc.setAttr(stk+'.stack[0].layerEnabled', 1)
mc.setAttr(stk+'.stack[0].layerComponentTags', '', type='string')
mc.setAttr(stk+'.envelope', 0.25)
check('stacker envelope 0.25', all(abs(a[1]-b[1]-0.25)<1e-4 for a,b in zip(pts(shp), base)))
mc.setAttr(stk+'.envelope', 1)

# 5. stack order matters: inflate then offset vs offset only
inf, i1 = stacker.add_layer(stk, 'stackerInflate')
mc.setAttr(inf+'.amount', 0.2)
p = pts(shp)
# corner (-.5,-.5,.5) normal ~ (-1,-1,1)/sqrt3 ; check radial growth
d0 = sum(c*c for c in base[0])**.5
d1 = sum(c*c for c in (p[0][0], p[0][1]-1, p[0][2]))**.5
check('inflate pushes corner outward (%.3f -> %.3f)' % (d0, d1), d1 > d0 + 0.15)

# 6. smooth shrinks the cube
mc.setAttr(stk+'.stack[1].layerEnabled', 0)
mc.setAttr(stk+'.stack[0].layerEnabled', 0)
sm, i2 = stacker.add_layer(stk, 'stackerSmooth')
mc.setAttr(sm+'.iterations', 10)
p = pts(shp)
check('smooth pulls corner in (%.3f -> %.3f)' % (d0, sum(c*c for c in p[0])**.5), sum(c*c for c in p[0])**.5 < d0 - 0.05)

# 7. falloff via falloffEval
cube, shp, stk, base, top = fresh()
off, i0 = stacker.add_layer(stk, 'stackerOffset')
mc.setAttr(off+'.offset', 0, 1, 0)
pf = mc.createNode('primitiveFalloff')
fe = stacker.set_falloff(stk, i0, pf+'.outputWeightFunction')
w = mc.getAttr(fe+'.perFunctionWeights[0].perFunctionVertexWeights')[0]
p = pts(shp)
dy = [a[1]-b[1] for a,b in zip(p, base)]
check('falloff weights applied', all(abs(d - wi) < 1e-3 for d, wi in zip(dy, w)) and len(set(round(x,3) for x in dy))>1)
print('weights', [round(x,3) for x in w][:8], 'dy', [round(x,3) for x in dy][:8])

# 8. animation / dirty propagation through outFunction
mc.setKeyframe(off+'.offsetY', t=1, v=0); mc.setKeyframe(off+'.offsetY', t=10, v=2)
mc.currentTime(10); p10 = pts(shp); mc.currentTime(1); p1 = pts(shp)
check('animated param propagates', p1 == base and p10 != base)

# 9. save/load round trip
f = os.path.join(tempfile.mkdtemp(), 't.ma').replace(os.sep, '/')
mc.currentTime(10); before = pts(shp)
mc.file(rename=f); mc.file(save=True, type='mayaAscii', force=True)
mc.file(f, open=True, force=True); mc.currentTime(10)
check('file round trip', pts('cubeShape') == before)

# 10. parallel evaluation manager gives the same result as DG
mc.currentTime(1)
mc.evaluationManager(mode='off'); mc.currentTime(7); dg = pts('cubeShape')
mc.evaluationManager(mode='parallel'); mc.currentTime(1); mc.currentTime(7); par = pts('cubeShape')
check('parallel EM matches DG', dg == par and dg != before)
# 11. painted per-layer weights via setAttr (no connection)
mc.evaluationManager(mode='off')
mc.file(new=True, force=True)
cube = mc.polyCube(n='c2')[0]; shp = mc.listRelatives(cube, s=True)[0]; base = pts(shp)
stk = stacker.create(cube); off, i0 = stacker.add_layer(stk, 'stackerOffset'); mc.setAttr(off+'.offset', 0, 1, 0)
mc.setAttr(stk+'.stack[0].layerWeightList[0].layerWeights[0]', 0.0)
mc.setAttr(stk+'.stack[0].layerWeightList[0].layerWeights[1]', 0.5)
p = pts(shp); dy = [round(a[1]-b[1],4) for a,b in zip(p, base)]
check('set weights: %s' % dy, dy == [0.0, 0.5] + [1.0]*6)

# ---------------------------------------------------------------- skinning
from maya.api import OpenMaya as om

def build_skin_rig(opm_driver=False):
    """A cylinder skinned by a skinCluster (A), and an identical copy skinned by stackerSkin (B).

    Default: B and the skeleton share the parent 'grp'. With opm_driver, B and the skeleton are
    siblings in the world that both follow 'driver' through offsetParentMatrix (UV pin /
    follicle style). A stays static at the origin either way: skinCluster bakes the mesh's bind
    world matrix (geomMatrix), so a skinned mesh that moves with its skeleton double-transforms.
    A is only a valid reference in world space.
    """
    mc.file(new=True, force=True)
    driver = mc.createNode('transform', n='driver') if opm_driver else None
    parent = None if opm_driver else mc.createNode('transform', n='grp')  # not 'top': a camera
    mc.select(parent) if parent else mc.select(cl=True)
    mc.joint(n='j1', p=(-2, 0, 0)); mc.joint(n='j2', p=(0, 0, 0)); mc.joint(n='j3', p=(2, 0, 0))
    mc.setAttr('j1.jointOrient', 0, 0, 5)
    mc.setAttr('j1.scale', 1.5, 1, 1)          # exercises segment scale compensate on j2
    mc.setAttr('j2.offsetParentMatrix', 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0.1,0,1, type='matrix')
    a = mc.polyCylinder(n='skA', ax=(1, 0, 0), h=4, sy=16, r=0.5)[0]
    b = mc.duplicate(a, n='skB')[0]
    if parent:
        b = mc.parent(b, parent)[0]
    else:
        for node in ('j1', b):
            mc.connectAttr(driver + '.worldMatrix[0]', node + '.offsetParentMatrix')
    skc = mc.skinCluster(['j1', 'j2', 'j3'], a, toSelectedBones=True, n='skc')[0]
    stk = stacker.create(b)
    skin, _ = stacker.skin_from_skincluster(stk, skc)
    return driver or parent, skc, stk, skin, a, b

def pose():
    mc.setAttr('j1.rotate', 10, 20, 30)
    mc.setAttr('j2.rotate', 0, 40, -25)
    mc.setAttr('j3.scale', 1.3, 0.7, 1.1)
    mc.setAttr('j3.translate', 2, 0.2, 0.1)

def max_diff(p, q):
    return max(abs(x - y) for a, b in zip(p, q) for x, y in zip(a, b))

def all_pts(shape, local=True):
    # Full precision, to test that nothing changed at all.
    return [tuple(mc.pointPosition('%s.vtx[%d]' % (shape, i), local=local, world=not local))
            for i in range(mc.polyEvaluate(shape, v=True))]

def dirtied_by(nodes, action):
    """{node: plugs Maya dirtied on it while running action()}. Pull everything first: only
    clean -> dirty transitions are reported."""
    hits = {n: [] for n in nodes}
    cbs = []
    for n in nodes:
        obj = om.MSelectionList().add(n).getDependNode(0)
        cbs.append(om.MNodeMessage.addNodeDirtyPlugCallback(
            obj, lambda o, plug, *a, n=n: hits[n].append(plug.partialName(useLongNames=True))))
    try:
        action()
    finally:
        for cb in cbs:
            om.MMessage.removeCallback(cb)
    return hits

def moves_without_reskinning(label, mover, skc, stk, skin, a, b):
    pose()
    d = max_diff(all_pts(a), all_pts(b))
    check('%s: posed stackerSkin matches skinCluster (%.2g)' % (label, d),
          d < 1e-5 and max_diff(pts(b), base_b) > 0.1)

    mc.setAttr(mover + '.translate', 1e4, -3e3, 7e3)   # far from the origin
    mc.setAttr(mover + '.rotate', 15, -70, 33)
    mc.setAttr(mover + '.scale', 2, 2, 2)
    d = max_diff(all_pts(a, False), all_pts(b, False))
    check('%s: far away, matches skinCluster in world space (%.2g)' % (label, d), d < 1e-2)
    before = all_pts(b)
    all_pts(a)  # pull both, so every plug is clean

    def move():
        mc.setAttr(mover + '.translate', -5e3, 2e3, 1e4)
        mc.setAttr(mover + '.rotate', 0, 120, -40)
        mc.setAttr(mover + '.scale', 0.5, 0.5, 0.5)
    hits = dirtied_by([stk, skin, skc], move)
    check('%s: moving %s dirties nothing on stacker or stackerSkin %s'
          % (label, mover, hits[stk] + hits[skin]), not hits[stk] and not hits[skin])
    check('%s: ...but does dirty the skinCluster %s' % (label, hits[skc][:4]), hits[skc])
    check('%s: local points bit-identical after the move' % label, all_pts(b) == before)
    d = max_diff(all_pts(a, False), all_pts(b, False))
    check('%s: still matches skinCluster in world space (%.2g)' % (label, d), d < 1e-2)

# 12. common parent
mover, skc, stk, skin, a, b = build_skin_rig()
base_b = pts(b)
check('skin at bind pose = rest', max_diff(pts(b), base_b) < 1e-5)
check('stackerSkin reads the orig shape locally',
      mc.listConnections(stk + '.input[0].inputGeometry', p=True)[0].endswith('.outMesh'))
moves_without_reskinning('common parent', mover, skc, stk, skin, a, b)

# 12b. control: with the default worldMesh input, the same move does dirty the stacker
orig = mc.listConnections(stk + '.input[0].inputGeometry', s=True, shapes=True)[0]
mc.connectAttr(orig + '.worldMesh[0]', stk + '.input[0].inputGeometry', force=True)
all_pts(b)
hits = dirtied_by([stk], lambda: mc.setAttr('grp.tx', 123))
check('control: worldMesh input dirties the stacker %s' % hits[stk], hits[stk])
mc.connectAttr(orig + '.outMesh', stk + '.input[0].inputGeometry', force=True)

# 13. weights edits reach the function (cached weights rebuild)
for j in range(3):
    mc.setAttr(skin + '.weightList[0].weights[%d]' % j, 0.0)
check('zeroed weights leave a point unskinned', max_diff([pts(b)[0]], [base_b[0]]) < 1e-5)

# 14. file round trip keeps weights and bind
expect = pts(b)
f = os.path.join(tempfile.mkdtemp(), 'skin.ma').replace(os.sep, '/')
mc.file(rename=f); mc.file(save=True, type='mayaAscii', force=True)
mc.file(f, open=True, force=True)
check('skin file round trip', max_diff(pts('skB'), expect) < 1e-5)

# 15. shared offsetParentMatrix driver, no common parent: compare in world space
mover, skc, stk, skin, a, b = build_skin_rig(opm_driver=True)
base_b = pts(b)
check('shared driver OPM left out of the skin',
      not mc.listConnections(skin + '.hierarchy[0].offsetParentMatrix'))
moves_without_reskinning('shared OPM driver', mover, skc, stk, skin, a, b)

# 16. parallel evaluation agrees with DG while things animate
mc.setKeyframe('driver.translateX', t=1, v=0); mc.setKeyframe('driver.translateX', t=10, v=500)
mc.setKeyframe('j2.rotateZ', t=1, v=0); mc.setKeyframe('j2.rotateZ', t=10, v=60)
mc.evaluationManager(mode='off'); mc.currentTime(6); dg = all_pts(b, False)
mc.evaluationManager(mode='parallel'); mc.currentTime(1); mc.currentTime(6); par = all_pts(b, False)
mc.evaluationManager(mode='off')
d = max_diff(par, all_pts(a, False))
check('skin: parallel EM matches DG and skinCluster (%.2g)' % d, max_diff(dg, par) < 1e-9 and d < 1e-2)

print('ALL OK' if ok else 'SOME FAILED')
sys.exit(0 if ok else 1)
