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
print('ALL OK' if ok else 'SOME FAILED')
sys.exit(0 if ok else 1)
