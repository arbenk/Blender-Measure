import bpy, sys, os, math
sys.path.insert(0,os.path.abspath('dist/part_measure.zip'))
import __init__ as m
from mathutils import Vector as V
m.register()
c=bpy.context
o=c.object
o.scale=(3,2,1)
o.rotation_euler.z=math.pi/2
c.view_layer.update()
g=m.geometry(c,o,True)
def check(local,values):
    assert all(abs(d[2]-v)<1e-5 for d,v in zip(m.dimensions(g,local),values,strict=True))
check(True,[6,4,2])
check(False,[4,6,2])
assert abs(m.span(g,V((1,1,0)))[2]-10/math.sqrt(2))<1e-5
def wall():
    return m.probe(g,V((.12,.23,10)),V((0,0,-1)),True)[2]
assert abs(wall()-2)<1e-5
o.scale=(1,1,1)
c.view_layer.update()
assert not m.cache
mod=o.modifiers.new('shell','SOLIDIFY')
mod.thickness=.1
mod.use_even_offset=True
c.view_layer.update()
g=m.geometry(c,o,True)
assert abs(wall()-.1)<1e-5,wall()
m.unregister()
print('PASS')
