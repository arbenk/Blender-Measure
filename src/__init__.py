import bpy
import bpy.utils.previews
import blf
import gpu
from bpy.app.handlers import persistent
from bpy_extras import view3d_utils as view
from gpu_extras.batch import batch_for_shader
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

cache = {}
handle = None
colors = [(1,.38,.32,1),(.45,1,.46,1),(.35,.75,1,1)]
gold = (1,.82,.24,1)


@persistent
def reset(*args):
    guide.clear()
    cache.clear()


@persistent
def invalidate(scene, graph):
    if cache and any(u.id.original.as_pointer() in cache.get('ids',set()) and
                     (u.is_updated_geometry or u.is_updated_transform)
                     for u in graph.updates):
        reset()


def selected_meshes(c):
    if c.mode != 'OBJECT':
        return []
    objs = [o for o in c.selected_objects if o.type=='MESH' and o.visible_get(viewport=c.space_data)]
    objs.sort(key=lambda o:(o!=c.active_object,o.name))
    key = tuple(o.as_pointer() for o in objs)
    if cache.get('selection') != key:
        reset()
        if key:
            cache['selection'] = key
    return objs


def active(c):
    objs = selected_meshes(c)
    return objs[0] if objs else None


def geometry(c, o, tree=False):
    key = (o.as_pointer(), c.scene.as_pointer(), c.view_layer.as_pointer())
    part = cache.setdefault(key,{})
    if not part:
        cache.setdefault('ids',set()).update((key[0],o.data.as_pointer()))
        obj = o.evaluated_get(c.evaluated_depsgraph_get())
        mesh = obj.data
        v = np.empty((len(mesh.vertices), 3), dtype=np.float32)
        mesh.vertices.foreach_get('co', v.ravel())
        m = obj.matrix_world
        basis = np.array(m.to_3x3())
        world = v @ basis.T + np.array(m.translation)
        part.update(key=key, ids={key[0], o.data.as_pointer()}, v=world,
                     basis=basis, origin=np.array(m.translation))
    if tree and 'tree' not in part:
        mesh = o.evaluated_get(c.evaluated_depsgraph_get()).data
        mesh.calc_loop_triangles()
        faces = [tuple(t.vertices) for t in mesh.loop_triangles]
        part['tri'] = np.asarray(faces,dtype=np.int32).reshape(-1,3)
        part['anchors'] = np.fromiter((t[0] for t in faces),dtype=np.int32)
        part['tree'] = BVHTree.FromPolygons(part['v'].tolist(), faces, all_triangles=True)
    return part


def combined(c,objs,tree=False):
    if len(objs)==1:
        return geometry(c,objs[0],tree)
    group = cache.setdefault('group',{})
    if not group:
        parts = [geometry(c,o) for o in objs]
        group.update(v=np.concatenate([part['v'] for part in parts]),
                     basis=parts[0]['basis'],origin=parts[0]['origin'])
    if tree and 'tree' not in group:
        faces = []
        offset = 0
        deps = c.evaluated_depsgraph_get()
        for o in objs:
            mesh = o.evaluated_get(deps).data
            mesh.calc_loop_triangles()
            faces.extend(tuple(i+offset for i in t.vertices) for t in mesh.loop_triangles)
            offset += len(mesh.vertices)
        group['anchors'] = np.fromiter((t[0] for t in faces),dtype=np.int32)
        group['tree'] = BVHTree.FromPolygons(group['v'].tolist(),faces,all_triangles=True)
    return group


def wall_hit(c,objs,origin,direction):
    nearest = float('inf')
    owner = None
    for o in objs:
        g = geometry(c,o,True)
        distance = g['tree'].ray_cast(origin,direction)[3]
        if distance is not None and distance < nearest:
            nearest,owner = distance,g
    if owner is not None:
        return probe(owner,origin,direction,True)


def surface_patch(g,seed,cos_limit):
    # Connect triangles across shared edges. Keep sharp transitions as boundaries.
    f = g['tri']
    if 'adj' not in g:
        a,b,d = g['v'][f].astype(np.float64).transpose(1,0,2)
        n = np.cross(b-a,d-a)
        n /= np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-20)
        edges = np.stack((f,np.roll(f,-1,axis=1)),axis=2).reshape(-1,2)
        codes = edges.min(1).astype(np.int64)*len(g['v'])+edges.max(1)
        order = codes.argsort()
        links = np.flatnonzero(np.diff(codes[order])==0)
        adj = np.full(len(order),-1,dtype=np.int32)
        u,v = order[links],order[links+1]
        adj[u],adj[v] = v//3,u//3
        g.update(adj=adj.reshape(-1,3),normals=n)
    n,adj = g['normals'],g['adj']
    seen = np.zeros(len(f),bool)
    seen[seed] = True
    front = np.array([seed])
    while len(front):
        near = adj[front]
        ok = (near>=0) & ~seen[near]
        if not ok.any():
            break
        dot = (n[front,None,:]*n[near]).sum(2)
        front = np.unique(near[ok & (dot>cos_limit)])
        seen[front] = True
    return seen


def circle_fit(points,axis):
    origin = points.mean(0)
    basis = np.linalg.svd(axis.reshape(1,3))[2][1:].T
    xy = (points-origin) @ basis
    scale = np.linalg.norm(xy,axis=1).max()
    if scale<1e-10:
        return
    xy /= scale
    x,y = xy.T
    sol,_,rank,_ = np.linalg.lstsq(np.column_stack((2*x,2*y,np.ones(len(x)))),
                                  x*x+y*y,rcond=None)
    if rank<3:
        return
    radial = xy-sol[:2]
    radii = np.linalg.norm(radial,axis=1)
    angles = np.sort(np.arctan2(radial[:,1],radial[:,0]))
    if np.diff(np.r_[angles,angles[0]+2*np.pi]).max()>np.radians(46):
        return
    if np.ptp(radii) > .002*radii.mean():
        return
    return origin+basis@sol[:2]*scale,radii.mean()*scale


def fit_cylinder(g,seed):
    seen = surface_patch(g,seed,.76)
    normals = g['normals'][seen]
    if len(normals)<8:
        return
    vals,vecs = np.linalg.eigh(normals.T@normals)
    axis = vecs[:,0]
    if vals[1]<.1 or np.max(abs(normals@axis))>.015:
        return
    # Ignore extra vertices where Boolean cuts subdivide a planar facet.
    ids = np.flatnonzero(seen)
    adj = g['adj'][ids]
    dot = (normals[:,None,:]*g['normals'][adj]).sum(2)
    rows,cols = np.where((adj>=0) & seen[adj] & (dot<.99999999))
    if not len(rows):
        return
    points = g['v'][np.unique(g['tri'][ids[rows],cols])]
    fit = circle_fit(points,axis)
    if fit is None:
        return
    center,radius = fit
    return seen,center,radius,axis


def diameter(g,seed,point):
    cached = g.get('cylinder')
    if cached is None or not cached[0][seed]:
        cached = fit_cylinder(g,seed)
        if not cached:
            return
        g['cylinder'] = cached
    _,base,radius,axis = cached
    center = base.copy()
    center += axis*((np.array(point)-center)@axis)
    radial = np.array(point)-center
    if np.linalg.norm(radial)<1e-10:
        return
    radial *= radius/np.linalg.norm(radial)
    return (Vector(center-radial),Vector(center+radial),float(radius*2),'直径 Ø',gold),Vector(center),Vector(axis)


def chamfer(g,seed,point):
    seen = surface_patch(g,seed,.9999999)
    n,adj = g['normals'],g['adj']
    side = []
    for i in np.flatnonzero(seen):
        for j,k in enumerate(adj[i]):
            if k<0 or seen[k] or not .05 < n[i]@n[k] < .997:
                continue
            a,b = g['v'][g['tri'][i,[j,(j+1)%3]]]
            length = np.linalg.norm(b-a)
            if length>1e-9:
                side.append((a,b,(b-a)/length,n[k]))
    if len(side)>100:
        return
    for i,(a,b,u,na) in enumerate(side):
        for d,e,v,nb in side[i+1:]:
            if abs(na@nb)>.01 or abs(u@v)<.99999:
                continue
            lo = max(min(a@u,b@u),min(d@u,e@u))
            hi = min(max(a@u,b@u),max(d@u,e@u))
            if hi<=lo:
                continue
            t = np.clip(np.array(point)@u,lo,hi)
            p,q = a+u*(t-a@u),d+u*(t-d@u)
            da,db = abs((q-p)@na),abs((q-p)@nb)
            # For a revolved chamfer the facet chord is shorter than the radius.
            if abs(np.linalg.norm(a-b)-np.linalg.norm(d-e))>1e-6:
                ring = surface_patch(g,seed,.965)
                normals = n[ring]
                if len(normals)>10:
                    axes = np.linalg.eigh(np.cov(normals.T))[1]
                    axis = axes[:,0]
                    pts = g['v'][np.unique(g['tri'][ring])]
                    levels = pts@axis
                    height = np.ptp(levels)
                    if height>1e-8:
                        fits = [circle_fit(pts[abs(levels-z)<height*.001],axis)
                                for z in (levels.min(),levels.max())]
                        if all(fits):
                            da,db = height,abs(fits[0][1]-fits[1][1])
            if min(da,db)<1e-8:
                continue
            return Vector(p),Vector(q),float(np.hypot(da,db)),'倒角斜宽',gold,sorted((float(da),float(db)))


def fillet(g,seed,point):
    """Trace parallel ruling edges across tangent facets, then fit the cross section."""
    patch = surface_patch(g,seed,.999999995)
    f,n,adj = g['tri'],g['normals'],g['adj']
    vertices = g['v'].astype(np.float64,copy=False)
    hit = np.asarray(point)
    def edges(ids):
        for face in ids:
            for j,other in enumerate(adj[face]):
                if other<0 or other in ids:
                    continue
                a,b = vertices[f[face,[j,(j+1)%3]]]
                length = np.linalg.norm(b-a)
                if length>1e-10:
                    yield other,a,b,(b-a)/length

    def follow(start,axis,visited):
        out = []
        other,a,b,u = start
        for _ in range(512):
            out.append((a,b) if u@axis>0 else (b,a))
            if other in visited:
                return []
            group = {other}
            todo = [other]
            while todo and len(group)<256:
                for k in adj[todo.pop()]:
                    if k>=0 and k not in group and n[k]@n[other]>.999999995:
                        group.add(k)
                        todo.append(k)
            visited.update(group)
            choices = [e for e in edges(group) if e[0] not in visited and
                       abs(e[3]@axis)>.999995 and n[e[0]]@n[other]>.45]
            if not choices:
                break
            other,a,b,u = max(choices,key=lambda e:np.linalg.norm(e[1]-e[2]))
        return out

    ids = set(np.flatnonzero(patch))
    if len(ids)>256:
        return
    boundary = list(edges(ids))
    fits = []
    for j,left in enumerate(boundary):
        axis = left[3]
        for right in boundary[j+1:]:
            if abs(right[3]@axis)<.999995:
                continue
            visited = ids.copy()
            before = follow(left,axis,visited)
            after = follow(right,axis,ids.copy())
            if not before or not after:
                continue
            strip = np.array(before[::-1]+after)
            k = len(before)-1
            # A constant-width strip is cylindrical. On a revolved lip the
            # chord midpoints lie inside the true profile, so use one rail.
            mid = strip.mean(1)
            mid += ((hit-mid)@axis)[:,None]*axis
            widths = np.linalg.norm(strip[:,1]-strip[:,0],axis=1)
            profiles = [mid]
            if np.ptp(widths)>widths.mean()*.0001:
                profiles.insert(0,strip[:,0])
            for profile in profiles:
                steps = np.diff(profile,axis=0)
                lengths = np.linalg.norm(steps,axis=1)
                tangents = steps/np.maximum(lengths[:,None],1e-15)
                angles = np.arccos(np.clip((tangents[1:]*tangents[:-1]).sum(1),-1,1))
                radii = (lengths[1:]+lengths[:-1])/(4*np.maximum(np.sin(angles/2),1e-10))
                def consistent(i,ref):
                    return .0005<angles[i]<1.2 and abs(radii[i]-ref)<.08*ref
                for pivot in (k-1,k):
                    if not 0<=pivot<len(radii):
                        continue
                    ref = radii[pivot]
                    if not consistent(pivot,ref):
                        continue
                    lo = hi = pivot
                    while lo>0 and consistent(lo-1,ref):
                        lo-=1
                    while hi+1<len(radii) and consistent(hi+1,ref):
                        hi+=1
                    if hi<=lo or not .15<angles[lo:hi+1].sum()<3.25:
                        continue
                    pts = profile[lo:hi+3]
                    center = pts.mean(0)
                    _,_,basis = np.linalg.svd(pts-center,full_matrices=False)
                    if np.max(abs((pts-center)@basis[2]))>ref*.001:
                        continue
                    x,y = ((pts-center)@basis[:2].T).T
                    sol = np.linalg.lstsq(np.column_stack((2*x,2*y,np.ones(len(x)))),
                                          x*x+y*y,rcond=None)[0]
                    center += sol[:2]@basis[:2]
                    distances = np.linalg.norm(pts-center,axis=1)
                    radius = distances.mean()
                    if np.ptp(distances)>radius*.001 or abs(radius-ref)>.08*ref:
                        continue
                    if profile is not mid:
                        # Only use a side rail if its plane describes a meridian.
                        if abs(basis[2]@axis)<.95:
                            continue
                        center += axis*((hit-center)@axis)
                    direction = hit-center
                    direction -= axis*(direction@axis)
                    if np.linalg.norm(direction)<1e-9:
                        continue
                    end = center+radius*direction/np.linalg.norm(direction)
                    fits.append((len(pts),Vector(center),Vector(end),float(radius),Vector(axis)))
                if fits:
                    break
    if fits:
        _,a,b,r,normal = max(fits,key=lambda t:t[0])
        return a,b,r,'圆角 R',gold,normal


def feature_hit(c,objs,origin,direction,mode):
    best = float('inf')
    found = None
    for obj in objs:
        g = geometry(c,obj,True)
        p,_,idx,dist = g['tree'].ray_cast(origin,direction)
        if dist is not None and dist<best:
            best,found = dist,(g,idx,p,obj.name)
    if found:
        g,idx,p,name = found
        if mode=='W':
            result = probe(g,origin,direction,True)
        else:
            result = {'B':chamfer,'F':fillet}.get(mode,diameter)(g,idx,p)
        if result:
            return result,name


def dimensions(g, local):
    if local in g:
        return g[local]
    v = g['v']
    if not len(v):
        return []
    if local:
        b = g['basis']
        a = b / np.maximum(np.linalg.norm(b, axis=0), 1e-20)
        if np.allclose(a.T @ a, np.eye(3), atol=1e-5):
            v = (v - g['origin']) @ a
        else:
            return []
    else:
        a = np.eye(3)
    lo, hi = v.min(0), v.max(0)
    start = a @ lo + (g['origin'] if local else 0)
    g[local] = [(Vector(start), Vector(start + a[:,i]*(hi[i]-lo[i])),
                 float(hi[i]-lo[i]), 'XYZ'[i], colors[i]) for i in range(3)]
    return g[local]


def span(g, axis):
    v = g['v']
    d = v @ np.array(axis.normalized())
    p, q = Vector(v[d.argmin()]), Vector(v[d.argmax()])
    length = float(d.max()-d.min())
    return p, p + axis.normalized()*length, length, '跨度', gold, q


def probe(g, origin, direction, wall):
    tree = g['tree']
    p, n, index, _ = tree.ray_cast(origin, direction)
    if p is None:
        return
    if n.dot(direction) > 0:
        n.negate()
    # Correct cancellation in hits from distant orthographic ray origins.
    anchor = Vector(g['v'][g['anchors'][index]])
    p -= n * (p-anchor).dot(n)
    if not wall:
        return p
    eps = max(1e-9, max(map(abs,p))*3e-7, (p-anchor).length*3e-7)
    q, normal, face, _ = tree.ray_cast(p - n*eps, -n)
    if q is not None and index != face and normal.dot(n) < 0:
        return p, q, (q-p).length, '壁厚', gold


units = {'mm':1,'cm':10,'m':1000,'µm':.001,'in':25.4,'ft':304.8}


def fmt(c, length):
    scene = c.scene
    u = scene.unit_settings
    scale = scene.pm_mm if u.system=='NONE' else 1000*u.scale_length
    unit = scene.pm_unit
    value = length*scale/units[unit]
    return f'{value:.{scene.pm_digits}f} {unit}'


guide = {}


def nearby_vertex(g, r, rv, xy, radius):
    # Sort projected vertices once per view, then search a narrow screen strip.
    mat = np.array(rv.perspective_matrix)
    key = (r.width, r.height, mat.tobytes())
    if g.get('view_key') != key:
        clip = g['v'] @ mat[:,:3].T + mat[:,3]
        valid = np.flatnonzero((clip[:,3]>0) & (abs(clip[:,2])<=clip[:,3]))
        screen = (clip[valid,:2]/clip[valid,3,None]+1)*[r.width/2,r.height/2]
        order = screen[:,0].argsort()
        g.update(view_key=key, pixels=screen[order], indices=valid[order])
    pixels = g['pixels']
    lo,hi = np.searchsorted(pixels[:,0],[xy.x-radius,xy.x+radius])
    delta = pixels[lo:hi]-np.array(xy)
    dist = np.einsum('ij,ij->i',delta,delta)
    candidates = np.flatnonzero(dist<=radius**2)
    for i in candidates[dist[candidates].argsort()[:32]]:
        p = Vector(g['v'][g['indices'][lo+i]])
        pixel = Vector(pixels[lo+i])
        direction = view.region_2d_to_vector_3d(r,rv,pixel)
        # Start near the part to limit rounding errors in orthographic views.
        depth = (p-rv.view_matrix.inverted().translation).length if rv.is_perspective else g['depth']
        tolerance = max(1e-7,depth*2e-6)
        if depth>tolerance and g['tree'].ray_cast(p-direction*depth,direction,depth-tolerance)[0] is None:
            return p


def feature_edges(c,obj,g):
    if 'features' in g:
        return g['features']
    mesh = obj.evaluated_get(c.evaluated_depsgraph_get()).data
    def array(seq,attr,width=1,dtype=np.int32):
        data = np.empty(len(seq)*width,dtype=dtype)
        seq.foreach_get(attr,data)
        return data.reshape(-1,width) if width>1 else data
    edges = array(mesh.edges,'vertices',2)
    idx = array(mesh.loops,'edge_index')
    counts = np.bincount(idx,minlength=len(edges))
    keep = counts==1
    shared = np.flatnonzero(counts==2)
    if len(shared):
        normals = array(mesh.polygons,'normal',3,np.float32) @ np.linalg.pinv(g['basis'])
        normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-15)
        faces = np.repeat(np.arange(len(normals)),array(mesh.polygons,'loop_total'))[idx.argsort()]
        end = counts.cumsum()[shared]
        dot = (normals[faces[end-1]]*normals[faces[end-2]]).sum(1)
        keep[shared] = dot < np.cos(np.radians(30))
    g['features'] = g['v'][edges[keep]]
    return g['features']


def box_edges(g,local):
    dims = dimensions(g,local)
    if not dims:
        return []
    origin = dims[0][0]
    axes = [q-p for p,q,*_ in dims]
    result = []
    for i,d in enumerate(axes):
        for j in (0,1):
            for k in (0,1):
                a = origin+axes[(i+1)%3]*j+axes[(i+2)%3]*k
                result.append((tuple(a),tuple(a+d)))
    return result


def nearby_edge(c,g,r,rv,xy,radius,rim=False):
    s = c.window_manager
    projection = (r.width,r.height,np.array(rv.perspective_matrix).tobytes())
    key = (projection,rim or s.pm_edge,not rim and s.pm_bounds,s.pm_local)
    if g.get('edge_key')!=key:
        features,boxes = [],[]
        for obj in selected_meshes(c):
            part = geometry(c,obj)
            if rim or s.pm_edge:
                features.append(feature_edges(c,obj,part))
            if not rim and s.pm_bounds:
                boxes.extend(box_edges(part,s.pm_local))
        real = np.concatenate(features) if features else np.empty((0,2,3))
        seg = np.concatenate((real,np.asarray(boxes).reshape(-1,2,3)))
        mat = np.array(rv.perspective_matrix)
        clip = seg @ mat[:,:3].T + mat[:,3]
        valid = (clip[:,:,3]>1e-8).all(1)
        box = (np.arange(len(seg))>=len(real))[valid]
        clip = clip[valid]
        w = clip[:,:,3]
        pixels = (clip[:,:,:2]/w[:,:,None]+1)*[r.width/2,r.height/2]
        g['projected'] = seg[valid],box,w,pixels[:,0],pixels[:,1]-pixels[:,0]
        g['edge_key'] = key
    seg,box,w,a,d = g['projected']
    t = np.clip(((np.array(xy)-a)*d).sum(1)/np.maximum((d*d).sum(1),1e-12),0,1)
    dist = np.linalg.norm(a+d*t[:,None]-np.array(xy),axis=1)
    ids = np.flatnonzero(dist<=radius)
    for i in ids[np.argsort(dist[ids]+box[ids]*.25)]:
        u = t[i]*w[i,0]/((1-t[i])*w[i,1]+t[i]*w[i,0])
        p = Vector(seg[i,0]*(1-u)+seg[i,1]*u)
        if not box[i]:
            ray = view.region_2d_to_vector_3d(r,rv,Vector(a[i]+d[i]*t[i]))
            depth = (p-rv.view_matrix.inverted().translation).length if rv.is_perspective else g['depth']
            if g['tree'].ray_cast(p-ray*depth,ray,depth*.999997)[0] is not None:
                continue
        if rim:
            return p
        guide['segment'] = tuple(Vector(v) for v in seg[i])
        return (p,'包围框',(.87,.52,1,1)) if box[i] else (p,'转角边',(.2,.85,1,1))


def fillet_at_rim(c,objs,r,rv,xy,mode="F"):
    # In plan view the curved side wall can project to a single pixel.
    group = combined(c,objs,True)
    if not len(group['v']):
        return
    if 'depth' not in group:
        group['depth'] = max(1e-6,float(np.linalg.norm(np.ptp(group['v'],axis=0)))*1.1)
    point = nearby_edge(c,group,r,rv,xy,12*c.preferences.system.ui_scale,rim=True)
    if point is None:
        return
    eps = max(1e-8,group['depth']*2e-7,max(map(abs,point))*4e-7)
    candidates = []
    for obj in objs:
        g = geometry(c,obj,True)
        for p,normal,idx,dist in g['tree'].find_nearest_range(point,eps):
            candidates.append((dist,idx,g,p,obj.name))
    for _,idx,g,p,name in sorted(candidates,key=lambda entry:entry[0]):
        result = (fillet if mode=="F" else diameter)(g,idx,p)
        if result:
            return result,name


class PM_Record(bpy.types.PropertyGroup):
    start: bpy.props.FloatVectorProperty(size=3)
    end: bpy.props.FloatVectorProperty(size=3)
    length: bpy.props.FloatProperty()
    label: bpy.props.StringProperty()
    owner: bpy.props.StringProperty()
    legs: bpy.props.FloatVectorProperty(size=2)
    section_normal: bpy.props.FloatVectorProperty(size=3)


def measurement_text(c,rec):
    return format_measure(c,rec.label,rec.length,rec.legs)


def format_measure(c,label,length,offsets):
    if label=='倒角斜宽':
        a,b = offsets
        legs = 'C '+fmt(c,a) if abs(a-b)<max(a,b)*.001 else fmt(c,a)+' × '+fmt(c,b)
        return legs+'  ·  斜宽 '+fmt(c,length)
    return label+'  '+fmt(c,length)


def remember(c,result,owner):
    p,q,length,label,*_ = result
    for rec in c.scene.pm_records:
        if rec.owner==owner and rec.label==label and tuple(rec.start)==tuple(p) and tuple(rec.end)==tuple(q):
            if label=='圆角 R':
                rec.section_normal = result[5]
            return
    rec = c.scene.pm_records.add()
    if label=='倒角斜宽':
        rec.legs = result[5]
    elif label=='圆角 R':
        rec.section_normal = result[5]
    rec.start,rec.end,rec.length,rec.label,rec.owner = p,q,length,label,owner


class PM_OT_xyz(bpy.types.Operator):
    bl_idname = 'view3d.pm_xyz'
    bl_label = '测量 XYZ 尺寸'
    bl_options = {'UNDO'}

    def execute(self,c):
        if session.get('area')==c.area.as_pointer():
            session.clear()
            guide.clear()
            c.area.header_text_set(None)
        c.window_manager.pm_show = True
        c.space_data.overlay.show_overlays = True
        for obj in selected_meshes(c):
            dims = dimensions(geometry(c,obj),c.window_manager.pm_local)
            if not dims:
                self.report({'WARNING'},obj.name+' 无有效尺寸，请检查网格或切换世界轴')
            for result in dims:
                remember(c,result,obj.name)
        c.area.tag_redraw()
        return {'FINISHED'}


def target(c,o,r,rv,xy,first,free):
    g = combined(c,selected_meshes(c),True)
    origin = view.region_2d_to_origin_3d(r,rv,xy)
    direction = view.region_2d_to_vector_3d(r,rv,xy)
    scale = c.preferences.system.ui_scale
    if not free and c.window_manager.pm_endpoints and c.window_manager.pm_show:
        best = 10*scale
        endpoint = None
        for record in c.scene.pm_records:
            for coord in (record.start,record.end):
                v = Vector(coord)
                if first is not None and (v-first).length<1e-8:
                    continue
                pixel = view.location_3d_to_region_2d(r,rv,v)
                if pixel is not None and (pixel-xy).length<best:
                    best,endpoint = (pixel-xy).length,v
        if endpoint is not None:
            return endpoint,'测量端点',(1,.4,.86,1)
    if not free and len(g['v']):
        if 'depth' not in g:
            g['depth'] = max(1e-6,float(np.linalg.norm(np.ptp(g['v'],axis=0)))*1.1)
        point = nearby_vertex(g,r,rv,xy,10*scale)
        if point is not None:
            return point,'角点',(0.25,1,.78,1)
        if c.window_manager.pm_edge or c.window_manager.pm_bounds:
            edge = nearby_edge(c,g,r,rv,xy,7*scale)
            if edge:
                return edge
        if first is not None:
            near = view.region_2d_to_location_3d(r,rv,xy,first)
            best = 7*scale
            selected = None
            basis = g['basis'] if c.window_manager.pm_local else np.eye(3)
            for i in range(3):
                axis = Vector(basis[:,i]).normalized()
                dot = axis.dot(direction)
                denom = 1-dot*dot
                if denom < .015:
                    continue
                # Closest point on the axis to the cursor ray.
                t = (near-first).dot(axis-direction*dot)/denom
                p = first+axis*t
                pixel = view.location_3d_to_region_2d(r,rv,p)
                start = view.location_3d_to_region_2d(r,rv,first)
                if pixel is None or start is None or (pixel-start).length<12*scale:
                    continue
                error = (pixel-xy).length
                if error<best:
                    best = error
                    selected = p,'XYZ'[i]+' 轴',colors[i]
            if selected:
                return selected
    return probe(g,origin,direction,False),'',gold


def constrained(c,r,rv,xy,first,axis,i,point,label):
    if label in ('角点','转角边','包围框','测量端点'):
        guide['reference'] = point
        delta = point-first
        t = delta.dot(axis)
        if label=='测量端点' and (delta-axis*t).length<=max(1e-8,delta.length*1e-7):
            return point,'锁定 '+'XYZ'[i]+' 轴',colors[i]
    else:
        ray = view.region_2d_to_vector_3d(r,rv,xy)
        dot = axis.dot(ray)
        if 1-dot*dot<1e-5:
            return None,'',gold
        near = view.region_2d_to_location_3d(r,rv,xy,first)
        t = (near-first).dot(axis-ray*dot)/(1-dot*dot)
    return first+axis*t,'锁定 '+'XYZ'[i]+' 轴',colors[i]


def draw_guide(c,screen,lines,circle_size=None):
    if guide.get('region') != c.region.as_pointer():
        return
    from math import sin,cos,tau
    scale = c.preferences.system.ui_scale
    p = screen(guide['point']) if guide.get('point') is not None else None
    q = screen(guide['first']) if guide.get('first') is not None else None
    color = guide.get('color',gold)
    def ring(center,radius,tint):
        pts = [center+Vector((cos(i*tau/24),sin(i*tau/24)))*radius*scale for i in range(24)]
        lines([v for i in range(24) for v in (pts[i-1],pts[i])],tint)
    if guide.get('preview'):
        tint = (.22,1,.76,1)
        ink = (.02,.04,.05,1)
        for a,b in guide['segments']:
            x,y = screen(a),screen(b)
            if x is not None and y is not None:
                lines([x,y],tint)
        centers = [screen(v) for v in guide['centers']]
        compact = any(x is not None and (x-y).length<18*scale for x in centers
                      for y in map(screen,guide['dots']) if y is not None)
        for v in guide['dots']:
            xy = screen(v)
            if xy is None:
                continue
            ring(xy,3 if compact else 7,ink)
            for size in ((2,1) if compact else (6,5,2,1)):
                ring(xy,size,tint)
        for xy in centers:
            if xy is None:
                continue
            size = 4 if compact else 8
            ring(xy,size+1,ink)
            ring(xy,size,tint)
            ring(xy,size-1,tint)
            dx,dy = Vector((1.5*size*scale,0)),Vector((0,1.5*size*scale))
            lines([xy-dx,xy+dx,xy-dy,xy+dy],tint)
        if 'result' in guide:
            result = guide['result']
            text = format_measure(c,result[3],result[2],result[5] if len(result)>5 else None)
            w,h = blf.dimensions(0,text)
            cursor = guide['cursor']
            x = max(6,min(cursor.x+18*scale,c.region.width-w-8))
            y = max(6,min(cursor.y+20*scale,c.region.height-h-8))
            if circle_size is not None and centers and centers[0] is not None:
                center = centers[0]
                x = max(6,min(center.x-w/2,c.region.width-w-8))
                side = 1 if center.y+circle_size+35<c.region.height else -1
                y = center.y+side*(circle_size+14)-h/2
            right = min([reg.x-c.region.x for reg in c.area.regions
                         if reg.type=='UI' and reg.width>1 and reg.x>c.region.x]+[c.region.width])
            x = max(6,min(x,right-w-8))
            blf.position(0,x,y,0)
            blf.color(0,*tint)
            blf.draw(0,text)
        return

    if q is not None:
        ring(q,5,gold)
    if p is None:
        return
    if q is not None:
        lines([q,p],color)
    if 'reference' in guide:
        ref = screen(guide['reference'])
        if ref is not None:
            tint = (1,.42,.86,1)
            ring(ref,6,tint)
            span = ref-p
            if span.length>2:
                steps = min(250,max(1,int(span.length/(9*scale))))
                lines([p+span*((i+k)/steps) for i in range(steps) for k in (0,.55)],tint)
    if 'segment' in guide:
        ends = [screen(v) for v in guide['segment']]
        if None not in ends:
            lines(ends,color)
    label = guide['label']
    if label=='测量端点':
        blf.position(0,p.x+15*scale,p.y-22*scale,0)
        blf.color(0,*color)
        blf.draw(0,label)
    if label:
        ring(p,9,(.02,.02,.02,1))
        ring(p,8,color)
        ring(p,7,color)
        for radius in (1,2,3):
            ring(p,radius,color)
    if q is not None:
        label = (label+'  ' if label.endswith('轴') else '') + fmt(c,(guide['point']-guide['first']).length)
        blf.position(0,p.x+15*scale,p.y+14*scale,0)
        blf.color(0,*color)
        blf.draw(0,label)


def radius_guide(center,end,radius,normal,screen,lines,shader,scale,color):
    from math import cos,sin,tau
    if normal.length_squared<.5 or radius<=0:
        return
    u = (end-center).normalized()*radius
    v = normal.cross(u).normalized()*radius
    if not v.length_squared:
        return
    origin = screen(center)
    tips = [screen(center+axis) for axis in (u,v,-u,-v)]
    if origin is None or any(p is None for p in tips):
        return
    size = max((p-origin).length for p in tips)
    count = max(8,min(240,round(tau*size/(10*scale))))
    # Subdivide long dashes so that the outline stays curved when zoomed.
    steps = max(1,min(8,int(size/count/3)+1))
    curve = []
    for i in range(count):
        last = None
        for j in range(steps+1):
            angle = tau*(i+.56*j/steps)/count
            p = screen(center+u*cos(angle)+v*sin(angle))
            if p is not None and last is not None:
                curve.extend((last,p))
            last = p
    if curve:
        lines(curve,color)
    for radius_px,tint in ((3.8,(.09,.065,.02,1)),(2.7,color)):
        rim = [origin+Vector((cos(tau*i/20),sin(tau*i/20)))*radius_px*scale for i in range(20)]
        pts = [(p.x,p.y,0) for i in range(20) for p in (origin,rim[i-1],rim[i])]
        shader.bind()
        shader.uniform_float('color',tint)
        batch_for_shader(shader,'TRIS',{'pos':pts}).draw(shader)
    return size


def picked_index(c):
    if session.get('mode')!='P' or session.get('area')!=c.area.as_pointer():
        return None
    return session.get('pinned',session.get('hover'))


def pick_record(pos,scale,click):
    # Use the actual rendered paths, including offset dimension ticks and R dashes.
    hits = []
    for index,(points,rect) in session.get('shapes',{}).items():
        x,y,w,h = rect
        distance = max(x-pos.x,pos.x-x-w,y-pos.y,pos.y-y-h,0)
        for a,b in zip(points[::2],points[1::2]):
            ab = b-a
            t = max(0,min(1,(pos-a).dot(ab)/max(ab.length_squared,1e-10)))
            distance = min(distance,(pos-a-t*ab).length)
        if distance<=7*scale:
            hits.append((distance,index))
    hits.sort()
    best = hits[0][1] if hits else None
    session['hover'] = best
    if click:
        previous = session.pop('pinned',None)
        if hits:
            choices = [i for d,i in hits if d<=hits[0][0]+2*scale]
            if previous in choices and (pos-session.get('last',pos)).length<=4*scale:
                best = choices[(choices.index(previous)+1)%len(choices)]
            session.update(pinned=best,last=pos.copy())


class PM_OT_unpin(bpy.types.Operator):
    bl_idname = 'view3d.pm_unpin'
    bl_label = '取消选中测量'
    def execute(self,c):
        session.pop('pinned',None)
        session.pop('hover',None)
        c.area.tag_redraw()
        return {'FINISHED'}



def draw():
    c = bpy.context
    s = c.window_manager
    if not s.pm_show or not c.space_data.overlay.show_overlays:
        return
    picking = session.get('mode')=='P' and session.get('area')==c.area.as_pointer()
    selected = picked_index(c)
    if picking:
        session['shapes'] = {}
    items = []
    for rec in c.scene.pm_records:
        color = colors['XYZ'.index(rec.label)] if rec.label in ('X','Y','Z') else gold
        items.append((Vector(rec.start),Vector(rec.end),rec.length,rec.label,color))
    region, rv = c.region, c.region_data
    def screen(p):
        return view.location_3d_to_region_2d(region, rv, p)
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    path = None
    def lines(points, color):
        if path is not None:
            path.extend(points)
        shader.bind()
        shader.uniform_float('color', color)
        batch_for_shader(shader, 'LINES', {'pos': [(p.x,p.y,0) for p in points]}).draw(shader)
    blf.size(0, 15)
    blf.enable(0, blf.SHADOW)
    blf.shadow(0, 5, 0,0,0,1)
    try:
        for i in sorted(range(len(items)),key=lambda idx:idx==selected):
            p,q,length,label,color,*extra = items[i]
            path = [] if picking else None
            if i==selected:
                color = (1,1,1,1)
            a,b = screen(p),screen(q)
            if a is None or b is None:
                continue
            d = b-a
            t = Vector((-d.y,d.x)).normalized() if d.length>1 else Vector((0,1))
            offset = t*18 if label in ('X','Y','Z') else t*0
            x,y = a+offset,b+offset
            end = screen(extra[0]) if extra else b
            pos = (x+y)*.5+t*12
            if label=='圆角 R':
                lines([a,b,b-t*4,b+t*4],color)
                size = radius_guide(p,q,length,Vector(c.scene.pm_records[i].section_normal),
                                    screen,lines,shader,c.preferences.system.ui_scale,color)
                if size is not None:
                    sign = 1 if a.y+size+30<region.height else -1
                    pos = a+Vector((0,sign*(size+14)))
            else:
                lines([a,x,x,y,x-t*5,x+t*5,y-t*5,y+t*5,y,end if end is not None else b],color)
            if label=='直径 Ø':
                mid = (a+b)*.5
                lines([mid-Vector((5,0)),mid+Vector((5,0)),mid-Vector((0,5)),mid+Vector((0,5))],color)
            text = measurement_text(c,c.scene.pm_records[i])
            w,h = blf.dimensions(0,text)
            if picking:
                session['shapes'][i] = (path,(pos.x-w/2,pos.y-h/2,w,h))
            blf.position(0,pos.x-w/2,pos.y-h/2,0)
            blf.color(0,*color)
            blf.draw(0,text)
        path = None
        circle_size = None
        if guide.get('region')==region.as_pointer() and guide.get('result',())[3:4]==('圆角 R',):
            p,q,radius,_,_,normal = guide['result']
            circle_size = radius_guide(p,q,radius,normal,screen,lines,shader,c.preferences.system.ui_scale,(.22,1,.76,1))
        draw_guide(c,screen,lines,circle_size)
    finally:
        blf.disable(0, blf.SHADOW)


session = {}


@persistent
def clear_session(*args):
    session.clear()


class PM_OT_pick(bpy.types.Operator):
    bl_idname = 'view3d.pm_pick'
    bl_label = '测量'
    mode: bpy.props.StringProperty()

    @classmethod
    def description(cls,c,props):
        if props.mode=='P':
            return '拾取测量线或文字，单击固定，再次点击按钮退出'
        return cls.bl_label

    def invoke(self,c,event):
        c.window_manager.pm_show = True
        c.space_data.overlay.show_overlays = True
        if session.get('area')==c.area.as_pointer():
            if self.mode=='P' and session.get('mode')=='P':
                return self.finish(c)
            for key in ('pinned','hover','shapes'):
                session.pop(key,None)
            session['switch'] = self.mode
            session['mode'] = self.mode
            guide.clear()
            c.area.tag_redraw()
            return {'FINISHED'}
        self.obj = active(c)
        self.region = next(r for r in c.area.regions if r.type=='WINDOW')
        self.token = self.as_pointer()
        session.clear()
        session.update(area=c.area.as_pointer(),token=self.token,mode=self.mode)
        self.restart(c)
        c.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def restart(self,c):
        guide.clear()
        self.first = self.locked = None
        hint = {'D':'两点距离 · 点击第一点','W':'壁厚 · 点击表面','F':'圆角 R · 点击弧面或轮廓',
                'R':'直径 · 点击孔口、孔壁或柱面','B':'倒角 · 点击斜面','C':'中心距 · 点击第一个孔'}
        if self.mode=='P':
            c.area.header_text_set('拾取测量 · 单击选中 · 重复点击切换 · 点击空白取消选中 · Esc 退出')
        else:
            c.area.header_text_set(hint[self.mode]+'   |   连续测量 · Esc 退出')
        c.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def finish(self,c):
        session.clear()
        guide.clear()
        c.area.header_text_set(None)
        c.area.tag_redraw()
        return {'FINISHED'}

    def cancel(self,c):
        if session.get('token')==self.token:
            self.finish(c)

    def preview_feature(self,c,e):
        r,rv = self.region,c.space_data.region_3d
        xy = Vector((e.mouse_x-r.x,e.mouse_y-r.y))
        guide.clear()
        c.area.tag_redraw()
        inside = 0<=xy.x<r.width and 0<=xy.y<r.height
        if not inside:
            return {'RUNNING_MODAL'}
        origin = view.region_2d_to_origin_3d(r,rv,xy)
        ray = view.region_2d_to_vector_3d(r,rv,xy)
        objs = selected_meshes(c)
        found = feature_hit(c,objs,origin,ray,self.mode)
        if not found and self.mode in {'R','C','F'}:
            found = fillet_at_rim(c,objs,r,rv,xy,self.mode)
        guide.update(region=r.as_pointer(),preview=True,cursor=xy,centers=[],dots=[],segments=[])
        if self.first is not None:
            guide['centers'].append(self.first)
        click = e.type=='LEFTMOUSE' and e.value=='PRESS'
        if not found:
            if click:
                self.report({'INFO'},'未识别到可测位置，请移动到高亮点后点击')
            return {'RUNNING_MODAL'}
        data,owner = found
        result = data
        if self.mode in {'R','C'}:
            diameter_line,center,axis = data
            result = diameter_line
            if self.first is not None:
                delta = center-self.first
                delta -= self.normal*delta.dot(self.normal)
                if abs(self.normal.dot(axis))<.99999 or delta.length<diameter_line[2]*1e-4:
                    if click:
                        self.report({'INFO'},'请选择另一个轴线平行的孔')
                    return {'RUNNING_MODAL'}
                center = self.first+delta
                result = self.first,center,delta.length,'中心距',gold
                if self.owner!=owner:
                    owner = self.owner+'、'+owner
            guide['centers'].append(center)
            if self.first is None:
                guide['dots'].extend(diameter_line[:2])
        elif self.mode=='F':
            guide['centers'].append(data[0])
            guide['dots'].append(data[1])
        else:
            guide['dots'].extend(data[:2])
        guide['segments'].append(result[:2])
        guide['result'] = result
        if not click:
            return {'RUNNING_MODAL'}
        if self.mode=='C' and self.first is None:
            self.first,self.normal,self.owner = center,axis,owner
            guide.update(dots=[],segments=[])
            guide.pop('result',None)
            c.area.header_text_set('点击第二个孔壁或孔口 · 预览两孔中心距 · Esc 取消')
            return {'RUNNING_MODAL'}
        remember(c,result,owner)
        return self.restart(c)


    def modal(self,c,e):
        if session.get('token')!=self.token:
            return {'FINISHED','PASS_THROUGH'}
        if e.type in {'ESC','RIGHTMOUSE'} or active(c)!=self.obj:
            return self.finish(c)
        if 'switch' in session:
            self.mode = session.pop('switch')
            self.restart(c)
        if any(region.type in {'UI','TOOLS','HEADER','TOOL_HEADER','ASSET_SHELF'}
               and region.width>1 and region.height>1
               and region.x<=e.mouse_x<region.x+region.width
               and region.y<=e.mouse_y<region.y+region.height for region in c.area.regions):
            if guide:
                guide.clear()
                self.region.tag_redraw()
            return {'PASS_THROUGH'}
        if not (self.region.x<=e.mouse_x<self.region.x+self.region.width and
                self.region.y<=e.mouse_y<self.region.y+self.region.height):
            return {'PASS_THROUGH'}
        if self.mode=='P':
            if not c.window_manager.pm_show or not c.space_data.overlay.show_overlays:
                return self.finish(c)
            click = e.type=='LEFTMOUSE' and e.value=='PRESS'
            if e.type=='MOUSEMOVE' or click:
                xy = Vector((e.mouse_x-self.region.x,e.mouse_y-self.region.y))
                before = picked_index(c)
                pick_record(xy,c.preferences.system.ui_scale,click)
                if picked_index(c)!=before or click:
                    c.area.tag_redraw()
            if e.type in {'MIDDLEMOUSE','WHEELUPMOUSE','WHEELDOWNMOUSE'}:
                return {'PASS_THROUGH'}
            return {'RUNNING_MODAL'}
        if self.mode!='D':
            if e.type=='MOUSEMOVE' or (e.type=='LEFTMOUSE' and e.value=='PRESS'):
                return self.preview_feature(c,e)
            if e.type in {'MIDDLEMOUSE','WHEELUPMOUSE','WHEELDOWNMOUSE'}:
                guide.clear()
                c.area.tag_redraw()
                return {'PASS_THROUGH'}
            return {'RUNNING_MODAL'}
        if e.type in {'MOUSEMOVE','LEFT_ALT','RIGHT_ALT','LEFTMOUSE',
                                        'X','Y','Z','BACK_SPACE'}:
            r,rv = self.region,c.space_data.region_3d
            xy = Vector((e.mouse_x-r.x,e.mouse_y-r.y))
            guide.clear()
            c.area.tag_redraw()
            if not (0<=xy.x<r.width and 0<=xy.y<r.height):
                return {'RUNNING_MODAL'}
            point,label,color = target(c,self.obj,r,rv,xy,self.first,e.alt)
            if self.first is not None:
                if e.type in {'X','Y','Z','BACK_SPACE'} and e.value=='PRESS' and not e.is_repeat:
                    index = 'XYZ'.find(e.type)
                    self.locked = None if index<0 or index==self.locked else index
                lock = self.locked
                if lock is not None and not e.alt:
                    basis = geometry(c,self.obj)['basis'] if c.window_manager.pm_local else np.eye(3)
                    axes = [Vector(basis[:,i]).normalized() for i in range(3)]
                    point,label,color = constrained(c,r,rv,xy,self.first,axes[lock],lock,point,label)
                msg = ('已锁定 '+'XYZ'[lock]+' 轴 · 移到参考点 · 退格解锁' if lock is not None
                       else '按 X/Y/Z 锁轴 · 再按同键解锁')
                c.area.header_text_set(msg+' · Alt 自由取点 · Esc 取消')
            guide.update(region=r.as_pointer(),point=point,label=label,color=color,first=self.first)
            if e.type!='LEFTMOUSE' or e.value!='PRESS' or point is None:
                return {'RUNNING_MODAL'}
        if e.type!='LEFTMOUSE':
            return {'PASS_THROUGH'} if e.type in {'MIDDLEMOUSE','WHEELUPMOUSE','WHEELDOWNMOUSE'} else {'RUNNING_MODAL'}
        if self.first is None:
            self.first = point
            guide["first"] = point
            c.area.header_text_set('按 X/Y/Z 锁轴 · 退格解锁 · Alt 自由取点   |   Esc 退出')
            return {'RUNNING_MODAL'}
        title = 'XYZ'[lock]+' 向距离' if lock is not None and not e.alt else '距离'
        result = self.first,point,(point-self.first).length,title,gold
        if result[2]<1e-10:
            return {'RUNNING_MODAL'}
        remember(c,result,'、'.join(o.name for o in selected_meshes(c)))
        return self.restart(c)


class PM_OT_remove(bpy.types.Operator):
    bl_idname = 'view3d.pm_remove'
    bl_label = '删除这条测量'
    bl_description = '仅删除这条测量及其视口标注'
    bl_options = {'UNDO'}
    index: bpy.props.IntProperty(default=-1,options={'SKIP_SAVE'})

    def execute(self,c):
        records = c.scene.pm_records
        if not 0 <= self.index < len(records):
            return {'CANCELLED'}
        records.remove(self.index)
        for key in ('hover','pinned','shapes'):
            session.pop(key,None)
        for window in c.window_manager.windows:
            for area in window.screen.areas:
                if area.type=='VIEW_3D':
                    area.tag_redraw()
        return {'FINISHED'}


class PM_OT_clear(bpy.types.Operator):
    bl_idname = 'view3d.pm_clear'
    bl_label = '清除全部测量'
    bl_options = {'UNDO'}
    def execute(self,c):
        c.scene.pm_records.clear()
        for key in ('hover','pinned','shapes'):
            session.pop(key,None)
        c.area.tag_redraw()
        return {'FINISHED'}


icons = None


def measurement_icons():
    # Draw in a 16-unit square with an origin at the lower left.
    previews = bpy.utils.previews.new()
    y,x = (np.mgrid[:128,:128]+.5)/8
    rgba = np.zeros((128,128,4),dtype=np.float32)
    ink = (.94,.95,.97,1)
    accent = (.46,.88,1,1)

    def line(a,b,width=1.45,color=ink):
        dx,dy = b[0]-a[0],b[1]-a[1]
        t = np.clip(((x-a[0])*dx+(y-a[1])*dy)/max(dx*dx+dy*dy,.001),0,1)
        rgba[(x-a[0]-t*dx)**2+(y-a[1]-t*dy)**2<=(width/2)**2] = color

    def arrow(a,b,color=accent):
        line(a,b,1.45,color)
        unit = np.subtract(a,b)
        unit = unit/np.linalg.norm(unit)
        for sign in (-1,1):
            line(b,b+unit*2.65+np.array([-unit[1],unit[0]])*sign*1.85,1.3,color)

    def store_icon(key):
        icon = previews.new(key)
        icon.icon_size = (32,32)
        icon.icon_pixels_float = rgba.reshape(32,4,32,4,4).mean(axis=(1,3)).ravel()
        rgba.fill(0)

    origin = (8,5.5)
    for tip,color in zip(((14.9,1.5),(1.1,1.5),(8,14.9)),colors):
        arrow(origin,tip,color)
    line(origin,origin,2.4,ink)
    store_icon('XYZ')

    # Clip the rear circle against the front one to leave a crescent.
    rear = np.hypot(x-5.5,y-9.5)
    front = np.hypot(x-10.5,y-6.5)
    rgba[(abs(rear-4.55)<.75) & (front>5.15)] = ink
    rgba[abs(front-4.55)<.75] = ink
    for center in ((5.5,9.5),(10.5,6.5)):
        line(center,center,1.7,accent)
    store_icon('C')

    for h in (1.25,14.75):
        line((1.3,h),(14.7,h))
    for h in (3.1,12.9):
        arrow((8,8),(8,h))
    store_icon('W')

    rgba[abs(np.hypot(x-8,y-8)-6.05)<.74] = ink
    line((.8,8),(15.2,8),1.55,accent)
    store_icon('R')

    line((1.3,14.3),(5,14.3))
    line((14.3,5),(14.3,1.3))
    rgba[(x>=5)&(y>=5)&(abs(np.hypot(x-5,y-5)-9.3)<.82)] = ink
    arrow((3,3),(10.6,10.6))
    store_icon('F')

    line((1.3,14.3),(5,14.3))
    line((14.3,5),(14.3,1.3))
    line((5,14.3),(14.3,5),1.8)
    arrow((2,2),(8.1,8.1))
    store_icon('B')
    return previews


class PM_PT_panel(bpy.types.Panel):
    bl_label = '测量'
    bl_category = '测量'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'

    def draw(self,c):
        l = self.layout
        s = c.window_manager
        l.prop(s,'pm_show',text='显示测量标注')
        if c.scene.pm_records:
            l.operator('view3d.pm_clear',icon='TRASH')
        l.prop(s,'pm_local',text='沿物体轴（关闭用世界轴）')
        l.prop(c.scene,'pm_unit',text='显示单位')
        l.prop(c.scene,'pm_digits',text='小数位数')
        if c.scene.unit_settings.system=='NONE':
            l.prop(c.scene,'pm_mm',text='每单位毫米数')
        objs = selected_meshes(c)
        if objs:
            mode = session.get('mode') if session.get('area')==c.area.as_pointer() else None
            l.separator(factor=.5)
            l.operator('view3d.pm_xyz',icon_value=icons['XYZ'].icon_id)
            l.operator('view3d.pm_pick',text='测量壁厚',icon_value=icons['W'].icon_id,depress=mode=='W').mode='W'
            for pair in (
                (('R','直径'),('C','两孔中心距')),
                (('B','倒角'),('F','圆角 R')),
            ):
                row = l.split(factor=.5)
                for key,name in pair:
                    row.operator('view3d.pm_pick',text=name,icon_value=icons[key].icon_id,depress=mode==key).mode=key
            l.operator('view3d.pm_pick',text='两点距离',icon='DRIVER_DISTANCE',depress=mode=='D').mode='D'
            l.label(text='按 X/Y/Z 锁轴 · 退格解锁')
            l.prop(s,'pm_endpoints',text='吸附已有测量端点')
            l.prop(s,'pm_edge',text='吸附转角边和开放边')
            l.prop(s,'pm_bounds',text='吸附包围框边')
        else:
            l.label(text='请在物体模式选择网格物体')
        picking = session.get('mode')=='P' and session.get('area')==c.area.as_pointer()
        tools = l.row(align=True)
        tools.label(text=('轴吸附跟随活动物体' if s.pm_local else '轴吸附跟随世界坐标'))
        tools.operator('view3d.pm_pick',text='',icon='MOUSE_LMB',depress=picking).mode='P'
        owner = None
        for index,rec in enumerate(c.scene.pm_records):
            if rec.owner!=owner:
                owner = rec.owner
                box = l.box()
                box.label(text=owner,icon='MESH_DATA')
            selected = picked_index(c)==index
            row = box.split(factor=.9,align=True) if selected else box.row(align=True)
            values = row.column(align=True)
            def value(text):
                if selected:
                    values.operator('view3d.pm_unpin',text=text,depress=True)
                else:
                    values.label(text=text)
            if rec.label=='倒角斜宽':
                value('倒角退距  '+' × '.join(fmt(c,v) for v in rec.legs))
                value('斜面宽度  '+fmt(c,rec.length))
            else:
                value(measurement_text(c,rec))
            row.operator('view3d.pm_remove',text='',icon='X',emboss=False).index=index


classes = (PM_Record,PM_OT_xyz,PM_OT_pick,PM_OT_unpin,PM_OT_remove,PM_OT_clear,PM_PT_panel)


def register():
    global handle,icons
    icons = measurement_icons()
    bpy.types.Scene.pm_unit = bpy.props.EnumProperty(items=[(u,u,'') for u in units],default='mm')
    bpy.types.Scene.pm_digits = bpy.props.IntProperty(default=3,min=0,max=6)
    bpy.types.Scene.pm_mm = bpy.props.FloatProperty(default=1,min=.000001,precision=6)
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.pm_records = bpy.props.CollectionProperty(type=PM_Record)
    for name in ('pm_show','pm_local','pm_edge','pm_bounds','pm_endpoints'):
        setattr(bpy.types.WindowManager,name,bpy.props.BoolProperty(default=name!='pm_bounds'))
    bpy.app.handlers.depsgraph_update_post.append(invalidate)
    bpy.app.handlers.load_pre.append(reset)
    bpy.app.handlers.load_pre.append(clear_session)
    handle = bpy.types.SpaceView3D.draw_handler_add(draw,(),'WINDOW','POST_PIXEL')


def unregister():
    global icons
    bpy.utils.previews.remove(icons)
    icons = None
    for name in ('pm_unit','pm_digits','pm_mm','pm_records'):
        delattr(bpy.types.Scene,name)
    bpy.types.SpaceView3D.draw_handler_remove(handle,'WINDOW')
    bpy.app.handlers.load_pre.remove(reset)
    bpy.app.handlers.load_pre.remove(clear_session)
    clear_session()
    bpy.app.handlers.depsgraph_update_post.remove(invalidate)
    for name in ('pm_show','pm_local','pm_edge','pm_bounds','pm_endpoints'):
        delattr(bpy.types.WindowManager,name)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    reset()
