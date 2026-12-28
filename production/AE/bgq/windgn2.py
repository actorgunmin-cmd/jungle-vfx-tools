"""휘는 바람 2 (지오메트리 노드, 월드 단위). 꼭짓점마다 무게 bqk(뿌리 0 → 끝 1)와 위상 bqp 를 넣고, 시간에 연속인 두 개의 느린 sin 으로만 움직인다. 끝이 늦게 따라온다."""
import bpy,math,numpy as np
from jlib_src import NT
def group():
    g=bpy.data.node_groups.get('BQ_Wind2')
    if g:return g
    g=bpy.data.node_groups.new('BQ_Wind2','GeometryNodeTree');I=g.interface;I.new_socket('Geometry',in_out='INPUT',socket_type='NodeSocketGeometry')
    for n in('Amp','W1','W2','Ph','Lag','Flap'):I.new_socket(n,in_out='INPUT',socket_type='NodeSocketFloat')
    I.new_socket('Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry');N=NT(g);gi,go=N.n('NodeGroupInput'),N.n('NodeGroupOutput');O=gi.outputs;m=N.m
    at=lambda n:next(o for o in N.n('GeometryNodeInputNamedAttribute',{'Name':n},data_type='FLOAT').outputs if o.enabled and o.type=='VALUE')
    k=at('bqk');p=m('ADD',at('bqp'),O['Ph']);w=m('POWER',m('MAXIMUM',k,0.),1.7);t=N.n('GeometryNodeInputSceneTime').outputs['Frame'];T1=m('MULTIPLY',t,O['W1']);T2=m('MULTIPLY',t,O['W2']);lg=m('MULTIPLY',k,O['Lag'])
    def wave(a,b,q):return m('ADD',m('SINE',m('SUBTRACT',m('ADD',T1,m('ADD',m('MULTIPLY',p,a),b)),lg)),m('MULTIPLY',m('SINE',m('SUBTRACT',m('ADD',T2,m('ADD',m('MULTIPLY',p,q),b)),m('MULTIPLY',lg,1.7))),.26))
    A=m('MULTIPLY',O['Amp'],w);v=N.n('ShaderNodeCombineXYZ',{0:m('MULTIPLY',wave(1.,0.,2.3),A),1:m('MULTIPLY',m('MULTIPLY',wave(1.2,1.9,1.7),A),.7),2:m('MULTIPLY',m('MULTIPLY',wave(1.1,.6,2.),A),O['Flap'])}).outputs[0]
    ob=N.n('GeometryNodeObjectInfo',{'Object':N.n('GeometryNodeSelfObject').outputs[0]},transform_space='ORIGINAL');M=N.n('FunctionNodeInvertMatrix',{0:ob.outputs['Transform']}).outputs[0];d=N.n('FunctionNodeTransformDirection',{'Direction':v,'Transform':M}).outputs[0]
    sp=N.n('GeometryNodeSetPosition',{'Geometry':O['Geometry'],'Offset':d});g.links.new(sp.outputs[0],go.inputs[0]);return g
def co(me):v=np.empty(len(me.vertices)*3,'f');me.vertices.foreach_get('co',v);return v.reshape(-1,3)
def attr(me,k,p):
    for n,x in(('bqk',k),('bqp',p)):
        a=me.attributes.get(n) or me.attributes.new(n,'FLOAT','POINT');a.data.foreach_set('value',np.asarray(x,'f'))
def comps(me):
    e=np.empty(len(me.edges)*2,'i');me.edges.foreach_get('vertices',e);e=e.reshape(-1,2);L=np.arange(len(me.vertices))
    while True:
        m=np.minimum(L[e[:,0]],L[e[:,1]]);K=L.copy();np.minimum.at(K,e[:,0],m);np.minimum.at(K,e[:,1],m);K=K[K]
        if (K==L).all():return np.unique(L,return_inverse=True)[1]
        L=K
def weigh(me,kind):
    """kind: hang 매달림 / plant 사방으로 퍼짐 / tip 한 몸으로 끝에 달림 / leaf 근경 잎(y 축) / vines 월드 좌표 덩굴 다발"""
    v=co(me)
    if kind=='tip':attr(me,np.ones(len(v)),np.zeros(len(v)))
    elif kind=='leaf':attr(me,np.clip((v[:,1]+.17)/1.17,0,1.1),.5*v[:,0]/.185)
    elif kind=='hang':L=max(-v[:,2].min(),1e-3);attr(me,np.clip(-v[:,2]/L,0,1.2),.9*(v[:,0]+.7*v[:,1])/L)
    elif kind=='plant':r=np.linalg.norm(v,axis=1);L=np.percentile(r,98);az=np.arctan2(v[:,1],v[:,0]);attr(me,np.clip(r/max(L,1e-3),0,1.15),1.0*np.sin(az)+.7*np.cos(2*az+1.))
    elif kind=='vines':
        c=comps(me);n=c.max()+1;hi=np.full(n,-9e9);lo=-hi;np.maximum.at(hi,c,v[:,2]);np.minimum.at(lo,c,v[:,2]);en=v[:,2]<(lo+.03*(hi-lo)+.004)[c];w=np.bincount(c[en],minlength=n).clip(1);ex=np.bincount(c[en],v[en,0],n)/w;ey=np.bincount(c[en],v[en,1],n)/w;attr(me,(hi[c]-v[:,2])/np.maximum(hi-lo,.02)[c],pod(ex,ey)[c])
pod=lambda x,y:2.6*x+1.9*y
def add(o,amp,W1,W2,ph,lag,flap):
    md=o.modifiers.new('BQ_Wind2','NODES');md.node_group=group();val=dict(Amp=amp,W1=W1,W2=W2,Ph=ph,Lag=lag,Flap=flap)
    for it in md.node_group.interface.items_tree:
        if it.item_type=='SOCKET' and it.in_out=='INPUT' and it.name in val:
            try:getattr(md.properties.inputs,it.identifier).value=float(val[it.name])
            except Exception:md[it.identifier]=float(val[it.name])
def amber(objs,W1,W2,amp=.045):
    """호박 꽃과 그 줄기는 한 몸: 줄기 끝과 꽃이 같은 자리 위상을 써서 떨어지지 않는다"""
    done=set();n=0
    for o in objs:
        if o.name.startswith('BQ_AmberVine'):weigh(o.data,'vines');add(o,amp,W1,W2,0.,.8,.0);n+=1
        elif o.name.startswith('BQ_AmberBloom'):
            if o.data.name not in done:weigh(o.data,'tip');done.add(o.data.name)
            x=o.matrix_basis.translation;add(o,amp,W1,W2,float(pod(x[0],x[1])),.8,0.);n+=1
    print('BQ 호박 줄기·꽃 한 몸',n,flush=True)
