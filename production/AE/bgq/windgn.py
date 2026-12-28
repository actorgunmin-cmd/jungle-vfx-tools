"""휘는 바람 (지오메트리 노드). 뿌리는 고정, 끝으로 갈수록 크게, 끝이 뿌리보다 늦게 따라온다. 길이가 늘지 않게 휜 만큼 끌어당긴다.
시간은 연속 함수 하나뿐이다: 큰 흔들림 sin + 두 번째 작은 흔들림. 총성으로 배율을 곱하지 않는다(그러면 튄다)."""
import bpy,math,numpy as np
from jlib_src import NT
HANG=('BQ_Hanging','BQ_EpiMoss','BQ_GlowThreads','BQ_Amber','AST_Hang')
def group():
    g=bpy.data.node_groups.get('BQ_Bend')
    if g:return g
    g=bpy.data.node_groups.new('BQ_Bend','GeometryNodeTree');I=g.interface;I.new_socket('Geometry',in_out='INPUT',socket_type='NodeSocketGeometry')
    for n in('Len','AmpX','AmpY','W1','W2','PhX','PhY','Hang','Lag'):I.new_socket(n,in_out='INPUT',socket_type='NodeSocketFloat')
    I.new_socket('Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry');N=NT(g);gi,go=N.n('NodeGroupInput'),N.n('NodeGroupOutput');O=gi.outputs;m=N.m
    P=N.n('GeometryNodeInputPosition').outputs[0];S=N.n('ShaderNodeSeparateXYZ',{0:P}).outputs;ln=N.n('ShaderNodeVectorMath',{0:P},operation='LENGTH').outputs['Value']
    dn=m('MAXIMUM',m('MULTIPLY',S[2],-1.),0.);k=m('DIVIDE',m('ADD',m('MULTIPLY',dn,O['Hang']),m('MULTIPLY',ln,m('SUBTRACT',1.,O['Hang']))),O['Len']);k=m('MINIMUM',k,1.25);w=m('POWER',k,1.7);t=N.n('GeometryNodeInputSceneTime').outputs['Frame']
    def wave(ph,q):
        a=m('SUBTRACT',m('ADD',m('MULTIPLY',t,O['W1']),ph),m('MULTIPLY',k,O['Lag']));b=m('SUBTRACT',m('ADD',m('MULTIPLY',t,O['W2']),m('MULTIPLY',ph,q)),m('MULTIPLY',k,m('MULTIPLY',O['Lag'],1.7)));return m('ADD',m('SINE',a),m('MULTIPLY',m('SINE',b),.28))
    ox=m('MULTIPLY',m('MULTIPLY',wave(O['PhX'],2.3),O['AmpX']),w);oy=m('MULTIPLY',m('MULTIPLY',wave(O['PhY'],1.7),O['AmpY']),w)
    up=m('DIVIDE',m('ADD',m('MULTIPLY',ox,ox),m('MULTIPLY',oy,oy)),m('MAXIMUM',m('MULTIPLY',m('MULTIPLY',k,O['Len']),1.8),.001));oz=m('MULTIPLY',up,m('SUBTRACT',m('MULTIPLY',O['Hang'],2.),1.))
    sp=N.n('GeometryNodeSetPosition',{'Geometry':O['Geometry'],'Offset':N.n('ShaderNodeCombineXYZ',{0:ox,1:oy,2:oz}).outputs[0]});g.links.new(sp.outputs[0],go.inputs[0]);return g
def bend(o,rng,amp,loop=0,hang=None):
    """amp: 끝이 움직이는 폭(길이 대비 라디안). loop: 되풀이 길이(프레임), 0 이면 되풀이 없음"""
    v=np.empty(len(o.data.vertices)*3,'f');o.data.vertices.foreach_get('co',v);v=v.reshape(-1,3)
    hang=o.name.startswith(HANG) if hang is None else hang;L=float(max(-v[:,2].min(),1e-3)) if hang else float(np.percentile(np.linalg.norm(v,axis=1),98));sc=max(abs(x) for x in o.matrix_world.to_scale()) or 1.;R=L*sc
    if loop:n=1 if R>.42 else 2;W1=2*math.pi*n/loop;W2=2*math.pi*(n+1)/loop
    else:p=min(96.,max(54.,88.*math.sqrt(max(R,.15))))*rng.uniform(.88,1.15);W1=2*math.pi/p;W2=W1*rng.uniform(1.8,2.3)
    x=o.matrix_world.translation;ph=.9*x[0]+.6*x[1]+rng.uniform(-.7,.7);a=amp*L*rng.uniform(.7,1.2);md=o.modifiers.new('BQ_Bend','NODES');md.node_group=group();val=dict(Len=L,AmpX=a,AmpY=a*.8,W1=W1,W2=W2,PhX=ph,PhY=ph*1.3+rng.uniform(0,1.5),Hang=1. if hang else 0.,Lag=.95 if hang else .55)
    for it in md.node_group.interface.items_tree:
        if it.item_type=='SOCKET' and it.in_out=='INPUT' and it.name in val:
            try:getattr(md.properties.inputs,it.identifier).value=float(val[it.name])
            except Exception:md[it.identifier]=float(val[it.name])
    return R,W1
