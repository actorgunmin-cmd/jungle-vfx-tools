"""tuck.py : 머리 속으로 들어간 손이 얼굴 밖으로 뚫고 나오는 손가락만 그 프레임에서 뺌. 뿌리가 머리 밖에 있는 손은 그대로"""
import bpy,numpy as np
_c={}
def setup():
    o=bpy.data.objects['Flight_Skin']; me=o.data; G=[g.name for g in o.vertex_groups]; _c['nm']=nm=np.array([G[max(v.groups,key=lambda q:q.weight).group] if v.groups else '' for v in me.vertices]).astype('U16'); hd=nm=='head'
    _c['tri']=np.array([(p.vertices[0],p.vertices[j],p.vertices[j+1]) for p in me.polygons if hd[list(p.vertices)].all() for j in range(1,len(p.vertices)-1)]); _c['g']=o.vertex_groups.new(name='TUCK'); _c['last']=[]; m=_c['m']=o.modifiers.new('TUCK','MASK'); m.vertex_group='TUCK'; m.invert_vertex_group=True      # 투명 재질은 그늘(AO)에 남아서 면을 뺌
def tuck():
    if not _c: setup()
    o=bpy.data.objects['Flight_Skin']; me=o.data; nm=_c['nm']; m=_c['m']; m.show_viewport=m.show_render=False; bpy.context.view_layer.update(); e=o.evaluated_get(bpy.context.evaluated_depsgraph_get()); c=np.empty(len(nm)*3,'f'); assert len(e.data.vertices)==len(nm); e.data.vertices.foreach_get('co',c); c=c.reshape(-1,3); h=c[nm=='head']; lo,hi=h.min(0),h.max(0); A,B,D=[c[_c['tri'][:,k]] for k in range(3)]
    def inside(ix):      # 감김수: 목이 뚫린 머리에서도 안쪽이면 .5 이상
        q=c[ix]; w=np.zeros(len(q))
        for i in np.where(((q>lo)&(q<hi)).all(1))[0]:
            x,y,z=A-q[i],B-q[i],D-q[i]; l,m,k=[np.sqrt((v*v).sum(1)) for v in(x,y,z)]; w[i]=abs(np.arctan2((x*np.cross(y,z)).sum(1),l*m*k+(x*y).sum(1)*k+(y*z).sum(1)*l+(z*x).sum(1)*m).sum()/(2*np.pi))
        return w>.6
    T=np.zeros(len(nm),'f'); S=[]
    for a in('armN',):      # 뚫고 나오는 쪽은 이 팔뿐
        g=lambda k,n:(lambda ix:ix[::max(1,len(ix)//n)])(np.where(nm==k)[0]); ins=inside(g(a+'_hand',24)).mean()
        for f in(a+'_f1',a+'_f2',a+'_f3',a+'_f4'):
            if ins>.7 or inside(g(f+'a',10)).mean()>.3: T[np.char.startswith(nm,f)]=1; S.append(f)
        if ins>.7: T[nm==a+'_hand']=1; S.append(a)
    
    if _c['last']: _c['g'].remove(_c['last'])
    _c['last']=np.where(T>.5)[0].tolist(); _c['g'].add(_c['last'],1.,'REPLACE') if _c['last'] else None; m.show_viewport=m.show_render=bool(_c['last']); me.update_tag(); o.update_tag(); _c['T']=T; print('TUCK',bpy.context.scene.frame_current-1,S,int(T.sum()),flush=True)
