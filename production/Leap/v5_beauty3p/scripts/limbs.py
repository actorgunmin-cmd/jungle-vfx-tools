import bpy,sys,numpy as np; S=bpy.context.scene; r=S.objects['Flight_Rig']; O=[]
for i in range(212,242):
    S.frame_set(i+1); q=[i]
    for k,p in(('armN','chest'),('armF','chest'),('legN','pelvis'),('legF','pelvis')):
        B=r.pose.bones; P=B[p]; M=np.array((P.matrix@P.bone.matrix_local.inverted()).to_3x3()); q+=list(np.linalg.solve(M,np.array(B[k+'_hand'].head-B[k+'_upper'].head))); q+=list(np.linalg.solve(M,np.array(B[k+'_fore'].head-B[k+'_upper'].head)))
    H=B['head']; C=B['chest']; h=(H.matrix@H.bone.matrix_local.inverted()).to_quaternion().normalized(); c=(C.matrix@C.bone.matrix_local.inverted()).to_quaternion().normalized(); q+=list(c.inverted()@h); w=np.array(r.matrix_world.to_3x3()); w/=np.linalg.norm(w,axis=0); q+=list(w[:,1]); O.append(q)
np.save(sys.argv[sys.argv.index('--')+1],np.array(O))
