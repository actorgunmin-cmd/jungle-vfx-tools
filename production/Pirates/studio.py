def lamp(name,p,target,energy,size,color,shape='DISK'):
    li=bpy.data.lights.new(name,'AREA');li.energy=energy;li.color=color;li.shape=shape;li.size=size
    ob=obj(name,li,None,studio);ob.location=p;ob.rotation_euler=(V(target)-V(p)).to_track_quat('-Z','Y').to_euler()
lamp('Silver lining',(-3,5,7),(0,0,0),2400,5,(.297,.73,1.))
lamp('Cold fill',(-5,-5,6),(-1,0,0),871,5,(.38,.693,1.))
lamp('Port gold',(4,-5,1),(2.8,0,-.61),320,3,(1,.46,.159))
lamp('Kaylights',(-3,-6,-3),(-1,0,-1.5),173,4,(.24,.62,1))
lamp('Engine rim',(4,5,-1),(1,0,-1.3),602,3,(.18,.78,1.))
world=bpy.data.worlds.new('Cyan squall');sc.world=world;world.use_nodes=True
bg=world.node_tree.nodes.get('Background');bg.inputs['Color'].default_value=(.057,.166,.223,1);bg.inputs['Strength'].default_value=.46
ca=bpy.data.cameras.new('Flyby lens');cam=obj('Flyby lens',ca,None,studio);sc.camera=cam
def aim(camera,where,target,lens):
    camera.location=where;camera.rotation_euler=(V(target)-V(where)).to_track_quat('-Z','Y').to_euler();camera.data.lens=lens
aim(cam,(-10.05,-21.137,-1.879),(0,0,.05),65)
sc.frame_set(157);bpy.context.view_layer.update()
points=np.array([tuple(o.matrix_world@V(c)) for o in co.objects if o.type=='MESH' for c in o.bound_box])
print('bounds',points.min(0),points.max(0),'socket',tuple(socket.matrix_world.translation))
print('objects',len(co.objects),'vertices',sum(len(o.data.vertices) for o in co.objects if o.type=='MESH'))
print('built',time.time()-started_at)
bpy.ops.wm.save_as_mainfile(filepath=str(D/'Ship.blend'),compress=True)
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
def render(name):
    sc.render.filepath=str(D/(name+'.png'));bpy.ops.render.render(write_still=True)
if 'quick' in args:
    sc.render.resolution_percentage=72;sc.cycles.samples=3;render('check')
if 'final' in args:
    sc.cycles.samples=12;render('Ship_ThreeQuarter')
    aim(cam,(0,-22,1.468),(0,0,0),58)
    sc.frame_set(233);render('Ship_Broadside')
if 'detail' in args:
    aim(cam,(-3.147,-8.69,1.877),(-.45,-.56,-.685),51)
    sc.frame_set(149);render('DeckDetail')


