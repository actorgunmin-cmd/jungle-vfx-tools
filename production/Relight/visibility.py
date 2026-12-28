from track import *
def measure(im,a,b,y):
    yy=np.arange(6,1079,6,dtype='float32')
    xx=(a+(b-a)*yy/1080).astype('float32')
    x=np.arange(-76,77,dtype='float32')
    strip=c.remap(im,xx[:,None]+x,np.broadcast_to(yy[:,None],(len(yy),len(x))).copy(),c.INTER_LINEAR)
    B,G,R=c.split(strip.astype('float32'))
    lum=.3*R+.5*G+.2*B
    sat=np.clip(1-(G-R-3)/24,0,1)*np.clip((B-19)/55,0,1)
    bright=np.clip((lum-50)/75,0,1)*sat
    filt=c.blur(bright,(35,3))
    center=filt[:,51:102]
    score=center-.55*(filt[:,9:60]+filt[:,93:144])-.00048*x[51:102]**2
    dx=score.argmax(1)-25.
    good=score.max(1)
    weight=(np.clip(good,0,1)**3)*np.exp(-.5*((yy-y)/230.)**2)
    offset=np.sum(weight*dx)/max(np.sum(weight),.001)
    rel=yy-y
    conf=np.clip(1.9*good,0,1)
    def local(a,b):return conf[(rel>=a)&(rel<=b)].mean()
    return [offset,local(-135,-55),local(-54,54),local(55,135),local(135,185)]
def runlocal():
    base=np.loadtxt(root/'rough.csv',delimiter=',',skiprows=1)
    cap=c.VideoCapture(str(root.parent/'Rope_Action_1080p_15s.mp4'))
    measures=[]
    for i,row in enumerate(base):
        ok,im=cap.read(); assert ok
        measures.append(measure(im,row[1],row[2],row[6]))
    measures=np.array(measures)
    dx=gaussian_filter1d(measures[:,0],1.4)
    print('offsets',dx.min(),dx.max(),np.percentile(dx,[5,50,95]))
    base[:,[1,2,5]]+=dx[:,None]
    data=np.column_stack((base,measures[:,1:]))
    np.savetxt(root/'track.csv',data,delimiter=',',header='i,rope_top_x,rope_bottom_x,eye_x,eye_y,light_x,light_y,energy,visible_upper,visible_core,visible_lower,visible_tail',comments='',fmt=['%d']+['%.4f']*11)
    for i in range(132,229,2):
        print(i,' '.join('%.2f'%j for j in data[i,8:]))
if __name__=='__main__':runlocal()
