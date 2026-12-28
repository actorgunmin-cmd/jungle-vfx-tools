"""Camera-space rope and light anchors for the 07_3f 1080p plate. All coords top-left origin."""
import cv2 as c,numpy as np,csv
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
root=Path(__file__).resolve().parent
c.setNumThreads(2)
# every 10th frame, (rope x_0, x_269, approximate eyes x,y, anchor y) at 1/4 size
samples=np.array([
(206,181,244,127,173),(204,163,259,128,170),(197,147,276,126,165),
(211,141,288,122,159),(207,148,293,113,153),(219,144,302,104,144),
(215,132,298,116,141),(204,137,270,104,133),(211,135,281,105,128),
(198,131,255,105,126),(222,150,286,110,126),(217,155,289,102,116),
(246,162,322,73,111),(251,171,313,84,112),(252,185,326,116,119),
(277,202,349,133,122),(229,163,300,128,114),(215,151,266,122,107),
(180,128,223,111,104),(192,135,233,115,103),(186,134,244,107,100),
(182,113,257,108,99),(161,88,242,100,94),(165,94,250,108,93),
(165,99,233,111,96),(176,134,231,86,95),(184,133,233,80,94),
(157,90,217,95,88),(171,78,261,98,87),(198,108,297,120,94),
(233,158,277,138,105),(308,268,320,123,103),(304,265,337,128,104),
(251,187,299,142,109),(240,146,284,220,128),(174,95,266,221,125),(96,42,185,210,119)])
idx=np.minimum(np.arange(37)*10,359)
prior=PchipInterpolator(idx,samples)(np.arange(360))
def match(img,p):
    # Projective line detector: compare a thin bright body against its darker local surroundings
    # at many slopes and offsets, tolerant of crossing hands, foliage-colored screen and prop.
    b,g,r=c.split(c.resize(img,(480,270),interpolation=c.INTER_AREA).astype('float32'))
    bright=.5*r+.35*g+.15*b
    bright[(g>r+12)&(g>b+12)]=25
    prob=np.clip((bright-45)/125,0,1)
    mean=c.blur(prob,(9,1))
    score=1.6*mean-.6*(np.roll(mean,13,axis=1)+np.roll(mean,-13,axis=1))
    offsets=np.arange(-26,27,dtype=np.float32)
    ys=np.arange(0,270,2)
    t=ys/269.
    x0=p[0]+offsets[:,None]
    x1=p[1]+offsets[None,:]
    xs=x0[:,:,None]*(1-t)+x1[:,:,None]*t
    cost=score[ys,np.rint(xs).astype(int)].mean(-1)-((x0-p[0])**2+(x1-p[1])**2)*.00012
    ii,jj=np.unravel_index(cost.argmax(),cost.shape)
    return [x0[ii,0],x1[0,jj],cost[ii,jj]]
def run():
    cap=c.VideoCapture(str(root.parent/'Rope_Action_1080p_15s.mp4'))
    pos=[]; snaps={}
    for i,p in enumerate(prior):
        ok,f=cap.read();assert ok
        pos.append(match(f,p))
        if i%10==0 or i%10==5:snaps[i]=c.resize(f,(320,180),interpolation=c.INTER_AREA)
    pos=np.array(pos)
    print('low confidence',pos[:,2].min(),np.where(pos[:,2]<.15)[0])
    # Smooth only detector residuals; strong regularization when hidden by gun.
    pos[:,:2]=gaussian_filter1d(pos[:,:2],.78,axis=0)
    t=np.arange(360)
    eyex,eyey,ly=prior[:,2:].T*4
    top,bot=pos[:,:2].T*4+1.5
    lx=(top+(bot-top)*ly/1080)+54
    energy=np.interp(t,[0,95,145,164,180,205,226,235,275,320,359],[.62,.72,.76,.9,1,.98,.84,.72,.68,.75,.81])
    data=np.column_stack((t,top,bot,eyex,eyey,lx,ly,energy))
    np.savetxt(root/'rough.csv',data,delimiter=',',header='i,rope_top_x,rope_bottom_x,eye_x,eye_y,light_x,light_y,energy',comments='',fmt=['%d']+['%.4f']*7)
    for i,f in snaps.items():
        c.line(f,(round(top[i]/6),0),(round(bot[i]/6),179),(239,0,240),1)
        c.circle(f,(round(lx[i]/6),round(ly[i]/6)),14,(0,255,245),1)
        c.circle(f,(round(eyex[i]/6),round(eyey[i]/6)),4,(255,190,0),1)
        c.putText(f,str(i),(5,15),0,.46,(255,255,255))
    for j in range(3):
        part=list(snaps.values())[j*24:(j+1)*24]
        c.imwrite(str(root/f'anchor{j}.jpg'),np.vstack([np.hstack(part[k:k+4]) for k in range(0,24,4)]))
if __name__=='__main__':run()

