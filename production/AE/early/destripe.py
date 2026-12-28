"""flapping wings close to the lens: the shutter was sampled in a few steps and leaves parallel stripes. Where the fine detail runs in one direction only, average across it by about one stripe period."""
import numpy as np,cv2 as cv
G=lambda v,s:cv.GaussianBlur(v,(0,0),s)
def destripe(c):
    a=c[...,3]
    if a.max()<=0:return c,0*a
    y=np.sqrt(np.maximum(c[...,:3].sum(2),0)/3);h=G(y,.8)-G(y,3.5);gx,gy=cv.Sobel(h,5,1,0,scale=.125),cv.Sobel(h,5,0,1,scale=.125);s=7.
    xx,yy,xy=G(gx*gx,s),G(gy*gy,s),G(gx*gy,s);t=xx+yy;d=np.sqrt((xx-yy)**2+4*xy*xy);co=d/np.maximum(t,1e-9);th=.5*np.arctan2(2*xy,xx-yy)
    e=np.sqrt(t)/(G(y*(a>.02),s)+.02);w=np.clip((co-.72)/.12,0,1)*np.clip((e-.035)/.03,0,1);w=G(w.astype('f4'),4.);w=np.clip(w*1.4,0,1)*(G((a>.02).astype('f4'),6)>.02)
    X,Y=np.meshgrid(np.arange(c.shape[1],dtype='f4'),np.arange(c.shape[0],dtype='f4'));ux,uy=np.cos(th).astype('f4'),np.sin(th).astype('f4');r=0;sw=0
    for k in np.linspace(-6,6,13):
        g=np.exp(-.5*(k/2.9)**2);r=r+g*cv.remap(c.astype('f4'),X+ux*np.float32(k),Y+uy*np.float32(k),1);sw+=g
    return c*(1-w[...,None])+r/sw*w[...,None],w
if __name__=='__main__':
    import sys
    out=[]
    for f,x,y in((74,1240,700),(75,1400,720),(75,1580,760),(76,1560,720),(77,560,150),(85,900,300)):
        q=np.load(f'../life/v3/plates/A/flyF/npz/flyF_{f:04d}.npz');p=np.load(f'../life/v3/plates/A/flyB/npz/flyB_{f:04d}.npz');R=[]
        for v in(q,p):
            c=np.nan_to_num(v['rgba'].astype('f4'));o,w=destripe(c)
            for z in(c,o,np.dstack([w]*4)*.3):R.append(np.sqrt(np.clip(z[:,::-1][y:y+200,x:x+220,2::-1]*2,0,1)))
        out.append(np.hstack(R))
    cv.imwrite(sys.argv[1],(cv.resize(np.vstack(out),None,fx=1.8,fy=1.8,interpolation=3).clip(0,1)*255).astype('u1'))
