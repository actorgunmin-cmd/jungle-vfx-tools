"""Fast silhouette check: polygon rasterisation of the animated leaves at any frame, against actor mattes."""
import sys,cv2 as c
from measure import *
from geom import *
def fill(i,z=1):
    im=np.zeros((1080//z,1920//z),'u1');col=np.full((1080//z,1920//z,3),60,'u1');order=[]
    for k,l in enumerate(LEAVES):
        nu,nv,u,v=l.grid();m=motion(l)[i];P=l.pos(u,v,m);xy,d=project(P,i);q,_=project(l.pet,i);order.append((d.mean(),k,xy.reshape(nu,nv,2)/z,q/z))
    for _,k,xy,q in sorted(order,key=lambda a:-a[0]):
        b=np.vstack([xy[:,0],xy[::-1,-1]]);mm=np.zeros_like(im)
        for s in range(0,xy.shape[0]-1,3):
            e=min(s+3,xy.shape[0]-1);c.fillPoly(mm,[np.vstack([xy[s],xy[e][::-1]]).round().astype('i4')],1)
        c.polylines(mm,[q.round().astype('i4')],False,1,max(1,18//z));im|=mm;col[mm>0]=[(60,150,60),(90,200,60),(150,110,40),(60,170,150),(70,120,190),(140,80,140)][k%6]
        n=xy.shape[1]//2;c.polylines(col,[xy[:,n].round().astype('i4')],False,(230,255,230),max(1,3//z))
    return im,col
if __name__=='__main__':
    out=[]
    for i in (map(int,sys.argv[1:]) if sys.argv[1:] else (0,70,180,194,199,214,240,262,276,288,291,294,297,309,330,359)):
        im,col=fill(i,2);p=read(i,'AE/lit')[::2,::2,3]/255.;a=mask(old(i))[::2,::2]/255.
        print(i,'old/new px',int(a.sum()*4),int(im.sum()*4),'ratio',round(float(im.sum()/max(a.sum(),1)),3),'occl old/new',round(float((a*p).sum()/p.sum()),4),round(float((im*p).sum()/p.sum()),4))
        b=read(i,'AE/lit')[::2,::2,:3]*p[...,None]+60*(1-p[...,None]);f=np.where(im[...,None]>0,.75*col+.25*b,b).astype('u1');cc,_=c.findContours((a>.5).astype('u1'),0,1);c.drawContours(f,cc,-1,(60,60,255),2);c.putText(f,str(i),(12,40),0,1.2,(80,255,255),2);out.append(c.resize(f,(480,270),interpolation=c.INTER_AREA))
    while len(out)%4:out.append(out[-1]*0)
    c.imwrite('layout.jpg',np.vstack([np.hstack(out[k:k+4])for k in range(0,len(out),4)]))
