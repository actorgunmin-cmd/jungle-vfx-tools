"""Read a Blender multi-part EXR into rgba + depth (half float)."""
import numpy as np,OpenImageIO as oiio
def parts(fn):
    b=oiio.ImageInput.open(str(fn));out={};k=0
    while b.seek_subimage(k,0):
        n=list(b.spec().channelnames);px=np.asarray(b.read_image(k,0,0,len(n),oiio.FLOAT)).reshape(b.spec().height,b.spec().width,len(n))
        for j,x in enumerate(n):out[x]=px[...,j]
        k+=1
    b.close();return out
def load(fn):
    q=parts(fn);g=lambda e:next(v for k,v in q.items() if k.endswith(e))
    return np.stack([g('.Combined.'+c) for c in 'RGBA'],-1).astype('f2'),g('.Depth.Z').clip(0,900).astype('f2')
