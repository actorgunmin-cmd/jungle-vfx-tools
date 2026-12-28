"""minimal OpenEXR scanline reader (none/zips/zip, single or multipart) -> {channel: float32 array}"""
import struct,zlib,numpy as np
def read(p):
    b=open(p,'rb').read(); fl=struct.unpack_from('<i',b,4)[0]; mp=bool(fl&0x1000); q=8; HS=[]
    while True:
        H={}
        while b[q]:
            e=b.index(0,q); n=b[q:e].decode(); f=b.index(0,e+1); z,=struct.unpack_from('<i',b,f+1); H[n]=b[f+5:f+5+z]; q=f+5+z
        q+=1; HS.append(H)
        if not mp: break
        if b[q]==0: q+=1; break
    out={}; P=[]
    for H in HS:
        C=[]; c=H['channels']; k=0
        while c[k]: e=c.index(0,k); C.append((c[k:e].decode(),struct.unpack_from('<i',c,e+1)[0])); k=e+17
        x0,y0,x1,y1=struct.unpack('<4i',H['dataWindow']); w,h=x1-x0+1,y1-y0+1; cp=H['compression'][0]; L={0:1,2:1,3:16}[cp]; n=(h+L-1)//L; P.append((C,y0,w,h,cp,L,struct.unpack_from('<%dQ'%n,b,q),H.get('name',b'').decode())); q+=8*n
    ty={0:'<u4',1:'<f2',2:'<f4'}
    for C,y0,w,h,cp,L,T,nm in P:
        bp=sum({0:4,1:2,2:4}[t] for _,t in C)*w; O={n:np.empty((h,w),'f') for n,_ in C}
        for o in T:
            o+=4*mp; y,z=struct.unpack_from('<2i',b,o); y-=y0; m=min(L,h-y); d=b[o+8:o+8+z]
            if cp and z<bp*m:
                a=np.frombuffer(zlib.decompress(d),np.uint8).astype('i8'); a[1:]-=128; a=np.cumsum(a).astype(np.uint8); r=np.empty_like(a); s=(len(a)+1)//2; r[::2]=a[:s]; r[1::2]=a[s:]; d=r.tobytes()
            k=0
            for r in range(y,y+m):
                for n,t in C: v=np.frombuffer(d,ty[t],w,k); O[n][r]=v; k+=v.nbytes
        for n,v in O.items(): out[n if '.' in n else nm+'.'+n]=v
    return out
