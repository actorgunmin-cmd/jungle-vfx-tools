"""cryptomatte object id: murmur3_32 of the name -> float32"""
import struct,numpy as np
def fid(name):
    k=name.encode(); M=0xffffffff; h=0; rot=lambda x,r:((x<<r)|(x>>(32-r)))&M; n=len(k)//4
    for q in struct.unpack('<%dI'%n,k[:4*n]): q=q*0xcc9e2d51&M; q=rot(q,15)*0x1b873593&M; h=(rot(h^q,13)*5+0xe6546b64)&M
    t=int.from_bytes(k[4*n:],'little')
    if len(k)&3: t=t*0xcc9e2d51&M; h^=rot(t,15)*0x1b873593&M
    h^=len(k); h^=h>>16; h=h*0x85ebca6b&M; h^=h>>13; h=h*0xc2b2ae35&M; h^=h>>16
    e=h>>23&255
    if e in(0,255): h^=1<<23
    return struct.unpack('<f',struct.pack('<I',h))[0]
