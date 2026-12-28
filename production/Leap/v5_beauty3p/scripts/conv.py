import sys; sys.dont_write_bytecode=True
import bpy,numpy as np
from pathlib import Path
def conv(p):
    m=bpy.data.images.load(str(p),check_existing=False); w,h=m.size; a=np.empty(w*h*4,'f'); m.pixels.foreach_get(a); bpy.data.images.remove(m)
    np.save(Path(p).with_suffix('.npy'),a.reshape(h,w,4)[::-1].astype('f2'))      # premultiplied linear RGBA
if __name__=='__main__':
    for p in Path(sys.argv[-1]).glob('0*.exr'): conv(p)
