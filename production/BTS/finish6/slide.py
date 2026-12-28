"""Breakdown slides, locked work/plate wipes. Everything under footage is from the captured work or registered production passes."""
import pathlib
src=pathlib.Path('BTS/finish6/byView.py')
exec(compile(src.read_text(encoding='utf8').split("if __name__=='__main__':")[0],str(src),'exec'),globals())
def slide(a,b,t):
    # An opaque travelling edge. No temporal mix, no sliding either plate out of register.
    if t>=1: return b
    if t<=0: return a
    x=round(W*(.72*t+.28*sm(t)))
    q=a.copy()
    q[:,:x]=b[:,:x]
    q[:,x-3:x+3]//=3
    q[:,x-1:x+2]=(244,246,245)
    assert np.array_equal(q[:,:x-3],b[:,:x-3]) and np.array_equal(q[:,x+3:],a[:,x+3:])
    return q
def build(images,steps):
    prev=images[0]
    for ix,(a,(n,hold)) in enumerate(zip(images,steps)):
        w=min(n,6)
        for k in range(w):yield slide(prev,a,(k+1)/w),'wipe',ix
        for k in range(hold+n-w):yield a,'passes',ix
        prev=a
def align(src,dest,x,y,w,span=18,blend=8):
    frames=list(src)
    steps=max(6,blend)
    run=len(frames)+blend-steps
    for j,(a,p,t) in enumerate(frames[:run]):
        u=sm((j-4)/max(run-6,1))
        if u>0:a=crop(a,u*x,u*y,W+(w-W)*u)
        yield a,p,t
    for k in range(steps):yield slide(a,dest,(k+1)/steps),'window/plate wipe',k
if sys.argv[1]=='3':encode(first(),'bts3_slide')
