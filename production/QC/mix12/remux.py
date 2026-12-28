import av,sys,hashlib,shutil
from pathlib import Path
from fractions import Fraction
size=sys.argv[1]
parts=[Path('Jungle_'+a+'_'+size+'.mp4') for a in ['12s','Intro']]
out=Path(f'Jungle_POVFirst_{size}.mp4')
dst=Path('../../../Review/Jungle_Final/From_POV')/out
tmp=out.with_suffix('.partial.mp4')
assert not any(p.exists() for p in [out,tmp,dst])
n=0; packets=[]
with av.open(str(tmp),'w',options={'movflags':'+faststart'}) as mux:
 for part,fc in zip(parts,(288,72)):
  with av.open(str(part)) as f:
   v=f.streams.video[0]
   assert v.frames==fc and v.average_rate==24
   if n==0:
    target=mux.add_stream_from_template(v)
    extra=v.codec_context.extradata;tb=v.time_base
    target.time_base=tb
   assert extra==v.codec_context.extradata and tb==v.time_base
   shift=int(n/(24*tb))
   j=0
   for pkt in f.demux(v):
    if pkt.dts is None:continue
    if j==0:assert pkt.is_keyframe and pkt.pts==0,(j,pkt.pts)
    pkt.dts+=shift;pkt.pts+=shift
    packets.append(hashlib.sha256(bytes(pkt)).digest())
    pkt.stream=target;mux.mux(pkt);j+=1
   assert j==fc
   n+=j
assert n==360
with av.open(str(tmp)) as f:
 v=f.streams.video[0]
 assert v.frames==360 and v.average_rate==24 and v.duration*v.time_base==15
 assert [hashlib.sha256(bytes(pkt)).digest() for pkt in f.demux(v) if pkt.dts is not None]==packets
with av.open(str(tmp)) as f:
 v=f.streams.video[0];v.codec_context.thread_count=4;v.codec_context.thread_type='AUTO'
 for j,x in enumerate(f.decode(v)):
  assert not x.is_corrupt and x.pts*x.time_base==Fraction(j,24)
 assert j==359
tmp.rename(out)
print('stream copy, packet match, PTS, 360 frames verified',out,flush=True)
