from pathlib import Path
src1=Path('BTS/finish6/slide.py')
exec(compile(src1.read_text(encoding='utf8'),str(src1),'exec'),globals())
def setview():
    p=B/'finish6/layoutPastel.mp4'
    info=json.loads((B/'recordings/log/layoutPastel.json').read_text())
    assert info['source_sha1_before']==info['source_sha1_after'] and not info['hit_limit'] and not info['encode_error']
    yield from sample(p,1.24,6.06,26)
    yield from sample(p,6.95,10.12,16)
    arr=[i for i,_,_ in seq(p,[11.8,14.42,16.96,20.53])]
    yield from build(arr,[(0,5),(5,4),(5,4),(5,4)])
liveposes=poses
def poses(k,g,n,begin=0,end=-1):
    if k=='gunF2' and g in ('clay','wire'):
        k='gunPastel'
        info=json.loads((A/'log/gunPastel.json').read_text())
        assert info['source_sha1_before']==info['source_sha1_after'] and not info['hit_limit'] and not info['encode_error']
    yield from liveposes(k,g,n,begin,end)
encode(second(),'bts1_pastel_slide')
