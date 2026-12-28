import json,urllib.request,time
def post(p,graph):
    r=urllib.request.Request(f'http://127.0.0.1:{p}/api/prompt',json.dumps({'prompt':graph}).encode(),{'Content-Type':'application/json'})
    try:return json.load(urllib.request.urlopen(r,timeout=30))
    except urllib.error.HTTPError as e:return {'error':e.read().decode()[:3000]}
def wait(p,i,limit=100):
    t=time.time()
    while time.time()-t<limit:
        h=json.load(urllib.request.urlopen(f'http://127.0.0.1:{p}/api/history/{i}',timeout=20))
        if i in h:return h[i]
        time.sleep(.5)
    raise SystemExit('still running '+i)
