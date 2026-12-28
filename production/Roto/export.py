from refine import *
def export():
    for start in range(0,360,36):
        end=start+36
        for wait in range(180):
            if (d/f'raw/{end-1:04d}.png').is_file():break
            time.sleep(2)
        else: raise TimeoutError('Missing VideoMaMa outputs for %s' % start)
        time.sleep(.3)
        process(start,end)
    print('All outputs written.')
if __name__=='__main__': export()
