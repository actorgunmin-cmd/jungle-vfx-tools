import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from prepare_key import blocks, prepare
from jungle import frames, slides, over, write_movie, audit


class TestWorkflow(unittest.TestCase):
    def test_blocks(self):
        items=list(blocks(360))
        self.assertEqual(len(items),12)
        self.assertEqual(items[0],(0,36,0,32))
        self.assertEqual(items[-1],(348,12,4,8))
        self.assertEqual([n for left,length,trim,keep in items
                          for n in range(left+trim,left+trim+keep)],list(range(360)))

    def test_comfy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for i in range(33):
                (root/f'{i:04d}.png').touch()
            prepare('plate.mp4',root,root/'out')
            def read(name):return json.loads((root/'out'/name).read_text(encoding='utf8'))
            api=read('000032.api.json')
            ui=read('000032.json')
            self.assertEqual([api[str(i)]['inputs']['value'] for i in range(2,6)],[28,5,4,1])
            self.assertEqual(api['18']['inputs']['batch_index'],0)
            self.assertEqual(next(n for n in ui['nodes'] if n['id']==10)['widgets_values'][0],
                             root.resolve().as_posix())
            self.assertEqual(api['1']['inputs']['file'],'plate.mp4')

    def test_edges(self):
        a=np.array([[[1.0,.5,.1,.25]]])
        b=a.copy()
        b[:,:,:3]*=b[:,:,3:]
        bg=np.full((1,1,3),.2)
        left=over(bg,a,'straight')
        self.assertTrue(np.allclose(left,[[[.4,.275,.175]]]))
        self.assertTrue(np.allclose(left,over(bg,b,'premultiplied')))
        self.assertTrue(np.allclose(bg,over(over(bg,a,'add'),a,'subtract')))

    def test_order(self):
        self.assertEqual(frames(0,360,'rotate',72),[*range(72,360),*range(72)])
        self.assertEqual(len(frames(0,360,'pov',72)),288)
        self.assertEqual(frames(0,4,'reverse',-1),[3,2,1,0])
        with self.assertRaises(ValueError):
            frames(0,20,'rotate',20)

    def test_slide_and_encode(self):
        a=np.zeros((72,128,3),dtype=np.float32)
        seq=list(slides([a,1-a],6,10))
        self.assertEqual(len(seq),26)
        self.assertTrue(np.all(seq[12][:,:60]==255))
        self.assertTrue(np.all(seq[12][:,68:]==0))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'test.mp4'
            self.assertEqual(write_movie(seq,path,24)['frames'],26)
            with self.assertRaises(ValueError):write_movie(seq,path,24)
            with self.assertRaises(ValueError):audit(path,24,25)

if __name__=='__main__':unittest.main()
