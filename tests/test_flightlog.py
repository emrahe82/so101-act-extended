import json, tempfile, unittest, zipfile
from types import SimpleNamespace
from so101_act.flightlog import Log,clock

class TestTrace(unittest.TestCase):
    def test_trace(self):
        with tempfile.TemporaryDirectory() as root:
            with Log(root) as log:
                t=clock()
                def source():
                    yield (1,1000,t,object())
                    yield (3,45000,t+.044,object())
                rows=list(log.capture(source)())
                self.assertEqual(len(rows),2)
                log.timed(lambda a:a,'send')({'a.pos':3})
                x=SimpleNamespace(latest=rows[-1])
                w=SimpleNamespace(latest=(t,object()))
                def read(x,w,discard):
                    discard()
                    return x.latest[2],x.latest[3],w.latest
                log.pairs(read)(x,w,lambda:None)
            with zipfile.ZipFile(log.path.with_suffix('.zip')) as z:
                r=[json.loads(line) for line in z.read('events.jsonl').splitlines()]
                self.assertEqual(r[1]['id_delta'],2)
                self.assertEqual(r[1]['device_ms'],44)
                self.assertEqual(r[2]['positions']['a.pos'],3)
                self.assertEqual(r[-1]['event'],'pair')
    def test_fault(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(RuntimeError,'timeout'):
                with Log(root) as log:
                    def fail(*a): raise RuntimeError('timeout')
                    device=SimpleNamespace(latest=None)
                    log.pairs(fail)(device,device,None)
            self.assertIn('camera_fault',(log.path/'summary.txt').read_text())
