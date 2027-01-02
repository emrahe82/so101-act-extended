import unittest
from types import SimpleNamespace
from so101_act.rollout_rgb import fresh_pair

class Camera(unittest.TestCase):
    def setUp(self):
        self.x=SimpleNamespace(latest=(1,0,.985,'x'),error=None)
        self.w=SimpleNamespace(latest=(.8363,'old'),error=None)
        self.t=1.
        self.reset=[]
    def run_pair(self, recover=False):
        def pause(dt):
            self.t+=dt
            if recover and self.t>1.010:
                self.w.latest=(self.t,'new')
        return fresh_pair(self.x,self.w,lambda:self.reset.append(1),lambda:self.t,pause)
    def test_recover(self):
        self.assertEqual(self.run_pair(True)[2][1],'new')
        self.assertEqual(self.reset,[1])
    def test_timeout(self):
        with self.assertRaises(RuntimeError): self.run_pair()
        self.assertFalse(self.reset)
    def test_error(self):
        self.w.error='lost'
        with self.assertRaises(RuntimeError): self.run_pair(True)
        self.assertEqual(self.t,1.)
    def test_normal(self):
        self.w.latest=(.99,'ok')
        self.assertEqual(self.run_pair()[2][1],'ok')
        self.assertFalse(self.reset)

    def test_logged_delays(self):
        for dx,dw in [(.1167,.0205),(.0066,.2023),(.1167,.2023)]:
            self.setUp()
            self.x.latest=(1,0,1-dx,'old')
            self.w.latest=(1-dw,'old')
            def update(dt):
                self.t+=dt
                if self.t>=1.040:
                    self.x.latest=(2,0,self.t,'fresh')
                    self.w.latest=(self.t,'fresh')
            result=fresh_pair(self.x,self.w,lambda:self.reset.append(1),lambda:self.t,update)
            self.assertEqual((result[1],result[2][1]),('fresh','fresh'))
            self.assertEqual(self.reset,[1])

    def test_scene_fault(self):
        self.x.latest=(1,0,.8833,'old')
        self.w.latest=(.98,'ok')
        with self.assertRaises(RuntimeError): self.run_pair()
        self.assertFalse(self.reset)
    def test_late_wrist(self):
        self.w.latest=(.84,'old')
        def update(dt):
            self.t+=dt
            if self.t>=1.070: self.w.latest=(self.t,'fresh')
        self.assertEqual(fresh_pair(self.x,self.w,lambda:None,lambda:self.t,update)[2][1],'fresh')
