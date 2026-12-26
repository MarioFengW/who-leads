import unittest
import torch
from channel import BITS, Channel, compress


class TestChannel(unittest.TestCase):
    def simulate(self,mode,grips):
        c = Channel(mode,1000,[dict(length=8)]*2)
        levels = []
        for g in grips:
            x = torch.zeros(1,22)
            x[0,7] = g
            levels.append([c.receive(i,x if i==0 else torch.ones_like(x),x)[0] for i in range(2)])
        return c,levels

    def test_direction(self):
        for m,expected in [('0to1',[0,2]),('1to0',[2,0]),('self',[0,0]),('full',[2,2])]:
            c,levels = self.simulate(m,[1])
            self.assertEqual(levels,[expected])
            self.assertEqual(c.bits,[352*x for x in expected])

    def test_causal(self):
        grips = [1,.6,.2,-.2,-1,-.4,.3,.7,1,1]
        for name,t in [('closing',1),('closed',3),('release',6)]:
            c,on = self.simulate('only_'+name,grips)
            _,off = self.simulate('mute_'+name,grips)
            self.assertEqual(c.starts,[t,None])
            self.assertEqual(c.received,[3,0])
            self.assertEqual([x[0] for x in on],[2*int(t<=k<t+3) for k in range(len(grips))])
            self.assertTrue(all(a+b==2 for a,b in zip(sum(on,[]),sum(off,[]))))
        c,_ = self.simulate('only_random',grips)
        self.assertEqual(c.received,[3,3])

    def test_bits(self):
        for b in BITS:
            books = [{b:(torch.ones(22),torch.randn(2**b,22))} for _ in range(2)]
            c = Channel('bits'+str(b),42,books)
            for i in range(2):
                peer = books[1-i][b][1][-1:]
                x = peer+.0001
                level,out = c.receive(i,torch.zeros_like(x),x)
                self.assertEqual(level,2)
                self.assertTrue(torch.equal(out,peer))
                self.assertEqual(compress(x,books[1-i][b])[1].item(),2**b-1)
            self.assertEqual(c.bits,[b,b])
