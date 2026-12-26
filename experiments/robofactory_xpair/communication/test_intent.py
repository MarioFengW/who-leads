import unittest

import torch
from intent import DIM, Sender, Receiver


class MessageTest(unittest.TestCase):
    def test_channel_boundaries(self):
        torch.manual_seed(11)
        h = torch.randn(3,3,528)
        own = Sender.packet(h,torch.randn(3,13))
        peer = torch.randn_like(own)
        self.assertEqual(own.shape,(3,22))
        self.assertTrue(torch.equal(own[:,:8],h[:,-1,-16:-8]))
        self.assertTrue(torch.equal(own[:,8],(own[:,7]<0).float()))
        r = Receiver()
        mode = torch.arange(3)
        self.assertTrue(torch.equal(r(h,own,peer,mode),h.reshape(3,DIM)))
        torch.nn.init.normal_(r.net[-1].weight,std=.1)
        result = r(h,own,peer,mode)
        alternative = peer.clone()
        alternative[:,9:] += 1
        result2 = r(h,own,alternative,mode)
        self.assertTrue(torch.equal(result[:2],result2[:2]))
        self.assertFalse(torch.equal(result[2],result2[2]))
        result3 = r(h,own,peer+1,mode)
        self.assertTrue(torch.equal(result[0],result3[0]))
        self.assertFalse(torch.equal(result[1],result3[1]))


if __name__ == '__main__':
    unittest.main()
