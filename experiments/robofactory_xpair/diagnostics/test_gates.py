import unittest
from gates import Gate


class Tests(unittest.TestCase):
    def test_fixed(self):
        g = Gate('fixed')
        moves = [g.choose(i, None, None, None, [x,1])[0] for i,x in enumerate([1,.7,1,1,1,1,1,.1,.1])]
        self.assertEqual(moves, ['pass']+['freeze']*6+['pass']*2)

    def test_grasp(self):
        g = Gate('grasp')
        def call(dist):
            return g.choose(0, dist, [.08,.08], [1,1], [.6,1])
        self.assertEqual(call([.01,.1]), ['freeze','open'])
        self.assertEqual(call([.02,.02]), ['pass']*2)
        self.assertEqual(call([.02,.1]), ['pass']*2)

    def test_lift(self):
        for mode in ['both','lift']:
            g = Gate(mode)
            self.assertEqual(g.choose(1,[.01,.02],[.02,.01],[0,-.9],[0,-1]),['pass','clamp'])
            self.assertEqual(g.choose(2,[.01,.02],[.01,.01],[-.8,-1],[-1,-1]),['pass','pass'])

    def test_timeout(self):
        g = Gate('both')
        for i in range(100):
            g.choose(i,[.01,.2],[.01,.08],[-1,1],[-1,1])
        self.assertEqual(g.waits,dict(grasp=48,lift=48,fixed=0))


if __name__ == '__main__':
    unittest.main()
