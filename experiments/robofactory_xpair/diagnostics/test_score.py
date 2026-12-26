import contextlib
import io
import unittest
from score import table


class PairedScore(unittest.TestCase):
    def test_recovery_denominators(self):
        records = {}
        # normal, delay, controlled normal, controlled delay
        for i, cases in enumerate([(1,0,1,1),(1,0,0,1),(0,0,1,1),(1,1,1,0),(1,0,1,0)]):
            for (c,m),ok in zip([('normal','base'),('late','base'),('normal','lift'),('late','lift')],cases):
                records[1000+i,c,m] = dict(ok=ok,grasp=0,lift=1,fixed=0)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            table(records)
        self.assertIn('|late|lift|1/5|3/5|3|1|2/3|5/5|',buf.getvalue())
        self.assertIn('recovered and retained 1/3 [1000]. Normal losses [1001]',buf.getvalue())
        self.assertIn('|normal|lift|4/5|4/5|1|1|',buf.getvalue())


if __name__=='__main__':
    unittest.main()
