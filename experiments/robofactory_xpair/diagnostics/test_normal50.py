import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from normal50 import publish


class Normal50(unittest.TestCase):
    def test_publish_matched_splits(self):
        def outcome(root, seed):
            return dict(scene=seed, base=int(seed==1010), lift=1, both=int(seed==1000))
        with tempfile.TemporaryDirectory() as folder, patch('normal50.evaluate', outcome):
            root = Path(folder)
            for mode in ('base','lift','both'):
                (root/mode).mkdir()
                for seed in (1000,1010,1011):
                    if seed!=1011 or mode!='both':
                        (root/mode/f'{seed}_normal.log').touch()
            publish(root, root)
            report = (root/'report.md').read_text()
            self.assertIn('|1000–1049|2|1|2|1/0|1|1/1|', report)
            self.assertIn('|1010–1049|1|1|1|0/0|0|0/1|', report)
            self.assertIn('|1000–1009|1|0|1|1/0|1|1/0|', report)


if __name__=='__main__':
    unittest.main()
