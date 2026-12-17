import tempfile
from pathlib import Path
import unittest
from drive.compare import compare
from drive.io_utils import save_json,replace_rows
from drive.task import FIELDS


class TestCompare(unittest.TestCase):
    def test_exact_intersection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            paths=[root/"state",root/"rgb"]
            for i,p in enumerate(paths):
                p.mkdir()
                save_json(p/"evaluation.json",dict(sensor=p.name,backend="airsim",steps=200))
                replace_rows(p/"evaluation.csv",[
                    dict(dict.fromkeys(FIELDS,0),backend="airsim",stage="challenge",policy="ppo",
                         step=200,success=i,collision=1-i,seed=seed)
                    for seed in [10000,10001+i]])
            result=compare(paths,root/"compare.html").read_text(encoding="utf-8")
            self.assertIn("共同测试场景 1 个",result)
            self.assertIn("结果不一致的种子 · 1",result)
            self.assertNotIn("10001",result)
            self.assertIn("10000",result)
            save_json(paths[0]/"evaluation.json",dict(sensor="state",backend="fast",steps=200))
            with self.assertRaises(ValueError):
                compare(paths,root/"bad.html")
