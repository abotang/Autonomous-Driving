"""Offline report checks. Only synthetic CSV rows are used."""
import json
import tempfile
import unittest
from pathlib import Path

from drive.io_utils import replace_rows, save_json
from drive.report import build_report


def row(seed=10000, policy="ppo", success=1, **values):
    fields = dict(step=100, stage="challenge", policy=policy, seed=seed, steps=30,
                  success=success, collision=1-success, offroad=0, timeout=0,
                  completion=1 if success else .35, mean_speed_kmh=24.5,
                  cost=1-success, backend="fast")
    fields["return"] = 20 if success else -10
    return {**fields, **values}


class ReportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(folder.cleanup)
        self.run = Path(folder.name) / "实验 & first"

    def render(self):
        file = build_report(self.run)
        self.assertEqual(file, self.run / "report.html")
        return file.read_text(encoding="utf-8")

    def test_empty_and_escaped(self):
        page = self.render()
        self.assertIn("实验 &amp; first", page)
        self.assertIn("暂无训练记录", page)
        self.assertIn("尚未评测", page)
        self.assertNotIn("https://", page)
        self.assertNotIn("http://", page)

    def test_window_and_stage_reset(self):
        rows = [row(step=i, success=int(i != 0), stage="basics") for i in range(51)]
        rows.append(row(step=51, success=0))
        replace_rows(self.run / "episodes.csv", rows)
        page = self.render()
        data = json.loads(page.split('id="data">')[1].split("</script>")[0])
        self.assertEqual(data[0]["points"][49][:4], [49, .98, .02, 19.4])
        self.assertEqual(data[0]["points"][50], [50, 1, 0, 20, 1])
        self.assertEqual(data[1]["points"], [[51, 0, 1, -10, .35]])
        self.assertIn("尚未评测", page)

    def test_paired_seeds_last_record_and_replay(self):
        rows = [row(), row(success=0), row(seed=10001), row(policy="rule")]
        replace_rows(self.run / "evaluation.csv", rows)
        page = self.render()
        self.assertIn("共同的 <b>1</b>", page)
        self.assertIn('<th>PPO</th>\n            <td class="good">0.0%</td>', page)
        self.assertIn('class="good">100.0%', page)
        self.assertIn("--stage challenge --policy ppo --seed 10000 --backend fast", page)
        self.assertNotIn("--seed 10001", page)
        self.assertIn("暂无训练记录", page)

    def test_backend_separation_and_checkpoint(self):
        replace_rows(self.run / "evaluation.csv", [row(success=0, backend="airsim"), row()])
        save_json(self.run / "evaluation.json", dict(backend="airsim", checkpoint="latest.zip",
                                                     sha256="1"*64))
        page = self.render()
        self.assertIn("--backend airsim --checkpoint latest", page)
        self.assertIn("1"*64, page)
        self.assertIn("快训成绩不能代表 AirSim 表现", page)
        self.assertEqual(page.count("共同的 <b>1</b>"), 2)

    def test_disjoint_and_bad_records(self):
        replace_rows(self.run / "evaluation.csv", [
            row(), row(10001, "straight"), row(policy="</script>"), row(completion="nan")])
        page = self.render()
        self.assertIn("没有共同种子", page)
        self.assertIn("无效记录 2 条", page)
        self.assertNotIn('data-policy="</script>', page)


if __name__ == "__main__":
    unittest.main()
