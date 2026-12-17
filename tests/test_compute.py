"""Offline device selection and command wiring, with no PyTorch or GPU required."""
import io
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from drive import __main__ as cli
from drive import compute, panel


def fake_torch(hip="7.0", adapters=(), available=True):
    cuda = Mock()
    cuda.is_available.return_value = available
    cuda.device_count.return_value = len(adapters)
    cuda.get_device_properties.side_effect = adapters.__getitem__
    return SimpleNamespace(version=SimpleNamespace(hip=hip), __version__="mock",
                           cuda=cuda, set_num_threads=Mock())


class TestCompute(unittest.TestCase):
    def test_rocm_refuses_non_hip_build_even_with_cuda(self):
        torch = fake_torch(hip=None, adapters=[SimpleNamespace(name="CUDA", total_memory=2**34)])
        with self.assertRaisesRegex(RuntimeError, "HIP"):
            compute.resolve_device("rocm", torch)
        torch.cuda.set_device.assert_not_called()

    def test_rocm_never_falls_back_when_no_gpu(self):
        for available in (False, True):
            with self.subTest(available=available):
                torch = fake_torch(available=available)
                with self.assertRaisesRegex(RuntimeError, "GPU"):
                    compute.resolve_device("rocm", torch)
                torch.cuda.set_device.assert_not_called()
                self.assertEqual(compute.resolve_device("auto", torch)["device"], "cpu")

    def test_prefer_gre_over_integrated_gpu_even_with_larger_shared_memory(self):
        adapters = [
            SimpleNamespace(name="AMD Radeon Graphics", total_memory=24 * 2**30),
            SimpleNamespace(name="AMD Radeon RX 9070 GRE", total_memory=12 * 2**30,
                            gcnArchName="gfx1201"),
        ]
        for mode in ("auto", "rocm"):
            with self.subTest(mode=mode):
                torch = fake_torch(adapters=adapters)
                result = compute.resolve_device(mode, torch)
                torch.cuda.set_device.assert_called_once_with(1)
                self.assertEqual(result["requested"], mode)
                self.assertEqual((result["backend"], result["device"]), ("rocm", "cuda:1"))
                self.assertEqual(result["name"], adapters[1].name)
                self.assertEqual(result["vram_gib"], 12)
                self.assertEqual(result["hip"], torch.version.hip)

    def test_auto_can_use_cuda_without_hip(self):
        torch = fake_torch(hip=None, adapters=[SimpleNamespace(name="GPU", total_memory=8 * 2**30)])
        result = compute.resolve_device("auto", torch)
        self.assertEqual((result["backend"], result["device"]), ("cuda", "cuda:0"))
        torch.cuda.set_device.assert_called_once_with(0)

    def test_cpu_skips_gpu_discovery(self):
        torch = fake_torch()
        result = compute.resolve_device("cpu", torch)
        self.assertEqual((result["backend"], result["device"]), ("cpu", "cpu"))
        self.assertEqual(torch.cuda.mock_calls, [])

    def test_policy_requires_every_parameter_on_the_selected_adapter(self):
        model = Mock()
        info = dict(device="cuda:1", backend="rocm")
        for devices in (["cpu"], ["cuda:0"], ["cuda:1", "cpu"], []):
            with self.subTest(devices=devices):
                model.policy.parameters.return_value = [SimpleNamespace(device=d) for d in devices]
                with self.assertRaisesRegex(RuntimeError, "cuda:1"):
                    compute.check_policy(model, info)
        model.policy.parameters.return_value = [SimpleNamespace(device="cuda:1") for _ in range(2)]
        with patch("sys.stdout", new_callable=io.StringIO):
            compute.check_policy(model, info)


class TestDeviceOptions(unittest.TestCase):
    def test_launcher_defaults(self):
        with patch.dict(os.environ):
            os.environ.pop("ROADLAB_DEVICE", None)
            for folder, expected in ((".venv-rocm", "rocm"), (".venv", "auto")):
                with self.subTest(folder=folder), patch.object(sys, "prefix", folder):
                    self.assertEqual(compute.default_device(), expected)
                    self.assertEqual(cli.arguments(["doctor"]).device, expected)
            os.environ["ROADLAB_DEVICE"] = "cpu"
            with patch.object(sys, "prefix", ".venv-rocm"):
                self.assertEqual(cli.arguments(["doctor"]).device, "cpu")

    @patch.dict(os.environ, ROADLAB_DEVICE="rocm")
    @patch("drive.panel.folder")
    def test_panel_commands_round_trip_through_cli(self, folder):
        (folder.return_value / "run.json").exists.return_value = False
        for task in ("train", "resume", "smoke", "evaluate", "demo"):
            for device in (None, "cpu", "auto", "rocm"):
                with self.subTest(task=task, device=device):
                    data = dict(task=task, run="test", backend="airsim", sensor="rgb", workers=4)
                    if device is not None:
                        data["device"] = device
                    argv = panel.command(data)
                    self.assertIn("--device", argv)
                    parsed = cli.arguments(argv[4:])
                    self.assertEqual(parsed.device, device or "rocm")
                    if task == "train":
                        self.assertEqual((parsed.workers, parsed.sensor), (1, "rgb"))
        self.assertNotIn("--device", panel.command(dict(task="report", device="rocm")))

    @patch.dict(os.environ, ROADLAB_DEVICE="rocm")
    @patch("drive.panel.RUNS")
    def test_panel_exposes_default_separately_from_previous_hardware(self, runs):
        runs.resolve.return_value = (runs / "demo").resolve.return_value.parent
        previous = dict(requested="auto", backend="cpu", device="cpu", name="CPU")
        with patch("drive.panel.read_json", side_effect=[dict(compute=previous), {}]), \
                patch("drive.panel.csv_rows", return_value=[]):
            status = panel.summary("demo")
        self.assertEqual(status["default_device"], "rocm")
        self.assertEqual(status["compute"], previous)

    def test_invalid_device_is_rejected(self):
        with self.assertRaises(ValueError):
            compute.resolve_device("gpu", fake_torch())
        with self.assertRaises(ValueError):
            panel.command(dict(task="demo", device="gpu"))
        with patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit) as err:
            cli.arguments(["train", "--device", "gpu"])
        self.assertEqual(err.exception.code, 2)

    def test_doctor_uses_requested_device_without_starting_simulation(self):
        torch = fake_torch()
        with patch.dict(sys.modules, torch=torch), patch.dict(os.environ), \
                patch.object(sys, "argv", ["drive", "doctor", "--device", "cpu"]), \
                patch("drive.compute.announce") as announce, patch("drive.compute.doctor") as doctor:
            cli.main()
        doctor.assert_called_once_with(torch, announce.call_args.args[0])
        self.assertEqual(doctor.call_args.args[1]["requested"], "cpu")


if __name__ == "__main__":
    unittest.main()
