"""Pure simulation and mocked RPC tests. No GUI, online downloads or learning."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from drive.bridge import AirSim, SETTINGS
from drive.__main__ import arguments
from drive.evaluation import rollout
from drive.io_utils import append_rows, save_json
from drive.panel import command,summary
from drive.task import Bicycle, Episode, State, layout, observe, controls, overlap, LENGTH, CENTER, HORIZON, STAGES, PRESETS
from drive.replay import render


class TestStreet(unittest.TestCase):
    def test_curriculum(self):
        for n,stage in enumerate(STAGES):
            cars=layout(stage,21)
            self.assertEqual(cars,layout(stage,21))
            self.assertEqual(sum(x<LENGTH for x,y in cars),n)
        self.assertNotEqual(layout("challenge",1),layout("challenge",2))
        for cfg in PRESETS.values():
            for n in cfg:
                self.assertEqual(n%2048,0)

    def test_geometry(self):
        s=State(x=10)
        self.assertTrue(overlap(s,(10,0)))
        self.assertFalse(overlap(s,(10,2.4)))
        self.assertFalse(overlap(s,(15,0)))
        self.assertTrue(overlap(State(10,0,1.57,0),(10,2.4)))
        self.assertEqual(controls((5,-.7)),(.52,0.,.7))

    def test_cannot_park_for_success(self):
        ep=Episode(Bicycle(),"fast","challenge",7)
        for _ in range(HORIZON):
            obs,r,done,trunc,row=ep.step([0.,-1.])
            self.assertTrue(all(-1<=x<=1 for x in obs))
        self.assertTrue(trunc)
        self.assertFalse(done or row["success"])
        self.assertEqual(row["completion"],0)

    def test_terminal_rules(self):
        for state,hit,outcome in [(State(112.,-1.),False,"success"),
                                  (State(112.,-1.),True,"collision"),(State(10.,4.),False,"offroad")]:
            env=Bicycle()
            ep=Episode(env,"fast","traffic",0)
            env.advance=lambda a: (state,hit)
            _,_,done,trunc,row=ep.step([0,0])
            self.assertTrue(done and not trunc)
            self.assertEqual(row[outcome],1)
            self.assertEqual(row["success"],int(outcome=="success"))

    def test_seed_replay(self):
        row,record=rollout(Bicycle(),"fast","challenge",10000,"rule",trace=True)
        self.assertEqual(row["success"],1)
        self.assertEqual(row["steps"]+1,len(record["frames"]))
        self.assertEqual(row,rollout(Bicycle(),"fast","challenge",10000,"rule")[0])
        self.assertEqual(rollout(Bicycle(),"fast","challenge",10000,"straight")[0]["collision"],1)
        with tempfile.TemporaryDirectory() as root,patch("drive.panel.RUNS",Path("runs")):
            p=Path(root)
            with patch("drive.panel.RUNS",p):
                sub=p/"sample"
                sub.mkdir()
                out=render(sub,record)
                self.assertIn("10000",out.read_text(encoding="utf-8"))
                append_rows(sub/"episodes.csv",[row])
                save_json(sub/"run.json",dict(sensor="state"))
                status=summary("sample")
                self.assertTrue(status["replay"])
                self.assertEqual(status["curve"][0]["success"],1)


class TestPanel(unittest.TestCase):
    def test_panel_arguments_match_cli(self):
        for task in ("train","resume","demo","evaluate","report","smoke"):
            args=command(dict(task=task,run="check_novel_42",policy="ppo",backend="airsim",sensor="rgb",
                              workers=4,episodes=4))
            parsed=arguments(args[4:])
            self.assertEqual(parsed.command,task)
            if task=="train":
                self.assertEqual((parsed.workers,parsed.sensor),(1,"rgb"))

    def test_panel_refuses_bad_input(self):
        for obj in (dict(task="train",run="../tmp"),dict(task="demo",backend="air;sim"),
                    dict(task="train",backend="fast",sensor="depth"),dict(task="exec")):
            with self.assertRaises(ValueError):
                command(obj)


class FakeRPC:
    def __init__(self):
        self.origins=json.loads(SETTINGS.read_text(encoding="utf-8"))["Vehicles"]
        self.calls=[]
        self.local={n:dict(x_val=0.,y_val=0.,z_val=0.) for n in self.origins}
        self.closed=False

    def __call__(self,name,*args):
        self.calls.append((name,args))
        if name=="listVehicles":
            return list(self.local)
        if name in ("isApiControlEnabled","simIsPaused"):
            return True
        if name=="simGetVehiclePose":
            return dict(position=dict(self.local[args[0]]))
        if name=="simGetObjectPose":
            obj=args[0]
            return {"position":dict(x_val=self.origins[obj]["X"]+self.local[obj]["x_val"],
                                    y_val=self.origins[obj]["Y"]+self.local[obj]["y_val"])}
        if name=="simSetVehiclePose":
            self.local[args[2]]=args[0]["position"]
        if name=="getCarState":
            return {"speed":0., "kinematics_estimated":dict(position=self.local["Ego"],
                        orientation=dict(w_val=1.,x_val=0.,y_val=0.,z_val=0.))}
        if name=="simGetCollisionInfo":
            return {"has_collided":False}

    def close(self):
        self.closed=True


class TestBridge(unittest.TestCase):
    def test_pipeline_to_airsim_rpc(self):
        from drive.pipeline import Pipeline
        from drive.ros2_adapter import make_publisher, decode
        from drive.interfaces import COMMAND_TOPIC
        rpc = FakeRPC()
        sim = AirSim(rpc)
        self.addCleanup(sim.close)
        ep = Episode(sim, "airsim", "challenge", 10000)
        messages = {}
        pipe = Pipeline("state", publish=make_publisher(messages.__setitem__))
        pipe.act(pipe.sense(ep), action=(-.5, -.3))
        received = decode(COMMAND_TOPIC, messages[COMMAND_TOPIC])
        ep.apply(received)
        control, name = [args for method, args in rpc.calls if method == "setCarControls"][-1]
        self.assertEqual(name, "Ego")
        self.assertEqual((control["steering"], control["throttle"], control["brake"]),
                         (-.26, 0., .3))
        previous = len(rpc.calls)
        with self.assertRaises(ValueError):
            ep.apply(received)
        self.assertEqual(len(rpc.calls), previous)

    def test_local_coordinates_and_brakes(self):
        rpc=FakeRPC()
        for origin in rpc.origins.values():
            self.assertTrue(set("XYZ")<=set(origin))
        sim=AirSim(rpc)
        sim.reset([(42,1.),(86,-2.)],31)
        self.assertEqual(rpc.local["Park1"]["x_val"],2.)
        self.assertEqual(rpc.local["Park2"]["y_val"],-2.)
        sim.advance([.5,-.2])
        calls=[a for n,a in rpc.calls if n=="setCarControls"]
        self.assertAlmostEqual(calls[-1][0]["brake"],.2)
        self.assertAlmostEqual(calls[-1][0]["steering"],.26)
        sim.close()
        self.assertTrue(rpc.closed)

    def test_camera_preprocessing(self):
        from PIL import Image
        from drive.sensors import decode_frame,preview
        png=io.BytesIO()
        Image.new("RGB",(24,16),(0,123,57)).save(png,format="PNG")
        frame=decode_frame({"image_data_uint8":png.getvalue()},"rgb")
        self.assertEqual(frame.shape,(3,64,96))
        self.assertEqual(list(frame[:,0,0]),[0,123,57])
        self.assertTrue(preview(frame).startswith("data:image/png;base64,"))
        depth=decode_frame(dict(width=2,height=1,image_data_float=[0.,60.]),"depth")
        self.assertEqual(depth.shape,(1,64,96))
        self.assertGreater(depth[0,0,0],depth[0,0,-1])

    def test_visual_model_has_no_coordinates(self):
        from drive.sensors import observation
        import numpy as np
        class Camera:
            def image(self,sensor):
                return np.zeros((3,64,96),np.uint8)
        class VisualEpisode:
            sim=Camera()
            s=State(25.,-1.5,.3,10.)
            prev=(.2,.8)
        inputs=observation(VisualEpisode(),"rgb")
        self.assertEqual(set(inputs),{"image","ego"})
        np.testing.assert_allclose(inputs["ego"],[.5,.2,.8])
