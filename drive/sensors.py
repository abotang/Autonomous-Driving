"""Policy inputs. Image policies never receive world pose or obstacle coordinates."""
import base64
from io import BytesIO

import numpy as np
from PIL import Image

HEIGHT,WIDTH=64,96


def decode_frame(frame,sensor):
    if sensor=="rgb":
        data=bytes(frame["image_data_uint8"])
        with Image.open(BytesIO(data)) as img:
            image=img.convert("RGB").resize((WIDTH,HEIGHT),Image.Resampling.BILINEAR)
            return np.ascontiguousarray(np.asarray(image).transpose(2,0,1))
    if sensor!="depth":
        raise ValueError(sensor)
    depth=np.asarray(frame["image_data_float"],dtype=np.float32)
    if depth.size!=frame["width"]*frame["height"] or not np.isfinite(depth).any():
        raise RuntimeError("深度图尺寸不符或无可用像素")
    depth=np.nan_to_num(depth.reshape(frame["height"],frame["width"]),nan=60.,posinf=60.,neginf=60.)
    scaled=(255*(1-np.clip(depth/60.,0.,1.))).astype(np.uint8)
    return np.asarray(Image.fromarray(scaled).resize((WIDTH,HEIGHT)))[None,:,:].copy()


def picture(frame):
    if frame.shape[0]==1:
        return Image.fromarray(frame[0])
    return Image.fromarray(frame.transpose(1,2,0))


def preview(frame):
    stream=BytesIO()
    picture(frame).save(stream,format="PNG")
    return "data:image/png;base64,"+base64.b64encode(stream.getvalue()).decode("ascii")


def observation(ep,sensor):
    if sensor=="state":
        return np.asarray(ep.obs(),dtype=np.float32)
    image=ep.sim.image(sensor)
    ego=np.array([min(ep.s.v/20.,1.),*ep.prev],dtype=np.float32)
    return {"image":image,"ego":ego}


def spaces_for(sensor):
    from gymnasium import spaces
    from .task import OBS_SIZE
    if sensor=="state":
        return spaces.Box(-1.,1.,(OBS_SIZE,),dtype=np.float32)
    channels=3 if sensor=="rgb" else 1
    return spaces.Dict({"image":spaces.Box(0,255,(channels,HEIGHT,WIDTH),dtype=np.uint8),
                        "ego":spaces.Box(-1.,1.,(3,),dtype=np.float32)})
