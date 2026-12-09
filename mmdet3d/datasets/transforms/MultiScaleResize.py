from mmdet3d.datasets.transforms import Resize3D
from mmcv.transforms import TRANSFORMS
import random

@TRANSFORMS.register_module()  
class MultiScaleResize3D(Resize3D):
    def __init__(self, scale_options, keep_ratio=True, **kwargs):
        self.scale_options = scale_options
        self.keep_ratio = keep_ratio
        super().__init__(scale=scale_options[0], keep_ratio=keep_ratio, **kwargs)  # init with dummy scale

    def transform(self, results):
        chosen_scale = random.choice(self.scale_options)
        self.scale = chosen_scale
        #print(f"[MultiScaleResize3D] Applied scale: {chosen_scale}") #you can comment it, if you dont want to check which scales are applied. 
        return super().transform(results)
