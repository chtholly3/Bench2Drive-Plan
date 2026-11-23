"""Minimal real-data check: one frame through the shared pipeline and five adapters."""
import argparse
import numpy as np
from b2d_plan.scene_pipeline import MapStore,ScenePipeline
from b2d_plan.adapters import PlutoAdapter,DiffusionPlannerAdapter,InstructDriverAdapter,BEVMaskAdapter,BEVRGBAdapter,RasterMap

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--route',required=True)
p.add_argument('--map-cache',required=True)
p.add_argument('--raster-map',required=True)
p.add_argument('--frame',type=int,default=25)
a=p.parse_args()
m=MapStore.from_legacy_cache(a.map_cache)
s=ScenePipeline.from_directory(a.route,m)
r=s.frame(a.frame,include_targets=True)
def finite(x):
 if isinstance(x,dict):
  for v in x.values():finite(v)
 elif isinstance(x,(list,tuple)):
  for v in x:finite(v)
 elif isinstance(x,np.ndarray) and x.dtype.kind in 'fc':assert np.isfinite(x).all()
with RasterMap(a.raster_map) as rm:
 for adapter in [PlutoAdapter(),DiffusionPlannerAdapter(),InstructDriverAdapter(),
                 BEVMaskAdapter(rm,stationary_policy='full_log'),BEVRGBAdapter(rm,stationary_policy='full_log')]:
  out=adapter(r);finite(out['inputs']);finite(out['targets'])
  if isinstance(adapter,PlutoAdapter):
   native=adapter.training_features(out)
   assert native['agent']['position'].shape[1]==101
  print(type(adapter).__name__,'OK')
