from .pluto import PlutoAdapter
from .diffusion import DiffusionPlannerAdapter
from .instructdriver import InstructDriverAdapter
from .raster import BEVMaskAdapter, BEVRGBAdapter, RasterMap

__all__ = ['PlutoAdapter','DiffusionPlannerAdapter','InstructDriverAdapter',
           'BEVMaskAdapter','BEVRGBAdapter','RasterMap']

from .registry import AdapterContext, register_adapter, create_adapter, adapter_names, load_plugins


@register_adapter('pluto')
def _pluto(context):
    return PlutoAdapter(radius=context.options.get('radius',120.0))


@register_adapter('diffusion')
def _diffusion(context):
    return DiffusionPlannerAdapter()


@register_adapter('instructdriver')
def _instructdriver(context):
    return InstructDriverAdapter()


class _RasterResource:
    def __init__(self, context, adapter_class):
        self.resource=RasterMap.from_scene_cache(context.maps,context.town,context.cache_dir)
        self.adapter=adapter_class(self.resource,stationary_policy=context.options.get('stationary_policy','full_log'))
    def __call__(self, record):
        return self.adapter(record)
    def save_sample(self, sample, path):
        return self.adapter.save_sample(sample, path)
    def close(self):
        self.resource.close()


@register_adapter('bev_mask')
def _bev_mask(context):
    return _RasterResource(context,BEVMaskAdapter)


@register_adapter('bev_rgb')
def _bev_rgb(context):
    return _RasterResource(context,BEVRGBAdapter)


__all__ += ['AdapterContext','register_adapter','create_adapter','adapter_names','load_plugins']
