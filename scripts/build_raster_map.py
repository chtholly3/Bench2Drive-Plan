"""Generate the original town H5 road/lane raster used by both raster adapters."""
import argparse
from b2d_plan.scene_pipeline import MapStore
from b2d_plan.scene_pipeline.raster_maps import generate_square_map_h5, create_lane_polygon

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--map-cache',required=True)
p.add_argument('--output',required=True)
a=p.parse_args()
m=MapStore.from_legacy_cache(a.map_cache).right_handed()
polygons=[create_lane_polygon(lane[1],lane[2]) for lane in m.lane_info.values()]
generate_square_map_h5(polygons+list(m.crs_info.values()),list(m.lane_info.values()),a.output)
