"""Static raster map generation from the original BEV baseline implementation."""
import numpy as np
import cv2
import h5py
from shapely.geometry import Polygon, MultiPolygon, LineString
def generate_square_map_h5(road_polygons, lane_tuples, save_path, pixels_per_meter=5.0, buffer_meters=85.0, lane_thickness=2):
    all_bounds = []
    for p in road_polygons:
        min_x_p, min_y_p, max_x_p, max_y_p = p.bounds
        all_bounds.append((min_x_p, -max_y_p, max_x_p, -min_y_p))
    min_x_raw = min([b[0] for b in all_bounds])
    min_y_raw = min([b[1] for b in all_bounds])
    max_x_raw = max([b[2] for b in all_bounds])
    max_y_raw = max([b[3] for b in all_bounds])
    width_m_raw = max_x_raw - min_x_raw
    height_m_raw = max_y_raw - min_y_raw
    max_dim_m = max(width_m_raw, height_m_raw) + 2 * buffer_meters
    center_x = (min_x_raw + max_x_raw) / 2
    center_y = (min_y_raw + max_y_raw) / 2
    new_min_x = center_x - 0.5 * max_dim_m
    new_min_y = center_y - 0.5 * max_dim_m
    world_offset = np.array([new_min_x, new_min_y], dtype=np.float32)
    img_size = int(max_dim_m * pixels_per_meter)
    road_mask = np.zeros((img_size, img_size), dtype=np.uint8)
    lane_mask = np.zeros((img_size, img_size), dtype=np.uint8)

    def world_to_pix(coords):
        return [((x - new_min_x) * pixels_per_meter, (-y - new_min_y) * pixels_per_meter) for x, y in coords]
    for poly in road_polygons:
        exterior_pts = np.array(world_to_pix(poly.exterior.coords), np.int32)
        cv2.fillPoly(road_mask, [exterior_pts], 255)
        for interior in poly.interiors:
            interior_pts = np.array(world_to_pix(interior.coords), np.int32)
            cv2.fillPoly(road_mask, [interior_pts], 0)
    for lane in lane_tuples:
        for i in [0, 1, 2]:
            boundary_line = lane[i]
            if boundary_line and (not boundary_line.is_empty):
                line_pts = np.array(world_to_pixel_coords(boundary_line.coords, new_min_x, new_min_y, pixels_per_meter), np.int32)
                cv2.polylines(lane_mask, [line_pts], isClosed=False, color=255, thickness=lane_thickness)
    with h5py.File(save_path, 'w') as hf:
        hf.create_dataset('road', data=road_mask, compression='gzip', compression_opts=4)
        hf.create_dataset('lane_marking_all', data=lane_mask, compression='gzip', compression_opts=4)
        hf.attrs['world_offset_in_meters'] = world_offset
        hf.attrs['pixels_per_meter'] = pixels_per_meter
    print(f'✅ Successfully saved map with road and lane to {save_path}')

def create_lane_polygon(left_boundary: LineString, right_boundary: LineString) -> Polygon:
    left_coords = list(left_boundary.coords)
    right_coords = list(right_boundary.coords)
    right_coords_reversed = right_coords[::-1]
    polygon_coords = left_coords + right_coords_reversed
    lane_polygon = Polygon(polygon_coords)
    if not lane_polygon.is_valid:
        lane_polygon = lane_polygon.buffer(0)
    if isinstance(lane_polygon, MultiPolygon):
        lane_polygon = max(lane_polygon.geoms, key=lambda p: p.area)
    return lane_polygon

def world_to_pixel_coords(coords, min_x, min_y, ppm):
    return [((x - min_x) * ppm, (-y - min_y) * ppm) for x, y in coords]
