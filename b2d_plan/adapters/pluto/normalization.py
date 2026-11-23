from __future__ import annotations
import numpy as np
def normalize_pluto(self, data, first_time=False, radius=None, hist_steps=21):
    cur_state = data['current_state']
    center_xy, center_angle = (cur_state[:2].copy(), cur_state[2].copy())
    rotate_mat = np.array([[np.cos(center_angle), -np.sin(center_angle)], [np.sin(center_angle), np.cos(center_angle)]], dtype=np.float64)
    data['current_state'][:3] = 0
    data['agent']['position'] = np.matmul(data['agent']['position'] - center_xy, rotate_mat)
    data['agent']['velocity'] = np.matmul(data['agent']['velocity'], rotate_mat)
    data['agent']['heading'] -= center_angle
    data['map']['point_position'] = np.matmul(data['map']['point_position'] - center_xy, rotate_mat)
    data['map']['point_vector'] = np.matmul(data['map']['point_vector'], rotate_mat)
    data['map']['point_orientation'] -= center_angle
    data['map']['polygon_center'][..., :2] = np.matmul(data['map']['polygon_center'][..., :2] - center_xy, rotate_mat)
    data['map']['polygon_center'][..., 2] -= center_angle
    data['map']['polygon_position'] = np.matmul(data['map']['polygon_position'] - center_xy, rotate_mat)
    data['map']['polygon_orientation'] -= center_angle
    if 'causal' in data:
        if len(data['causal']['free_path_points']) > 0:
            data['causal']['free_path_points'][..., :2] = np.matmul(data['causal']['free_path_points'][..., :2] - center_xy, rotate_mat)
            data['causal']['free_path_points'][..., 2] -= center_angle
    if 'static_objects' in data:
        data['static_objects']['position'] = np.matmul(data['static_objects']['position'] - center_xy, rotate_mat)
        data['static_objects']['heading'] -= center_angle
    if 'route' in data:
        data['route']['position'] = np.matmul(data['route']['position'] - center_xy, rotate_mat)
    if 'reference_line' in data:
        data['reference_line']['position'] = np.matmul(data['reference_line']['position'] - center_xy, rotate_mat)
        data['reference_line']['vector'] = np.matmul(data['reference_line']['vector'], rotate_mat)
        data['reference_line']['orientation'] -= center_angle
    target_position = data['agent']['position'][:, hist_steps:] - data['agent']['position'][:, hist_steps - 1][:, None]
    target_heading = data['agent']['heading'][:, hist_steps:] - data['agent']['heading'][:, hist_steps - 1][:, None]
    target = np.concatenate([target_position, target_heading[..., None]], -1)
    target[~data['agent']['valid_mask'][:, hist_steps:]] = 0
    data['agent']['target'] = target
    if first_time:
        point_position = data['map']['point_position']
        x_max, x_min = (radius, -radius)
        y_max, y_min = (radius, -radius)
        valid_mask = (point_position[:, 0, :, 0] < x_max) & (point_position[:, 0, :, 0] > x_min) & (point_position[:, 0, :, 1] < y_max) & (point_position[:, 0, :, 1] > y_min)
        valid_polygon = valid_mask.any(-1)
        data['map']['valid_mask'] = valid_mask
        for k, v in data['map'].items():
            data['map'][k] = v[valid_polygon]
        if 'causal' in data:
            data['causal']['ego_care_red_light_mask'] = data['causal']['ego_care_red_light_mask'][valid_polygon]
        data['origin'] = center_xy
        data['angle'] = center_angle
    return data
