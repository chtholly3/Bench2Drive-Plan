"""Store raster pixels once as compressed uint8; convert at training load time."""
import json
from pathlib import Path

import numpy as np


def save_sample(sample, path):
    path = Path(path).with_suffix('.npz')
    raster = sample['inputs']['raster']
    if sample['format'] == 'bev_mask':
        pixels = raster.transpose(1, 2, 0).astype(np.uint8)
    elif sample['format'] == 'bev_rgb':
        pixels = np.rint(raster * 255).astype(np.uint8)
    else:
        raise ValueError(f"Unsupported raster format: {sample['format']}")
    metadata = {k: v for k, v in sample.items()
                if k not in ('inputs', 'targets', 'rendered')}
    arrays = {'raster': pixels, 'metadata': np.asarray(json.dumps(metadata))}
    arrays.update({f'target_{k}': v for k, v in sample['targets'].items()})
    # One file per sample, including labels; no duplicate float32/rendered copy.
    with path.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    return path


def load_sample(path):
    with np.load(path, allow_pickle=False) as archive:
        sample = json.loads(archive['metadata'].item())
        pixels = archive['raster']
        if sample['format'] == 'bev_mask':
            raster = pixels.astype(np.float32).transpose(2, 0, 1)
        elif sample['format'] == 'bev_rgb':
            raster = pixels.astype(np.float32) / 255.0
        else:
            raise ValueError(f"Unsupported raster format: {sample['format']}")
        sample['inputs'] = {'raster': raster}
        sample['targets'] = {k.removeprefix('target_'): archive[k]
                             for k in archive.files if k.startswith('target_')}
    return sample
