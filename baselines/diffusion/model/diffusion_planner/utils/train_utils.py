import torch
import random
import numpy as np
from mmengine import fileio
import io
import os
import json

def openjson(path):
       value  = fileio.get_text(path)
       dict = json.loads(value)
       return dict

def opendata(path):
    
    npz_bytes = fileio.get(path)
    buff = io.BytesIO(npz_bytes)
    npz_data = np.load(buff)

    return npz_data


def infer_future_mask_from_zeros(future: torch.Tensor, state_dim: int = 3, eps: float = 1e-6) -> torch.Tensor:
    """Infer invalid future rows from trailing zero padding in preprocessed data."""
    zero_mask = torch.all(future[..., :state_dim].abs() <= eps, dim=-1)
    time_len = zero_mask.shape[-1]
    view_shape = [1] * zero_mask.ndim
    view_shape[-1] = time_len
    time_index = torch.arange(time_len, device=future.device, dtype=torch.long).view(*view_shape)
    valid_index = torch.where(zero_mask, torch.full_like(time_index, -1), time_index)
    last_valid_index = valid_index.amax(dim=-1, keepdim=True)
    return zero_mask & (time_index > last_valid_index)

def set_seed(CUR_SEED):
    random.seed(CUR_SEED)
    np.random.seed(CUR_SEED)
    torch.manual_seed(CUR_SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_epoch_mean_loss(epoch_loss):
    epoch_mean_loss = {}
    for current_loss in epoch_loss:
        for key, value in current_loss.items():
            if key in epoch_mean_loss:
                epoch_mean_loss[key].append(value if isinstance(value, (int, float)) else value.item())
            else:
                epoch_mean_loss[key] = [value if isinstance(value, (int, float)) else value.item()]


    for key, values in epoch_mean_loss.items():
        epoch_mean_loss[key] = np.mean(np.array(values))

    return epoch_mean_loss

def save_model(model, optimizer, scheduler, save_path, epoch, train_loss, wandb_id, ema):
    """
    save the model to path
    """
    save_model = {'epoch': epoch + 1, 
                  'model': model.state_dict(), 
                  'ema_state_dict': ema.state_dict(),
                  'optimizer': optimizer.state_dict(), 
                  'schedule': scheduler.state_dict(), 
                  'loss': train_loss,
                  'wandb_id': wandb_id}

    with io.BytesIO() as f:
        torch.save(save_model, f)
        fileio.put(f.getvalue(), f'{save_path}/model_epoch_{epoch+1}_trainloss_{train_loss:.4f}.pth')
        fileio.put(f.getvalue(), f"{save_path}/latest.pth")

def resume_model(path: str, model, optimizer, scheduler, ema, device):
    """
    load ckpt from path
    """
    path = os.path.join(path, 'latest.pth')
    ckpt = fileio.get(path)
    with io.BytesIO(ckpt) as f:
        ckpt = torch.load(f)

    # load model
    try:
        model.load_state_dict(ckpt['model'])
    except:
        model.load_state_dict(ckpt)                   
    print("Model load done")
    
    # load optimizer
    try:
        optimizer.load_state_dict(ckpt['optimizer'])
        print("Optimizer load done")
    except:
        print("no pretrained optimizer found")
            
    # load schedule
    try:
        scheduler.load_state_dict(ckpt['schedule'])
        print("Schedule load done")
    except:
        print("no schedule found,")
    
    # load step
    try:
        init_epoch = ckpt['epoch']
        print("Step load done")
    except:
        init_epoch = 0

    # Load wandb id
    try:
        wandb_id = ckpt['wandb_id']
        print("wandb id load done")
    except:
        wandb_id = None

    try:
        ema.ema.load_state_dict(ckpt['ema_state_dict'])
        ema.ema.eval()
        for p in ema.ema.parameters():
            p.requires_grad_(False)

        print("ema load done")
    except:
        print('no ema shadow found')

    return model, optimizer, scheduler, init_epoch, wandb_id, ema

def load_pretrained_model(path, model, device="cpu", verbose=True):
    """
    Initialize model weights from a pretrained checkpoint without loading
    optimizer/scheduler/epoch state. Only parameters with matching names and
    shapes are loaded, so architecture changes can be fine-tuned safely.
    """
    if os.path.isdir(path):
        path = os.path.join(path, "latest.pth")

    ckpt_bytes = fileio.get(path)
    with io.BytesIO(ckpt_bytes) as f:
        ckpt = torch.load(f, map_location="cpu")

    if isinstance(ckpt, dict):
        state = ckpt.get("ema_state_dict", ckpt.get("model", ckpt.get("state_dict", ckpt)))
    else:
        state = ckpt

    normalized_state = {}
    for k, v in state.items():
        if not hasattr(v, "shape"):
            continue
        for prefix in ("module.", "model."):
            if k.startswith(prefix):
                k = k[len(prefix):]
        normalized_state[k] = v

    model_state = model.state_dict()

    matched = {}
    skipped = []
    for k, v in normalized_state.items():
        if k in model_state and v.shape == model_state[k].shape:
            matched[k] = v
        else:
            skipped.append(k)

    model_state.update(matched)
    model.load_state_dict(model_state, strict=True)

    if verbose:
        print(f"Pretrained loaded from: {path}")
        print(f"Pretrained loaded tensors: {len(matched)}")
        print(f"Pretrained skipped tensors: {len(skipped)}")
        if skipped:
            print(f"Pretrained skipped examples: {skipped[:20]}")
    return model