from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR

def CosineAnnealingWarmUpRestarts(optimizer, epoch, warm_up_epoch, start_factor=0.1, min_factor=0.05):
    assert epoch >= warm_up_epoch
    T_warmup = warm_up_epoch
    eta_min = min(group["lr"] for group in optimizer.param_groups) * min_factor

    if warm_up_epoch <= 1:
        return CosineAnnealingLR(optimizer, T_max=max(epoch, 1), eta_min=eta_min)
    
    warmup_scheduler = LinearLR(optimizer, start_factor=start_factor, total_iters=warm_up_epoch - 1)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=max(epoch - warm_up_epoch, 1), eta_min=eta_min)
    
    scheduler = SequentialLR(optimizer, 
                             schedulers=[warmup_scheduler, cosine_scheduler], 
                             milestones=[T_warmup])
    
    return scheduler
