"""Use upstream models/objectives with a cache-only data module."""
from pathlib import Path
import json
import torch
import pytorch_lightning as pl
from .datamodule import CachedDataModule


def train(args):
    if args.planner=='pluto':
        from src.models.pluto.pluto_model import PlanningModel
        from src.models.pluto.pluto_trainer import LightningTrainer
        from src.feature_builders.pluto_feature_builder import PlutoFeatureBuilder
        path=Path(args.config) if args.config else Path(__file__).parent/'defaults/pluto_training.json'
        config=json.loads(path.read_text());epochs=args.epochs or config['epochs']
        network=PlanningModel(**config['model'],feature_builder=PlutoFeatureBuilder(radius=config['radius']))
        module=LightningTrainer(network,lr=args.learning_rate or config['lr'],weight_decay=config['weight_decay'],epochs=epochs,
             warmup_epochs=config['warmup_epochs'],use_collision_loss=config['use_collision_loss'],
             use_contrast_loss=config['use_contrast_loss'],regulate_yaw=config['regulate_yaw'])
    else:
        from src.models.raster_model import RasterModel
        from src.objective.imitation_objective import ImitationObjective
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
        from nuplan.planning.training.preprocessing.target_builders.ego_trajectory_target_builder import EgoTrajectoryTargetBuilder
        from nuplan.planning.training.modeling.lightning_module_wrapper import LightningModuleWrapper
        from omegaconf import OmegaConf
        sampling=TrajectorySampling(num_poses=80,time_horizon=8.0)
        network=RasterModel(feature_builders=[],target_builders=[EgoTrajectoryTargetBuilder(sampling)],model_name='resnet50',
                            pretrained=not args.no_pretrained,num_input_channels=38 if args.planner=='bev_mask' else 3,
                            num_features_per_pose=3,future_trajectory_sampling=sampling)
        module=LightningModuleWrapper(network,[ImitationObjective({})],[],args.batch_size,
                 optimizer=OmegaConf.create({'_target_':'torch.optim.Adam','lr':args.learning_rate or 1e-5}))
        epochs=args.epochs or 25
    data=CachedDataModule(args.planner,args.train_manifest,args.val_manifest,args.batch_size,args.workers)
    from pytorch_lightning.callbacks import ModelCheckpoint
    callback=ModelCheckpoint(dirpath=str(Path(args.output)/'checkpoints'),filename='{epoch:03d}',save_last=True,save_top_k=-1,every_n_epochs=1)
    trainer=pl.Trainer(default_root_dir=args.output,max_epochs=epochs,max_steps=args.max_steps,
                accelerator='gpu' if args.device=='cuda' else 'cpu',devices=args.devices,callbacks=[callback],
                log_every_n_steps=1,num_sanity_val_steps=0,enable_model_summary=False,
                limit_val_batches=1.0 if args.val_manifest else 0)
    trainer.fit(module,datamodule=data,ckpt_path=args.resume)
    # Also save when max_steps stops before an epoch callback has run.
    trainer.save_checkpoint(str(Path(args.output)/'checkpoints/last.ckpt'))
