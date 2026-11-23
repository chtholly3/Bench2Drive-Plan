"""Reuse upstream model_training/train_epoch; replace only the cache reader."""
import importlib.util
import json
import sys
from pathlib import Path
from .data import DiffusionCacheDataset


def train(options):
    source=Path(options.upstream)/'train_predictor.py'
    spec=importlib.util.spec_from_file_location('b2d_upstream_diffusion_train',source)
    upstream=importlib.util.module_from_spec(spec);spec.loader.exec_module(upstream)
    config_path=Path(options.config) if options.config else Path(__file__).parent/'defaults/diffusion_training_args.json'
    config=json.loads(config_path.read_text())
    # Parse upstream defaults and retain all its model/optimizer/normalizer logic.
    normalization=Path(options.normalization or Path(__file__).parent/'defaults/diffusion_normalization.json').resolve()
    old_argv=sys.argv;sys.argv=[str(source),'--normalization_file_path',str(normalization)]
    try:args=upstream.get_args()
    finally:sys.argv=old_argv
    for key,value in config.items():
        if key not in ['observation_normalizer','state_normalizer','normalization_file_path','pretrained_model_path'] and hasattr(args,key):setattr(args,key,value)
    args.train_set='.';args.train_set_list=str(Path(options.train_manifest).resolve())
    args.save_dir=str(Path(options.output).resolve());args.device=options.device
    args.batch_size=options.batch_size;args.num_workers=options.workers;args.use_wandb=False
    args.ddp=options.devices>1;args.train_epochs=options.epochs or config['train_epochs']
    args.pretrained_model_path=options.pretrained_checkpoint;args.resume_model_path=options.resume
    args.save_utd=options.save_every;args.use_ema=True
    if options.learning_rate:args.learning_rate=options.learning_rate
    if options.max_steps>0:
        args.train_epochs=1;args.warm_up_epoch=0;args.save_utd=1
    from diffusion_planner.utils.normalizer import ObservationNormalizer,StateNormalizer
    args.normalization_file_path=str(normalization)
    args.state_normalizer=StateNormalizer.from_json(args);args.observation_normalizer=ObservationNormalizer.from_json(args)
    def dataset_factory(data_dir,data_list,past_neighbor_num,predicted_neighbor_num,future_len):
        dataset=DiffusionCacheDataset(data_list,past_neighbor_num,predicted_neighbor_num,future_len)
        if options.max_steps>0:
            from torch.utils.data import Subset
            dataset=Subset(dataset,list(range(min(len(dataset),options.max_steps*options.batch_size))))
        return dataset
    upstream.DiffusionPlannerData=dataset_factory
    upstream.model_training(args)
