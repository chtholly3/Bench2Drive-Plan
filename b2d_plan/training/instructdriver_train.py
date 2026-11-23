import json,pickle
from pathlib import Path
from .data import read_manifest


def train(options):
    import yaml
    config_path=Path(options.config) if options.config else Path(__file__).parent/'defaults/instructdriver_sft.yaml'
    config=yaml.safe_load(config_path.read_text());out=Path(options.output).resolve();data_dir=out/'dataset';data_dir.mkdir(parents=True,exist_ok=True)
    info={}
    for split,manifest in [('train',options.train_manifest),('val',options.val_manifest)]:
        if not manifest:continue
        rows=[]
        for path in read_manifest(manifest):
            with path.open('rb') as f:sample=pickle.load(f)
            if sample['format']!='llamafactory_alpaca' or not sample['targets']:raise ValueError(f'{path}: not a labeled InstructDriver sample')
            rows.append({**sample['inputs'],**sample['targets']})
        (data_dir/f'{split}.json').write_text(json.dumps(rows,ensure_ascii=False)+'\n')
        info[f'b2d_plan_{split}']={'file_name':f'{split}.json','formatting':'alpaca','columns':{'prompt':'instruction','query':'input','response':'output'}}
    (data_dir/'dataset_info.json').write_text(json.dumps(info,indent=2)+'\n')
    config.update(dataset_dir=str(data_dir),dataset='b2d_plan_train',output_dir=str(out/'model'),
                  per_device_train_batch_size=options.batch_size,dataloader_num_workers=options.workers,
                  preprocessing_num_workers=1,overwrite_output_dir=False,report_to='none')
    if options.val_manifest:config.update(eval_dataset='b2d_plan_val',eval_strategy='epoch')
    if options.model:config['model_name_or_path']=options.model
    if options.epochs:config['num_train_epochs']=float(options.epochs)
    if options.learning_rate:config['learning_rate']=options.learning_rate
    if options.max_steps>0:config.update(max_steps=options.max_steps,gradient_accumulation_steps=1,save_steps=options.max_steps)
    if options.resume:config['resume_from_checkpoint']=options.resume
    config['bf16']=options.device=='cuda'
    if options.device=='cpu':config['use_cpu']=True
    (out/'resolved_training_config.json').write_text(json.dumps(config,indent=2)+'\n')
    from .llamafactory_patch import install
    print(install(),flush=True)
    from llamafactory.train.tuner import run_exp
    run_exp(args=config)
