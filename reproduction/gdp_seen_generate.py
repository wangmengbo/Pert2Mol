"""Shared whole-well inference profiles, exact-context shuffling, all raw draws."""
from __future__ import annotations
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from gdp_seen_data import SeenPairedDataset
from gdp_seen_train import CachedPairs
from gdp_train import amp, encode_batch, make_encoder, make_flow, load_ae, save_json, seed_all, path_key
from gdp_generate import (make_shuffle_plan, draw_task_noise, generation_task_batches,
    integrate_flow, decode_latents, latent_retrieval, MoleculeScorer, summarize,
    validate_checkpoint_lineage, MATCH_LEVELS, plain)


class ProfilePairs(CachedPairs):
    def __init__(self,args,split):
        super().__init__(args,split)
        self.base=SeenPairedDataset(args.manifest_dir,args.fold,split,sampling='pair',
            load_images=False,stochastic_train=False)
        self.frame=self.base.frame


def prepare_plan(base,scope,draws=10):
    directory=base/scope
    frame=pd.read_csv(directory/'manifests/pairs.csv',dtype={
        'rna_sample_id':str,'control_rna_sample_id':str,'image_id':str,'control_image_id':str})
    test=frame[frame.split.eq('test')].reset_index(drop=True)
    output=[]
    metadata=[]
    rng=np.random.default_rng(1729)
    for condition_id,part in sorted(test.groupby('condition_id')):
        wells=sorted(part.image_well_id.unique())
        rng.shuffle(wells)
        fields={well:sorted(part[part.image_well_id.eq(well)].image_id.unique()) for well in wells}
        rna=sorted(part.rna_sample_id.unique())
        rng.shuffle(rna)
        for draw in range(draws):
            well=wells[draw%len(wells)]
            field=fields[well][(draw//len(wells))%len(fields[well])]
            sample=rna[draw%len(rna)]
            selected=part[part.image_id.eq(field)&part.rna_sample_id.eq(sample)]
            assert len(selected)==1
            row=selected.iloc[0].to_dict()
            row['draw']=draw
            row['test_pair_index']=int(selected.index[0])
            output.append(row)
        original=part.iloc[0]
        metadata.append({'condition_id':str(condition_id),'target_compound':str(original.compound),
            'cell_line':str(original.cell_line),'dose':float(original.dose),'timepoint':float(original.time)})
    plan=make_shuffle_plan(metadata,1729)
    assert all(entry['match_level']==MATCH_LEVELS[0] and entry['donors_form_permutation'] for entry in plan)
    for entry in plan:
        entry['target_condition_id']=metadata[entry['target_index']]['condition_id']
        entry['donor_condition_id']=metadata[entry['donor_index']]['condition_id']
        assert metadata[entry['target_index']]['target_compound']!=metadata[entry['donor_index']]['target_compound']
    profile_path=directory/'evaluation_profiles.csv'
    shuffle_path=directory/'evaluation_shuffle.json'
    if profile_path.exists() or shuffle_path.exists():
        raise FileExistsError('Generation plan already exists')
    profiles=pd.DataFrame(output)
    profiles.to_csv(profile_path,index=False)
    save_json(shuffle_path,plan)
    if scope=='well':
        for _,part in profiles.groupby('condition_id'):
            assert part.image_id.nunique()==4
    save_json(directory/'evaluation_plan_contract.json',{
        'scope':scope,'draws':draws,'conditions':len(metadata),'source_selection_seed':1729,
        'noise_seed':42,'profiles_sha256':hashlib.sha256(profile_path.read_bytes()).hexdigest(),
        'shuffle_sha256':hashlib.sha256(shuffle_path.read_bytes()).hexdigest(),
        'exact_context_derangement':True,'selection_rule':'cycle whole wells then fields; rotate RNA repeats',
        'all_arms_and_training_seeds_share_profiles_and_noise':True})
    print(json.dumps({'scope':scope,'profile_rows':len(profiles),'conditions':len(metadata),'exact_shuffle':True}),flush=True)


def encode_profiles(encoder,dataset,profiles,batch_size,device):
    loader=DataLoader(Subset(dataset,profiles.test_pair_index.tolist()),batch_size=batch_size,
        shuffle=False,num_workers=0)
    ys=[];masks=[];metadata=[]
    offset=0
    with torch.no_grad():
        for batch in loader:
            with amp(device): encoded=encode_batch(encoder,batch,device)
            ys.append(encoded['y'].float().cpu());masks.append(encoded['pad_mask'].cpu())
            for index,condition_id in enumerate(batch['condition_id']):
                row={key:plain(batch[key][index]) for key in [
                    'target_smiles','cell_line','dose','timepoint','pair_id','sample_id',
                    'control_sample_id','image_id','control_image_id','control_image_path','treatment_image_path']}
                row.update(condition_id=str(condition_id),target_compound=str(batch['compound'][index]))
                source=profiles.iloc[offset+index]
                for key in ['rna_well_id','image_well_id','control_rna_well_id','control_image_well_id']:
                    row[key]=str(source[key])
                assert row['pair_id']==str(source.pair_id)
                metadata.append(row)
            offset+=len(batch['condition_id'])
    return metadata,torch.cat(ys),torch.cat(masks)


def parent_key(smiles):
    from revision_biology import parent_smiles
    try:
        return parent_smiles(smiles), ''
    except Exception as error:
        return '', type(error).__name__


def evaluate(args):
    device=torch.device(args.device)
    seed_all(args.seed)
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    training_args=argparse.Namespace(**state['args'])
    training_args.manifest_dir=args.manifest_dir or Path(training_args.manifest_dir)
    training_args.cache_dir=args.cache_dir or Path(training_args.cache_dir)
    dataset=ProfilePairs(training_args,'test')
    lineage=validate_checkpoint_lineage(state,training_args,dataset)
    model=make_flow(training_args).eval().requires_grad_(False)
    encoder=make_encoder(training_args).eval().requires_grad_(False)
    model.load_state_dict(state['ema_model'],strict=True)
    encoder.load_state_dict(state['ema_encoder'],strict=True)
    step=state['step'];validation=state['best_validation'];del state
    model=model.to(device);encoder=encoder.to(device)
    scope_dir=training_args.manifest_dir.parent
    contract=json.loads((scope_dir/'evaluation_plan_contract.json').read_text())
    for filename,key in [('evaluation_profiles.csv','profiles_sha256'),('evaluation_shuffle.json','shuffle_sha256')]:
        assert hashlib.sha256((scope_dir/filename).read_bytes()).hexdigest()==contract[key]
    profiles=pd.read_csv(scope_dir/'evaluation_profiles.csv',dtype={'rna_sample_id':str,
        'control_rna_sample_id':str,'image_id':str,'control_image_id':str})
    if not 1<=args.draws<=contract['draws']:
        raise ValueError('Draw budget must be a prefix of the registered plan')
    profiles=profiles[profiles.draw<args.draws].reset_index(drop=True)
    metadata,y,masks=encode_profiles(encoder,dataset,profiles,args.batch_size,device)
    condition_ids=list(dict.fromkeys(profiles.condition_id))
    plan=json.loads((scope_dir/'evaluation_shuffle.json').read_text())
    assert len(plan)==len(condition_ids)
    for index,entry in enumerate(plan):
        assert entry['target_condition_id']==condition_ids[index]
    compounds=pd.read_csv(training_args.manifest_dir/'compounds.csv')
    scorer=MoleculeScorer(compounds.canonical_smiles)
    candidate_smiles=dataset.molecules['smiles']
    candidates=dataset.molecules['latents'][:,0].to(device)
    candidate_compounds={scorer.canonical(row.canonical_smiles):row.compound for row in compounds.itertuples()}
    ae=load_ae(args.ae_checkpoint or Path(dataset.molecules['ae_checkpoint']),device)
    if args.output_dir.exists():
        raise FileExistsError('Refusing to overwrite raw evaluation output')
    args.output_dir.mkdir(parents=True)
    profiles.to_csv(args.output_dir/'source_profiles.csv',index=False)
    save_json(args.output_dir/'shuffle_plan.json',plan)
    conditions=len(condition_ids) if args.max_conditions is None else min(len(condition_ids),args.max_conditions)
    rows=[]
    with (args.output_dir/'generated.csv').open('w',newline='') as handle:
        writer=None
        for batch_index,(_seed,tasks) in enumerate(generation_task_batches(conditions,[args.seed],args.draws,
                args.draws_per_batch,args.batch_size)):
            draws=[draw for draw,index in tasks]
            targets=[index for draw,index in tasks]
            donors=[plan[index]['donor_index'] for index in targets]
            original_rows=[index*args.draws+draw for draw,index in tasks]
            donor_rows=[donor*args.draws+draw for (draw,index),donor in zip(tasks,donors)]
            noise,noise_seeds=draw_task_noise([condition_ids[index] for index in targets],args.seed,draws)
            paired_noise=torch.cat([noise,noise]).to(device)
            paired_y=torch.cat([y[original_rows],y[donor_rows]]).to(device)
            paired_masks=torch.cat([masks[original_rows],masks[donor_rows]]).to(device)
            generated=integrate_flow(model,paired_noise,paired_y,paired_masks,args.steps,args.cfg_image,args.cfg_rna)
            smiles=decode_latents(generated,ae,batch_size=args.decode_batch_size,bf16=False)
            retrieval=latent_retrieval(generated,candidates,candidate_smiles,
                [scorer.canonical(metadata[index]['target_smiles']) for index in original_rows]*2)
            for mode_index,mode in enumerate(['correct','shuffled']):
                for offset,(draw,index) in enumerate(tasks):
                    original=metadata[original_rows[offset]]
                    conditioning=original if mode=='correct' else metadata[donor_rows[offset]]
                    output_index=mode_index*len(tasks)+offset
                    row=dict(original,conditioning_compound=conditioning['target_compound'],
                        conditioning_condition_id=conditioning['condition_id'],conditioning_smiles=conditioning['target_smiles'],
                        conditioning_mode=mode,draw=draw,seed=args.seed,training_seed=training_args.seed,
                        representation=training_args.representation,noise_seed=noise_seeds[offset],
                        generated_smiles=smiles[output_index],exact_context_match=True,
                        shuffle_match_level='correct' if mode=='correct' else MATCH_LEVELS[0],
                        shuffle_match_degraded=False,shuffle_is_permutation=True)
                    for key in ['sample_id','control_sample_id','image_id','control_image_id','rna_well_id',
                                'image_well_id','control_rna_well_id','control_image_well_id']:
                        row['conditioning_'+key]=conditioning[key]
                    row.update(scorer.score(row['generated_smiles'],row['target_smiles'],row['conditioning_smiles']))
                    parent,error=parent_key(row['generated_smiles'])
                    target_parent,target_error=parent_key(row['target_smiles'])
                    if target_error: raise ValueError('Target parent standardization failed')
                    row.update(generated_parent_smiles=parent,target_parent_smiles=target_parent,
                        exact_parent_match=int(bool(parent) and parent==target_parent),parent_standardization_error=error)
                    row.update(retrieval[output_index])
                    row['retrieved_compound']=candidate_compounds.get(row['retrieved_smiles'],'')
                    if writer is None:
                        writer=csv.DictWriter(handle,fieldnames=list(row));writer.writeheader()
                    writer.writerow(row);rows.append(row)
            handle.flush()
            print(json.dumps({'task_batch':batch_index,'raw_rows':len(rows)}),flush=True)
    summary=summarize(rows,args.bootstrap_repeats,args.seed)
    from gdp_generate import bootstrap_compounds,compound_means
    summary['exact_parent_recovery']={mode:bootstrap_compounds(
        compound_means([row for row in rows if row['conditioning_mode']==mode],'exact_parent_match'),
        args.bootstrap_repeats,args.seed) for mode in ['correct','shuffled']}
    pairs={mode:{(row['condition_id'],row['draw']):row for row in rows if row['conditioning_mode']==mode} for mode in ['correct','shuffled']}
    contrasts=[dict(row,exact_parent_match=row['exact_parent_match']-pairs['shuffled'][key]['exact_parent_match']) for key,row in pairs['correct'].items()]
    summary['exact_parent_recovery']['correct_minus_shuffled']=bootstrap_compounds(compound_means(contrasts,'exact_parent_match'),args.bootstrap_repeats,args.seed)
    summary['metadata']={'checkpoint':str(args.checkpoint),'checkpoint_step':step,
        'best_validation':validation,'weights':'EMA','representation':training_args.representation,
        'training_seed':training_args.seed,'inference_noise_seed':args.seed,'draws':args.draws,
        'conditions':conditions,'full_conditions':len(condition_ids),'steps':args.steps,
        'cfg_image':args.cfg_image,'cfg_rna':args.cfg_rna,'per_step_stochastic_noise':False,
        'decoder':'FP32 greedy stochastic=False k=1','task_batch_size':args.batch_size,
        'decode_batch_size':args.decode_batch_size,'checkpoint_lineage':lineage,
        'registered_generation_plan':contract,'same_initial_noise_all_arms_and_modes':True,
        'source_selection_varies_by_draw':True,'all_raw_draws_retained':True}
    save_json(args.output_dir/'summary.json',summary)
    save_json(args.output_dir/'evaluation_complete.json',{'raw_rows':len(rows),'expected_rows':conditions*args.draws*2})
    assert len(rows)==conditions*args.draws*2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare-plan','evaluate'])
    p.add_argument('--base',type=Path)
    p.add_argument('--scope',choices=['well','condition'])
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--manifest-dir',type=Path)
    p.add_argument('--cache-dir',type=Path)
    p.add_argument('--ae-checkpoint',type=Path)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--device',default='cuda')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--draws',type=int,default=10)
    p.add_argument('--steps',type=int,default=50)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--draws-per-batch',type=int,default=1)
    p.add_argument('--decode-batch-size',type=int,default=16)
    p.add_argument('--cfg-image',type=float,default=4)
    p.add_argument('--cfg-rna',type=float,default=5)
    p.add_argument('--bootstrap-repeats',type=int,default=2000)
    p.add_argument('--max-conditions',type=int)
    args=p.parse_args()
    if args.command=='prepare-plan':prepare_plan(args.base,args.scope,args.draws)
    else:evaluate(args)

if __name__=='__main__':main()
