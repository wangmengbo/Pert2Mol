"""Generate the 26-draw GDP plain-baseline panel with shared profiles and noise."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from gdp_generate import MATCH_LEVELS, MoleculeScorer, draw_task_noise, generation_task_batches, integrate_flow, decode_latents, plain, validate_checkpoint_lineage
from gdp_train import amp, encode_batch, load_ae, make_flow, save_json, seed_all
from gdp_plain_data import CachedPairs
from gdp_plain_train import make_encoder


def whole_target_permutation(conditions, seed):
    assert len(conditions) == len({row["target_compound"] for row in conditions}) == 39
    indices = np.random.default_rng(seed).permutation(len(conditions)).tolist()
    donors = dict(zip(indices, indices[1:] + indices[:1], strict=True))
    return [dict(target_index=index, donor_index=donors[index], match_degraded=False,
                 match_level="whole_target_permutation", donors_form_permutation=True)
            for index in range(len(conditions))]

def prepare_plan(manifest_dir, output_dir, draws=2, seed=1729, noise_seed=42,
                 weights="ema", steps=50, batch_size=32, draws_per_batch=1,
                 decode_batch_size=16, cfg_image=4, cfg_rna=5, *,
                 exact_context=True):
    if draws < 1:
        raise ValueError('Draws must be positive')
    if output_dir.exists():
        raise FileExistsError('Refusing to replace a validation plan')
    frame = pd.read_csv(manifest_dir/'pairs.csv', dtype={
        'rna_sample_id':str,'control_rna_sample_id':str,'image_id':str,'control_image_id':str})
    val = frame[frame.split.eq('val')].reset_index(drop=True)
    if val.empty:
        raise ValueError('Validation split is empty')
    output, metadata = [], []
    rng = np.random.default_rng(seed)
    for condition_id, part in sorted(val.groupby('condition_id')):
        wells = sorted(part.image_well_id.unique())
        rng.shuffle(wells)
        fields = {well:sorted(part[part.image_well_id.eq(well)].image_id.unique()) for well in wells}
        rna = sorted(part.rna_sample_id.unique())
        rng.shuffle(rna)
        for draw in range(draws):
            well = wells[draw % len(wells)]
            field = fields[well][(draw//len(wells)) % len(fields[well])]
            sample = rna[draw % len(rna)]
            selected = part[part.image_id.eq(field)&part.rna_sample_id.eq(sample)]
            if len(selected) != 1:
                raise ValueError('Expected one strict validation pair per RNA/image combination')
            row = selected.iloc[0].to_dict()
            row.update(draw=draw, profile_pair_index=int(selected.index[0]))
            output.append(row)
        original = part.iloc[0]
        metadata.append({'condition_id':str(condition_id),'target_compound':str(original.compound),
            'cell_line':str(original.cell_line),'dose':float(original.dose),'timepoint':float(original.time)})
    plan = whole_target_permutation(metadata,seed)
    if not all(entry['donors_form_permutation'] for entry in plan):
        raise ValueError('Validation requires an other-compound derangement')
    if exact_context and not all(entry['match_level']==MATCH_LEVELS[0] for entry in plan):
        raise ValueError('Validation requires an exact-context other-compound derangement')
    for entry in plan:
        entry['target_condition_id'] = metadata[entry['target_index']]['condition_id']
        entry['donor_condition_id'] = metadata[entry['donor_index']]['condition_id']
        if metadata[entry['target_index']]['target_compound']==metadata[entry['donor_index']]['target_compound']:
            raise ValueError('Shuffle donor must be another compound')
    output_dir.mkdir(parents=True)
    profiles = pd.DataFrame(output)
    profile_path, shuffle_path = output_dir/'profiles.csv', output_dir/'shuffle.json'
    profiles.to_csv(profile_path,index=False)
    save_json(shuffle_path,plan)
    if weights not in {"raw", "ema"}:
        raise ValueError('A common preflight weight convention must be frozen')
    contract = {'split':'val','draws':draws,'conditions':len(metadata),
        'source_selection_seed':seed,'noise_seed':noise_seed,
        'manifest_dir':str(manifest_dir.resolve()),
        'pairs_sha256':hashlib.sha256((manifest_dir/'pairs.csv').read_bytes()).hexdigest(),
        'profiles_sha256':hashlib.sha256(profile_path.read_bytes()).hexdigest(),
        'shuffle_sha256':hashlib.sha256(shuffle_path.read_bytes()).hexdigest(),
        'exact_context_derangement':exact_context,
        'selection_rule':'cycle whole wells then fields; rotate RNA repeats',
        'all_arms_and_training_seeds_share_profiles_and_noise':True,
        'outer_test_scored':False,
        'generation':{'weights':weights,'steps':steps,'batch_size':batch_size,
            'draws_per_batch':draws_per_batch,'decode_batch_size':decode_batch_size,
            'cfg_image':cfg_image,'cfg_rna':cfg_rna,
            'decoder':'FP32 greedy stochastic=False k=1'}}
    save_json(output_dir/'contract.json',contract)
    print(json.dumps(contract),flush=True)

def encode_profiles(encoder,dataset,profiles,batch_size,device):
    loader=DataLoader(Subset(dataset,profiles.profile_pair_index.tolist()),batch_size=batch_size,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('prepare')
    decode = sub.add_parser('decode')
    for cmd in (prepare, decode):
        cmd.add_argument('--prepared-dir', type=Path, required=True)
        cmd.add_argument('--plan-dir', type=Path, required=True)
    for key in ('checkpoint', 'ae-checkpoint', 'cache-dir', 'output'):
        decode.add_argument('--'+key, type=Path, required=True)
    decode.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare_plan(args.prepared_dir, args.plan_dir, draws=26, weights='raw', batch_size=24, exact_context=False)
        return
    seed_all(42)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    trained = argparse.Namespace(**state['args'])
    assert trained.seed == 5741 and trained.selection_weights == 'raw' and state['step'] == trained.flow_steps == 12000
    trained.prepared_dir = args.prepared_dir
    trained.manifest_dir = args.prepared_dir / 'manifests'
    trained.cache_dir = args.cache_dir
    from gdp_plain_data import sha
    trained.expected_preparation_sha256 = sha(args.prepared_dir / 'data_contract.json')
    trained.nuisance_stats = args.prepared_dir / 'nuisance.pt'
    trained.nuisance_stats_sha256 = sha(trained.nuisance_stats)
    dataset = CachedPairs(trained, 'val')
    validate_checkpoint_lineage(state, trained, dataset)
    device = torch.device(args.device)
    model, encoder = make_flow(trained).to(device).eval(), make_encoder(trained).to(device).eval()
    model.load_state_dict(state['model'], strict=True)
    encoder.load_state_dict(state['encoder'], strict=True)
    ae = load_ae(args.ae_checkpoint, device)
    plan = json.loads((args.plan_dir / 'contract.json').read_text())
    assert plan['conditions'] == 39 and plan['draws'] == 26 and plan['noise_seed'] == 42
    assert sha(args.prepared_dir / 'pairs.csv') == plan['pairs_sha256']
    assert sha(args.plan_dir / 'profiles.csv') == plan['profiles_sha256']
    assert sha(args.plan_dir / 'shuffle.json') == plan['shuffle_sha256']
    profiles = pd.read_csv(args.plan_dir / 'profiles.csv', dtype={'rna_sample_id':str,'control_rna_sample_id':str,'image_id':str,'control_image_id':str})
    donors = json.loads((args.plan_dir / 'shuffle.json').read_text())
    conditions = list(dict.fromkeys(profiles.condition_id))
    assert [(row['target_condition_id']) for row in donors] == conditions
    assert set(row['donor_index'] for row in donors) == set(range(39))
    info, y, masks = encode_profiles(encoder, dataset, profiles, 24, device)
    compounds = pd.read_csv(args.prepared_dir / 'compounds.csv')
    scorer = MoleculeScorer(compounds.canonical_smiles)
    with args.output.open('x', newline='') as stream, torch.inference_mode():
        writer = None
        for seed, tasks in generation_task_batches(39, [42], 26, 1, 24):
            draws = [draw for draw, _ in tasks]
            targets = [i for _, i in tasks]
            real = [26*i+draw for draw,i in tasks]
            paired = [26*donors[i]['donor_index']+draw for draw,i in tasks]
            noise, noise_seeds = draw_task_noise([conditions[i] for i in targets], seed, draws)
            both = real + paired
            latent = integrate_flow(model, torch.cat([noise, noise]).to(device), y[both].to(device), masks[both].to(device), 50, 4., 5.)
            decoded = decode_latents(latent, ae, batch_size=16, bf16=False)
            for m, mode in enumerate(('correct', 'shuffled')):
                for i, (draw, real_index, donor_index) in enumerate(zip(draws, real, real if m == 0 else paired, strict=True)):
                    ref, treatment = info[real_index], info[donor_index]
                    smiles = decoded[m*len(tasks)+i]
                    row = dict(ref, generated_smiles=smiles, seed=seed, draw=draw, training_seed=trained.seed,
                               representation=trained.representation, conditioning_mode=mode, noise_seed=noise_seeds[i],
                               conditioning_condition_id=treatment['condition_id'], conditioning_smiles=treatment['target_smiles'],
                               **scorer.score(smiles, ref['target_smiles'], treatment['target_smiles']))
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)


if __name__ == '__main__':
    main()
