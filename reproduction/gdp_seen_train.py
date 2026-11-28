"""Fresh seen-compound training; explicit wells, matched data and flow RNG."""
from __future__ import annotations
import argparse, hashlib, json, math, os, random, time
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler
from gdp_train import (amp, apply_gpu_profile, encode_batch, make_adamw,
    make_encoder, make_flow, save_json, seed_all, gpu_memory_stats, update_ema,
    validation_loss, training_loader, CachedPairs as LegacyCachedPairs)
from gdp_seen_data import SeenPairedDataset
ROOT=Path(__file__).resolve().parents[1]
SHARED_FLOW_RNG=None


def tensor_digest(tensor):
    value=tensor.detach().cpu().contiguous()
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def state_digest(state):
    digest=hashlib.sha256()
    for name,value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(str(value.dtype).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class CachedPairs(LegacyCachedPairs):
    def __init__(self,args,split):
        self.base=SeenPairedDataset(args.manifest_dir,args.fold,split,
            sampling='pair' if split=='train' else 'condition',load_images=False)
        self.cache_dir=args.cache_dir
        self.molecules=torch.load(args.cache_dir/'molecules.pt',map_location='cpu',weights_only=False)
        self.smiles_index={s:i for i,s in enumerate(self.molecules['smiles'])}
        self.split=split
        self.frame=self.base.frame


class BalancedBatches(Sampler):
    """Eight uniformly sampled chemical identities, four contexts/profiles each.

    Data sampling uses only this NumPy RNG, independent of model architecture.
    The complete within-context Cartesian space gives uniform independent RNA
    and CP units; fields remain within their preassigned physical wells.
    """
    def __init__(self,frame,batch_size,batches,seed,start_offset=0):
        if batch_size<4 or batch_size%4:
            raise ValueError('Batch must be divisible by four')
        self.groups={int(drug):[np.asarray(indices,dtype=np.int64)
            for _,indices in sorted(part.groupby('condition_id').groups.items())]
            for drug,part in frame.groupby('drug_label')}
        self.batch_size,self.batches,self.seed=batch_size,batches,seed
        self.start_offset=start_offset
    def __len__(self): return self.batches
    def __iter__(self):
        rng=np.random.default_rng(self.seed)
        labels=np.array(sorted(self.groups))
        for position in range(self.start_offset+self.batches):
            selected=rng.choice(labels,self.batch_size//4,replace=len(labels)<self.batch_size//4)
            indices=[]
            for label in selected:
                contexts=self.groups[int(label)]
                for context_index in rng.integers(len(contexts),size=4):
                    pool=contexts[int(context_index)]
                    indices.append(int(pool[rng.integers(len(pool))]))
            if position>=self.start_offset:
                yield indices


def checkpoint(path, model, encoder, ema_model, ema_encoder, optimizer, step, args, best):
    payload = {'model': model.state_dict(), 'encoder': encoder.state_dict(),
               'ema_model': ema_model.state_dict(), 'ema_encoder': ema_encoder.state_dict(),
               'optimizer': optimizer.state_dict(), 'step': step, 'args': vars(args), 'best_validation': best,
               'contract': args.training_contract,
               'torch_rng': torch.get_rng_state(), 'numpy_rng': np.random.get_state(),
               'python_rng': random.getstate(), 'shared_flow_noise_rng': SHARED_FLOW_RNG.get_state(),
               'preprocessing': json.loads((args.manifest_dir / 'arrays' / f'fold_{args.fold}' / 'preprocessing.json').read_text()),
               'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def train(args):
    from pretrain_losses import supervised_contrastive_loss, soft_cross_modal_loss
    from models_sra import compute_sra_loss
    seed_all(args.seed)
    device = torch.device(args.device)
    apply_gpu_profile(args, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = ('reproduction/gdp_seen_train.py', 'reproduction/gdp_seen_data.py',
             'reproduction/gdp_train.py', 'reproduction/gdp_data.py', 'reproduction/gdp_encoders.py',
             'reproduction/pretrain_losses.py', 'fm_encoders.py', 'models_sra.py', 'models.py',
             'train_autoencoder.py', 'utils.py', 'xbert.py', 'config_encoder.json', 'config_decoder.json',
             'dataloaders/vocab_bpe_300_sc.txt')
    args.source_sha256 = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in paths}
    training = CachedPairs(args, 'train')
    validation = CachedPairs(args, 'val')
    if args.n_genes != training.base.n_genes or args.n_genes != validation.base.n_genes:
        raise ValueError('Encoder gene width differs from the fold-specific preprocessing')
    contract_keys = ['fold', 'representation', 'n_genes', 'seed', 'batch_size', 'pretrain_steps',
                     'flow_steps', 'lr', 'encoder_lr_multiplier', 'sra_weight', 'validate_every',
                     'resident_cache', 'fused_optimizer', 'tf32', 'gpu_profile_sha256']
    args.training_contract = {key: getattr(args, key) for key in contract_keys}
    args.training_contract['source_sha256'] = args.source_sha256
    args.training_contract['sampler'] = 'uniform compound -> uniform condition -> uniform within-condition RNA/image pair; 8 compounds x 4 draws/batch'
    args.training_contract['flow_randomness'] = 'independent dedicated Torch generator seed+17001, excluding representation dropout'
    args.training_contract['preprocessing_sha256'] = hashlib.sha256(
        json.dumps(training.base.preprocessing, sort_keys=True).encode()).hexdigest()
    args.training_contract['feature_config'] = json.loads((args.cache_dir / 'image_config.json').read_text())
    args.training_contract['molecular_cache'] = {key: training.molecules[key]
        for key in ['smiles', 'seed', 'ae_checkpoint', 'augmentations']}
    previous_config = args.output_dir / 'config.json'
    if previous_config.exists():
        previous = json.loads(previous_config.read_text())
        if previous.get('training_contract') != args.training_contract:
            raise ValueError('Run settings or preprocessing changed; choose a fresh output directory')
        if not args.resume:
            raise ValueError('Run directory already exists; use --resume for the unchanged protocol')
    save_json(previous_config, vars(args))
    save_json(args.output_dir / 'preprocessing.json', training.base.preprocessing)
    bank = None
    if args.resident_cache:
        from revision_gpu_data import ResidentFeatureBank
        bank = ResidentFeatureBank(args, device)
        save_json(args.output_dir / 'resident_cache.json', bank.metadata)
    val_loader = training_loader(validation, args, bank)
    encoder = make_encoder(args).to(device)
    sampler = BalancedBatches(training.base.pairs, args.batch_size,
                              args.pretrain_steps, args.seed)
    loader = training_loader(training, args, bank, sampler)
    optimizer = make_adamw(encoder.parameters(), lr=3e-4, fused=args.fused_optimizer)
    pretrain_path = args.output_dir / 'encoder_pretrained.pt'
    if pretrain_path.exists():
        pretrained = torch.load(pretrain_path, map_location='cpu', weights_only=False)
        if pretrained.get('contract') != args.training_contract:
            raise ValueError('Encoder pretraining belongs to another run contract')
        encoder.load_state_dict(pretrained['encoder'])
        del pretrained
    else:
        encoder.train()
        for step, batch in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            with amp(device):
                features = encode_batch(encoder, batch, device)
                labels = batch['drug_label'].to(device)
                conditions = batch['condition_label'].to(device)
                contrastive = supervised_contrastive_loss(features['rna_embedding'].float(), labels, 0.15)
                cross_modal = soft_cross_modal_loss(features['rna_embedding'].float(),
                    features['image_embedding'].float(), conditions, labels, temperature=0.1)
                loss = contrastive + 0.3 * cross_modal
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Phase 1 nonfinite loss at step {step}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            optimizer.step()
            if step % args.log_every == 0 or step == 1:
                print(json.dumps({'phase': 'pretrain', 'step': step, 'loss': loss.item()}), flush=True)
            del batch
        temporary = pretrain_path.with_suffix('.tmp')
        torch.save({'encoder': encoder.state_dict(), 'contract': args.training_contract}, temporary)
        temporary.replace(pretrain_path)
    del optimizer, loader
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    # Same initial molecular generator across representations for a given seed.
    seed_all(args.seed + 7001)
    model = make_flow(args)
    generator_sha256=state_digest(model.state_dict())
    save_json(args.output_dir / 'generator_initialization.json', {'seed':args.seed,'initialization_seed':args.seed+7001,'full_state_sha256':generator_sha256})
    model=model.to(device)
    global SHARED_FLOW_RNG
    SHARED_FLOW_RNG=torch.Generator(device=device).manual_seed(args.seed+17001)
    ema_model = deepcopy(model).eval().requires_grad_(False)
    ema_encoder = deepcopy(encoder).eval().requires_grad_(False)
    optimizer = make_adamw([
        {'params': model.parameters(), 'lr': args.lr},
        {'params': encoder.parameters(), 'lr': args.lr * args.encoder_lr_multiplier}], fused=args.fused_optimizer)
    initial_step, best = 0, float('inf')
    last = args.output_dir / 'last.pt'
    if args.resume and last.exists():
        state = torch.load(last, map_location='cpu', weights_only=False)
        if state.get('contract') != args.training_contract:
            raise ValueError('Resume checkpoint belongs to another run contract')
        for name, target in [('model', model), ('encoder', encoder), ('ema_model', ema_model), ('ema_encoder', ema_encoder)]:
            target.load_state_dict(state[name])
        optimizer.load_state_dict(state['optimizer'])
        initial_step, best = state['step'], state['best_validation']
        torch.set_rng_state(state['torch_rng'].cpu())
        np.random.set_state(state['numpy_rng'])
        random.setstate(state['python_rng'])
        SHARED_FLOW_RNG.set_state(state['shared_flow_noise_rng'].cpu())
        if state['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
        del state
    sampler = BalancedBatches(training.base.pairs, args.batch_size,
                              args.flow_steps - initial_step, args.seed + 1000, start_offset=initial_step)
    loader = training_loader(training, args, bank, sampler)
    parameter_counts = {'encoder': sum(p.numel() for p in encoder.parameters()),
                        'generator': sum(p.numel() for p in model.parameters())}
    save_json(args.output_dir / 'parameters.json', parameter_counts)
    start = time.monotonic()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    logged_step, logged_time = initial_step, start
    with (args.output_dir / 'training.jsonl').open('a') as log:
        for step, batch in enumerate(loader, initial_step + 1):
            model.train()
            encoder.train()
            fraction = step / max(args.flow_steps, 1)
            multiplier = max(0.01, 0.5 * (1 + math.cos(math.pi * fraction)))
            optimizer.param_groups[0]['lr'] = args.lr * multiplier
            optimizer.param_groups[1]['lr'] = args.lr * args.encoder_lr_multiplier * multiplier
            optimizer.zero_grad(set_to_none=True)
            x = batch['latent'].to(device)
            noise = torch.randn(x.shape, generator=SHARED_FLOW_RNG, device=device)
            t = torch.rand(len(x), generator=SHARED_FLOW_RNG, device=device)
            xt = (1 - t[:, None, None, None]) * noise + t[:, None, None, None] * x
            with amp(device):
                features = encode_batch(encoder, batch, device)
                y = features['y']
                choice = torch.rand(len(x), generator=SHARED_FLOW_RNG, device=device)
                modality_mask = torch.ones_like(y)
                modality_mask[choice < 0.1, :, :128] = 0
                modality_mask[(choice >= 0.1) & (choice < 0.2), :, 128:] = 0
                y = y * modality_mask
                prediction, student = model(xt, t * 999, y=y, pad_mask=features['pad_mask'])
                flow_loss = torch.nn.functional.mse_loss(prediction.float(), x - noise)
                # Same noise trajectory; t increases towards data in rectified flow.
                teacher_t = (t + torch.rand(t.shape, generator=SHARED_FLOW_RNG, device=device) * 0.05).clamp(max=1)
                teacher_x = (1 - teacher_t[:, None, None, None]) * noise + teacher_t[:, None, None, None] * x
                with torch.no_grad():
                    _, teacher = ema_model(teacher_x, teacher_t * 999, y=y.detach(),
                                           pad_mask=features['pad_mask'], teacher_mode=True)
                sra = compute_sra_loss(student, teacher, model.sra_projection_head)
                loss = flow_loss + args.sra_weight * sra
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite flow loss at step {step}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(encoder.parameters()), 1.0)
            optimizer.step()
            update_ema(ema_model, model, foreach=args.fused_optimizer)
            update_ema(ema_encoder, encoder, foreach=args.fused_optimizer)
            if step % args.log_every == 0 or step == initial_step + 1:
                entry = {'step': step, 'flow_loss': flow_loss.item(), 'sra_loss': sra.item(),
                         'elapsed_seconds': time.monotonic() - start}
                if step==1:
                    entry['first_batch_latent_sha256']=tensor_digest(x)
                    entry['first_batch_noise_sha256']=tensor_digest(noise)
                    entry['first_batch_t_sha256']=tensor_digest(t)
                now = time.monotonic()
                entry.update(samples_per_second=(step - logged_step) * args.batch_size / max(now - logged_time, 1e-9),
                             batch_size=args.batch_size, **gpu_memory_stats(device))
                logged_step, logged_time = step, now
                print(json.dumps(entry), flush=True)
                log.write(json.dumps(entry) + '\n')
                log.flush()
            if step % args.validate_every == 0 or step == args.flow_steps:
                score = validation_loss(ema_model, ema_encoder, val_loader, device)
                print(json.dumps({'step': step, 'validation_flow_loss': score}), flush=True)
                if score < best:
                    best = score
                    checkpoint(args.output_dir / 'best.pt', model, encoder, ema_model, ema_encoder,
                               optimizer, step, args, best)
                checkpoint(last, model, encoder, ema_model, ema_encoder, optimizer, step, args, best)
            del batch
    save_json(args.output_dir / 'training_complete.json', {'steps': args.flow_steps, 'best_validation': best})



def parser():
    from gdp_train import parser as original_parser
    return original_parser()


def main():
    args=parser().parse_args()
    if args.command!='train':
        raise ValueError('This isolated adapter implements train only')
    train(args)

if __name__=='__main__': main()
