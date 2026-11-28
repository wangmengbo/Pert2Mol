"""Matched round-1 experiments on a fixed compound-held-out manifest.

Commands: cache (frozen features only), train, smoke. Run compute-intensive
commands in SLURM. Outputs contain the exact split/preprocessing/model settings.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AE = ROOT / 'checkpoints/checkpoint_autoencoder.ckpt'
DEFAULT_PHENOM = ROOT / 'checkpoints/OpenPhenom'


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False) + '\n')
    temporary.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def path_key(path):
    return hashlib.sha256(str(path).encode()).hexdigest()


def load_image_backbone(snapshot):
    """Load the pinned local model with all its relative Python dependencies.

    The installed transformers loader copies only direct imports from a local
    snapshot, omitting nested dependencies such as masking.py. Import the intact
    snapshot as a package instead, using its published model/config classes.
    """
    import importlib
    import sys
    import types
    snapshot = Path(snapshot).resolve()
    for filename in ('config.json', 'model.safetensors', 'huggingface_mae.py', 'masking.py'):
        if not (snapshot / filename).is_file():
            raise FileNotFoundError(snapshot / filename)
    package_name = '_revision_openphenom_' + path_key(snapshot)[:12]
    if package_name not in sys.modules:
        package = types.ModuleType(package_name)
        package.__path__ = [str(snapshot)]
        sys.modules[package_name] = package
    module = importlib.import_module(package_name + '.huggingface_mae')
    return module.MAEModel.from_pretrained(str(snapshot), local_files_only=True)


def amp(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()


def load_ae(checkpoint, device):
    from train_autoencoder import pert2mol_autoencoder
    from utils import regexTokenizer
    config = {'bert_config_decoder': str(ROOT / 'config_decoder.json'),
              'bert_config_encoder': str(ROOT / 'config_encoder.json'), 'embed_dim': 256}
    model = pert2mol_autoencoder(config=config, no_train=True, use_linear=True,
        tokenizer=regexTokenizer(str(ROOT / 'dataloaders/vocab_bpe_300_sc.txt'), max_len=127))
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    weights = state.get('model', state.get('state_dict', state))
    incompatible = model.load_state_dict(weights, strict=False)
    if incompatible.missing_keys:
        raise RuntimeError(f'Incomplete molecular autoencoder: {incompatible.missing_keys}')
    model.requires_grad_(False).eval().to(device)
    return model


def load_image(path):
    import tifffile
    channels = []
    for channel_path in str(path).split('|'):
        image = np.asarray(tifffile.imread(channel_path), dtype=np.float32).squeeze()
        if image.ndim == 2:
            channels.append(image)
        elif image.ndim == 3:
            images = image if image.shape[0] <= 5 else image.transpose(2, 0, 1)
            channels.extend(images)
        else:
            raise ValueError(f'Unsupported image shape {image.shape}: {channel_path}')
    array = np.stack(channels[:4])
    if len(array) != 4:
        raise ValueError(f'Expected 4 channels: {path}')
    low, high = array.min(axis=(1, 2), keepdims=True), array.max(axis=(1, 2), keepdims=True)
    array = (array - low) / np.maximum(high - low, 1e-8)
    return torch.nn.functional.interpolate(torch.from_numpy(array)[None], size=(256, 256),
                                           mode='bilinear', align_corners=False)[0]


class ImagePaths(Dataset):
    def __init__(self, paths):
        self.paths = paths
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, index):
        return self.paths[index], load_image(self.paths[index])


def cache_features(args):
    from rdkit import Chem
    from utils import AE_SMILES_encoder
    device = torch.device(args.device)
    seed_all(args.seed)
    directory = args.cache_dir
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'images').mkdir(exist_ok=True)
    images = pd.read_csv(args.manifest_dir / 'images.csv')
    column = next((c for c in ['file_path', 'image_path', 'path'] if c in images), None)
    if column is None:
        raise ValueError(f'Image manifest lacks path column: {list(images)}')
    paths = sorted(set(images[column].dropna().astype(str)))
    image_config = {'foundation': str(args.openphenom), 'snapshot': args.openphenom.name,
                    'size': 256, 'channels': 4, 'normalization': 'per-channel minmax',
                    'tokens': 'vit.forward_features excluding CLS; no spatial pooling'}
    config_path = directory / 'image_config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != image_config:
        raise ValueError('Feature cache configuration differs; use another cache directory')
    save_json(config_path, image_config)
    missing = [p for p in paths if not (directory / 'images' / f'{path_key(p)}.npy').exists()]
    if missing:
        backbone = load_image_backbone(args.openphenom).eval().requires_grad_(False).to(device)
        loader = DataLoader(ImagePaths(missing), batch_size=args.image_batch_size,
                            num_workers=args.workers, pin_memory=True)
        for batch_index, (batch_paths, tensors) in enumerate(loader):
            with torch.no_grad(), amp(device):
                patches = backbone.encoder.vit_backbone.forward_features(tensors.to(device))[:, 1:]
            for p, features in zip(batch_paths, patches.float().cpu().numpy()):
                target = directory / 'images' / f'{path_key(p)}.npy'
                with target.with_suffix('.tmp').open('wb') as handle:
                    np.save(handle, features.astype(np.float16))
                target.with_suffix('.tmp').replace(target)
            if batch_index % 20 == 0:
                print(f'Cached image batches {batch_index + 1}/{len(loader)}', flush=True)
        del backbone
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    compounds = pd.read_csv(args.manifest_dir / 'compounds.csv')
    smiles = sorted(set(compounds.canonical_smiles))
    model = load_ae(args.ae_checkpoint, device)
    molecular = []
    for index, smi in enumerate(smiles):
        molecule = Chem.MolFromSmiles(smi)
        variants = [smi]
        for augmentation in range(args.smiles_augmentations - 1):
            order = np.random.permutation(molecule.GetNumAtoms()).tolist()
            variants.append(Chem.MolToSmiles(Chem.RenumberAtoms(molecule, order), canonical=False))
        with torch.no_grad(), amp(device):
            latents = AE_SMILES_encoder(variants, model).permute(0, 2, 1).unsqueeze(-1)
        molecular.append(latents.float().cpu())
        print(f'Encoded molecule {index + 1}/{len(smiles)}', flush=True)
    payload = {'smiles': smiles, 'latents': torch.stack(molecular), 'seed': args.seed,
               'ae_checkpoint': str(args.ae_checkpoint), 'augmentations': args.smiles_augmentations}
    torch.save(payload, directory / 'molecules.pt')
    save_json(directory / 'complete.json', {'images': len(paths), 'compounds': len(smiles),
                                           'label_training_performed': False, 'image_config': image_config})


class CachedPairs(Dataset):
    def __init__(self, args, split):
        from gdp_data import RevisionPairedDataset
        self.base = RevisionPairedDataset(args.manifest_dir, args.fold, split,
                                          sampling='pair' if split == 'train' else 'condition',
                                          load_images=False)
        self.cache_dir = args.cache_dir
        self.molecules = torch.load(args.cache_dir / 'molecules.pt', map_location='cpu', weights_only=False)
        self.smiles_index = {s: i for i, s in enumerate(self.molecules['smiles'])}
        self.split = split
        self.frame = self.base.frame
    def __len__(self):
        return len(self.base)
    def __getitem__(self, index):
        result = self.base[index]
        for state in ['control', 'treatment']:
            image_path = result[f'{state}_image_path']
            result[f'{state}_patches'] = torch.from_numpy(np.load(
                self.cache_dir / 'images' / f'{path_key(image_path)}.npy').astype(np.float32))
        molecule = self.molecules['latents'][self.smiles_index[result['target_smiles']]]
        augmentation = random.randrange(len(molecule)) if self.split == 'train' else 0
        result['latent'] = molecule[augmentation]
        # DataLoader cannot collate None metadata values.
        return {k: ('' if v is None else v) for k, v in result.items()}


class BalancedBatches(Sampler):
    def __init__(self, labels, batch_size, batches, seed, start_offset=0):
        self.groups = {label: np.flatnonzero(np.asarray(labels) == label) for label in set(labels)}
        self.batch_size, self.batches, self.seed = batch_size, batches, seed
        self.start_offset = start_offset
    def __len__(self):
        return self.batches
    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        labels = sorted(self.groups)
        for position in range(self.start_offset + self.batches):
            selected = rng.choice(labels, size=max(1, self.batch_size // 4), replace=len(labels) < self.batch_size // 4)
            indices = np.concatenate([rng.choice(self.groups[label], size=4, replace=len(self.groups[label]) < 4)
                                      for label in selected])[:self.batch_size]
            if position >= self.start_offset:
                yield indices.tolist()


def encode_batch(encoder, batch, device):
    return encoder(*(batch[k].to(device, non_blocking=True) for k in ['control_rna', 'treatment_rna',
                                                  'control_patches', 'treatment_patches']))


@torch.no_grad()
def update_ema(destination, source, decay=0.9999, foreach=False):
    if foreach:
        pairs = list(zip(destination.parameters(), source.parameters()))
        groups = {}
        for target, value in pairs:
            groups.setdefault((target.device, target.dtype), ([], []))
            groups[(target.device, target.dtype)][0].append(target)
            groups[(target.device, target.dtype)][1].append(value)
        for targets, values in groups.values():
            torch._foreach_mul_(targets, decay)
            torch._foreach_add_(targets, values, alpha=1 - decay)
    else:
        for target, value in zip(destination.parameters(), source.parameters()):
            target.mul_(decay).add_(value, alpha=1 - decay)
    for target, value in zip(destination.buffers(), source.buffers()):
        target.copy_(value)


def make_adamw(parameters, lr=1e-4, weight_decay=1e-4, fused=False):
    return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay,
                             **({'fused': True} if fused else {}))


def apply_gpu_profile(args, device):
    """Use one empirically validated batch size across the matched comparison."""
    args.gpu_profile_sha256 = None
    if args.gpu_profile is not None:
        raw = args.gpu_profile.read_bytes()
        profile = json.loads(raw)
        if profile.get('status') != 'complete' or profile.get('inference', {}).get('validated') is not True:
            raise ValueError('GPU profile is incomplete or failed validation')
        size = profile.get('selected_batch_size')
        if not isinstance(size, int) or size < 4 or size % 4:
            raise ValueError('GPU profile lacks a validated batch size divisible by four')
        if device.type != 'cuda':
            raise ValueError('An H100 GPU profile cannot be applied to CPU training')
        properties = torch.cuda.get_device_properties(device)
        gpu = profile.get('gpu', {})
        name = gpu.get('name')
        memory = gpu.get('total_memory_bytes')
        if name != properties.name or not isinstance(memory, int) or properties.total_memory < memory * 0.99:
            raise ValueError('Current GPU does not match the benchmarked GPU memory/type')
        if not (args.resident_cache and args.fused_optimizer and args.tf32):
            raise ValueError('GPU profile requires resident-cache, fused-optimizer and tf32 runtime flags')
        args.batch_size = size
        args.gpu_profile_sha256 = hashlib.sha256(raw).hexdigest()
    if args.tf32:
        torch.set_float32_matmul_precision('high')
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def training_loader(dataset, args, bank=None, sampler=None):
    if bank is not None:
        from revision_gpu_data import ResidentBatches
        return ResidentBatches(bank, dataset, batch_sampler=sampler,
                               batch_size=None if sampler is not None else args.batch_size,
                               training=dataset.split == 'train')
    settings = {'num_workers': args.workers, 'pin_memory': True}
    if args.workers:
        settings.update(persistent_workers=True, prefetch_factor=2)
    if sampler is not None:
        return DataLoader(dataset, batch_sampler=sampler, **settings)
    return DataLoader(dataset, batch_size=args.batch_size, **settings)


def gpu_memory_stats(device):
    if device.type != 'cuda':
        return {}
    total = torch.cuda.get_device_properties(device).total_memory
    return {'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
            'gpu_peak_reserved_bytes': torch.cuda.max_memory_reserved(device),
            'gpu_total_memory_bytes': total,
            'gpu_peak_allocated_fraction': torch.cuda.max_memory_allocated(device) / total}


def make_encoder(args):
    from gdp_encoders import RevisionConditionEncoder
    return RevisionConditionEncoder(representation=args.representation, n_genes=args.n_genes)


def make_flow(args):
    from models_sra import ReTSRA
    return ReTSRA(input_size=127, patch_size=1, in_channels=64, hidden_size=768, depth=12,
                  num_heads=16, learn_sigma=False, cross_attn=256, condition_dim=256,
                  use_sra=True, sra_layer_student=4, sra_layer_teacher=8)


def smoke(args):
    """One real-data backward pass per representation before a training array."""
    from models_sra import compute_sra_loss
    seed_all(args.seed)
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = CachedPairs(args, 'train')
    batch = next(iter(DataLoader(dataset, batch_size=args.batch_size, num_workers=0)))
    reports = []
    for representation in ['paired', 'treatment', 'difference', 'concat']:
        args.representation = representation
        encoder = make_encoder(args).to(device).train()
        model = make_flow(args).to(device).train()
        teacher_model = deepcopy(model).eval().requires_grad_(False)
        optimizer = torch.optim.AdamW(list(model.parameters()) + list(encoder.parameters()), lr=1e-4)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        x = batch['latent'].to(device)
        noise = torch.randn_like(x)
        t = torch.linspace(0.1, 0.8, len(x), device=device)
        xt = (1 - t[:, None, None, None]) * noise + t[:, None, None, None] * x
        with amp(device):
            features = encode_batch(encoder, batch, device)
            prediction, student = model(xt, t * 999, y=features['y'], pad_mask=features['pad_mask'])
            with torch.no_grad():
                clean_t = (t + 0.03).clamp(max=1)
                clean_x = (1 - clean_t[:, None, None, None]) * noise + clean_t[:, None, None, None] * x
                _, teacher = teacher_model(clean_x, clean_t * 999, y=features['y'],
                                           pad_mask=features['pad_mask'], teacher_mode=True)
            loss = torch.nn.functional.mse_loss(prediction.float(), x - noise)
            loss = loss + 0.1 * compute_sra_loss(student, teacher, model.sra_projection_head)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'{representation}: nonfinite loss')
        loss.backward()
        gradients = [p.grad for p in list(model.parameters()) + list(encoder.parameters()) if p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all() for g in gradients):
            raise FloatingPointError(f'{representation}: invalid gradients')
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(encoder.parameters()), 1.0)
        optimizer.step()
        reports.append({'representation': representation, 'loss': loss.item(),
                        'condition_shape': list(features['y'].shape),
                        'gradient_tensors': len(gradients), 'finite_gradients': True,
                        'optimizer_step': True,
                        'peak_reserved_bytes': torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None})
        print(json.dumps(reports[-1]), flush=True)
        del model, encoder, teacher_model, optimizer, gradients, features, loss, prediction, student, teacher
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    save_json(args.output_dir / 'smoke.json', {'fold': args.fold, 'results': reports,
        'gpu': torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu'})


@torch.no_grad()
def validation_loss(model, encoder, loader, device):
    model.eval()
    encoder.eval()
    generator = torch.Generator(device=device).manual_seed(1017)
    total, count = 0.0, 0
    for batch in loader:
        x = batch['latent'].to(device)
        noise = torch.randn(x.shape, generator=generator, device=device)
        t = torch.rand((len(x),), generator=generator, device=device)
        xt = (1 - t[:, None, None, None]) * noise + t[:, None, None, None] * x
        with amp(device):
            encoded = encode_batch(encoder, batch, device)
            prediction, _ = model(xt, t * 999, y=encoded['y'], pad_mask=encoded['pad_mask'])
            loss = torch.nn.functional.mse_loss(prediction.float(), x - noise)
        total += loss.item() * len(x)
        count += len(x)
    if not count:
        raise ValueError('Empty validation split')
    return total / count


def checkpoint(path, model, encoder, ema_model, ema_encoder, optimizer, step, args, best):
    payload = {'model': model.state_dict(), 'encoder': encoder.state_dict(),
               'ema_model': ema_model.state_dict(), 'ema_encoder': ema_encoder.state_dict(),
               'optimizer': optimizer.state_dict(), 'step': step, 'args': vars(args), 'best_validation': best,
               'contract': args.training_contract,
               'torch_rng': torch.get_rng_state(), 'numpy_rng': np.random.get_state(),
               'python_rng': random.getstate(),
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
    source_files = [
        'reproduction/gdp_train.py', 'reproduction/gdp_data.py', 'reproduction/gdp_encoders.py',
        'fm_encoders.py', 'reproduction/pretrain_losses.py', 'models_sra.py', 'models.py',
        'train_autoencoder.py', 'utils.py', 'xbert.py', 'config_encoder.json', 'config_decoder.json',
        'dataloaders/vocab_bpe_300_sc.txt',
    ]
    args.source_sha256 = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in source_files}
    training = CachedPairs(args, 'train')
    validation = CachedPairs(args, 'val')
    if args.n_genes != training.base.n_genes or args.n_genes != validation.base.n_genes:
        raise ValueError('Encoder gene width differs from the fold-specific preprocessing')
    contract_keys = ['fold', 'representation', 'n_genes', 'seed', 'batch_size', 'pretrain_steps',
                     'flow_steps', 'lr', 'encoder_lr_multiplier', 'sra_weight', 'validate_every',
                     'resident_cache', 'fused_optimizer', 'tf32', 'gpu_profile_sha256']
    args.training_contract = {key: getattr(args, key) for key in contract_keys}
    args.training_contract['source_sha256'] = args.source_sha256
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
    sampler = BalancedBatches(training.frame.drug_label.to_numpy(), args.batch_size,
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
    model = make_flow(args).to(device)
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
        if state['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
        del state
    sampler = BalancedBatches(training.frame.drug_label.to_numpy(), args.batch_size,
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
            noise = torch.randn_like(x)
            t = torch.rand(len(x), device=device)
            xt = (1 - t[:, None, None, None]) * noise + t[:, None, None, None] * x
            with amp(device):
                features = encode_batch(encoder, batch, device)
                y = features['y']
                choice = torch.rand(len(x), device=device)
                modality_mask = torch.ones_like(y)
                modality_mask[choice < 0.1, :, :128] = 0
                modality_mask[(choice >= 0.1) & (choice < 0.2), :, 128:] = 0
                y = y * modality_mask
                prediction, student = model(xt, t * 999, y=y, pad_mask=features['pad_mask'])
                flow_loss = torch.nn.functional.mse_loss(prediction.float(), x - noise)
                # Same noise trajectory; t increases towards data in rectified flow.
                teacher_t = (t + torch.rand_like(t) * 0.05).clamp(max=1)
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


def add_shared(parser):
    parser.add_argument('--manifest-dir', type=Path, default=ROOT / 'outputs/gdp/manifests')
    parser.add_argument('--cache-dir', type=Path, default=ROOT / 'outputs/gdp/cache')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    cache = sub.add_parser('cache')
    add_shared(cache)
    cache.add_argument('--openphenom', type=Path, default=DEFAULT_PHENOM)
    cache.add_argument('--ae-checkpoint', type=Path, default=DEFAULT_AE)
    cache.add_argument('--image-batch-size', type=int, default=8)
    cache.add_argument('--smiles-augmentations', type=int, default=16)
    training = sub.add_parser('train')
    add_shared(training)
    training.add_argument('--fold', type=int, default=0)
    training.add_argument('--representation', choices=['paired', 'treatment', 'difference', 'concat'], default='paired')
    training.add_argument('--n-genes', type=int, default=2000)
    training.add_argument('--output-dir', type=Path, required=True)
    training.add_argument('--batch-size', type=int, default=32)
    training.add_argument('--pretrain-steps', type=int, default=2000)
    training.add_argument('--flow-steps', type=int, default=30000)
    training.add_argument('--lr', type=float, default=1e-4)
    training.add_argument('--encoder-lr-multiplier', type=float, default=0.1)
    training.add_argument('--sra-weight', type=float, default=0.1)
    training.add_argument('--validate-every', type=int, default=500)
    training.add_argument('--log-every', type=int, default=50)
    training.add_argument('--resume', action='store_true')
    training.set_defaults(gpu_profile=None, resident_cache=False, fused_optimizer=False, tf32=False)
    smoke_parser = sub.add_parser('smoke')
    add_shared(smoke_parser)
    smoke_parser.add_argument('--fold', type=int, default=0)
    smoke_parser.add_argument('--n-genes', type=int, default=2000)
    smoke_parser.add_argument('--batch-size', type=int, default=32)
    smoke_parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/gdp/smoke')
    return p


if __name__ == '__main__':
    arguments = parser().parse_args()
    if arguments.command == 'cache':
        cache_features(arguments)
    elif arguments.command == 'train':
        train(arguments)
    elif arguments.command == 'smoke':
        smoke(arguments)
