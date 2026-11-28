"""Resumable training for cached paired-phenotype experiments."""

from __future__ import annotations
import argparse, hashlib, json, math, os, random, signal, sys, tempfile, time
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler
from gdp_train import ( amp, apply_gpu_profile, encode_batch, make_adamw,
    make_flow, save_json, seed_all, gpu_memory_stats, update_ema,
    validation_loss, training_loader, CachedPairs as LegacyCachedPairs)
from gdp_seen_data import SeenPairedDataset
REPRESENTATIONS = ("treatment", "difference", "difference_input", "concat", "control_delta_simple")
make_encoder = None
TrainingFingerprintTargets = None
ROOT=Path(__file__).resolve().parents[1]
SHARED_FLOW_RNG=None
FLOW_TEACHER_LOSS=None
RECOVERY_VERSION=2
PAUSE_EXIT_CODE=75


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
    """Original compound/context draws, with an explicit committed cursor.

    Exact recovery requires single-process loading: no worker may consume a
    future batch or molecular-augmentation RNG before the optimizer commits.
    """
    def __init__(self, frame, batch_size, batches, seed, start_offset=0):
        if batch_size < 4 or batch_size % 4:
            raise ValueError('Batch must be divisible by four')
        self.groups = {int(drug): [np.asarray(indices, dtype=np.int64)
            for _, indices in sorted(part.groupby('condition_id').groups.items())]
            for drug, part in frame.groupby('drug_label')}
        self.batch_size, self.batches, self.seed = batch_size, batches, seed
        self.cursor = 0
        self.rng = np.random.default_rng(seed)
        self.labels = np.array(sorted(self.groups))
        self.groups_sha256 = hashlib.sha256(json.dumps({str(k): [v.tolist() for v in vs]
            for k, vs in self.groups.items()}, sort_keys=True).encode()).hexdigest()
        for _ in range(start_offset):
            self._draw()
            self.cursor += 1
    def _draw(self):
        selected = self.rng.choice(self.labels, self.batch_size // 4,
                                   replace=len(self.labels) < self.batch_size // 4)
        indices = []
        for label in selected:
            contexts = self.groups[int(label)]
            for context_index in self.rng.integers(len(contexts), size=4):
                pool = contexts[int(context_index)]
                indices.append(int(pool[self.rng.integers(len(pool))]))
        return indices
    def __len__(self):
        return self.batches - self.cursor
    def __iter__(self):
        while self.cursor < self.batches:
            indices = self._draw()
            self.cursor += 1
            yield indices
    def state_dict(self):
        return {'batch_size': self.batch_size, 'batches': self.batches,
                'seed': self.seed, 'cursor': self.cursor,
                'groups_sha256': self.groups_sha256,
                'numpy_bit_generator': deepcopy(self.rng.bit_generator.state)}
    def load_state_dict(self, state):
        for key in ('batch_size', 'batches', 'seed', 'groups_sha256'):
            if state.get(key) != getattr(self, key):
                raise ValueError('Recovery sampler contract differs: ' + key)
        if not isinstance(state.get('cursor'), int) or not 0 <= state['cursor'] <= self.batches:
            raise ValueError('Invalid recovery sampler cursor')
        self.cursor = state['cursor']
        self.rng.bit_generator.state = deepcopy(state['numpy_bit_generator'])


class CleanPause(Exception):
    """A complete optimizer step and recovery state were durably saved."""


class PauseController:
    def __init__(self, args):
        self.started = time.monotonic()
        self.max_seconds = args.max_runtime_seconds
        self.stop_phase = args.stop_after_phase
        self.stop_step = args.stop_after_step
        self.reason = None
        self.checkpoint_seconds = args.checkpoint_seconds
        self.last_checkpoint = self.started
    def checkpoint_due(self):
        return bool(self.checkpoint_seconds and time.monotonic() - self.last_checkpoint >= self.checkpoint_seconds)
    def request(self, signum, frame=None):
        # Signal handlers never perform Torch operations or interrupt a save.
        self.reason = 'signal:' + signal.Signals(signum).name
    def requested(self, phase, step):
        if self.reason is None and self.max_seconds and time.monotonic() - self.started >= self.max_seconds:
            self.reason = 'runtime_budget'
        if self.reason is None and self.stop_phase == phase and self.stop_step and step >= self.stop_step:
            self.reason = 'requested_safe_step'
        return self.reason is not None


@contextmanager
def installed_pause_signals(controller):
    previous = {}
    for name in ('SIGUSR1', 'SIGTERM', 'SIGINT'):
        signum = getattr(signal, name)
        previous[signum] = signal.getsignal(signum)
        signal.signal(signum, controller.request)
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def atomic_torch_save(payload, path, retain_previous=False):
    """Fsync an independent temporary file; retain the preceding valid state."""
    path = Path(path)
    fd, filename = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    temporary = Path(filename)
    try:
        with os.fdopen(fd, 'wb') as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if retain_previous and path.exists():
            os.replace(path, path.with_name(path.stem + '.previous' + path.suffix))
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary.exists():
            temporary.unlink()


def durable_json_save(path, value):
    """Initialization metadata must be fsynced before its atomic publication."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as handle:
        json.dump(value, handle, indent=2, default=str, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def rng_state():
    return {'torch_rng': torch.get_rng_state(), 'numpy_rng': np.random.get_state(),
            'python_rng': random.getstate(),
            'shared_flow_noise_rng': SHARED_FLOW_RNG.get_state() if SHARED_FLOW_RNG is not None else None,
            'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    torch.set_rng_state(state['torch_rng'].cpu())
    np.random.set_state(state['numpy_rng'])
    random.setstate(state['python_rng'])
    if state['shared_flow_noise_rng'] is not None:
        if SHARED_FLOW_RNG is None:
            raise ValueError('Flow RNG is not initialized')
        SHARED_FLOW_RNG.set_state(state['shared_flow_noise_rng'].cpu())
    if state['cuda_rng'] is not None:
        if len(state['cuda_rng']) != torch.cuda.device_count():
            raise ValueError('Visible CUDA device count changed during recovery')
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda_rng']])


def exact_iterator(loader):
    # DataLoader iterator construction draws a base seed even with workers=0.
    # This operational draw must not advance the scientific model RNG on resume.
    state = rng_state()
    iterator = iter(loader)
    restore_rng(state)
    return iterator


def load_recovery(path, contract):
    errors = []
    for candidate in (path, path.with_name(path.stem + '.previous' + path.suffix)):
        if not candidate.exists():
            continue
        try:
            state = torch.load(candidate, map_location='cpu', weights_only=False)
        except Exception as error:
            errors.append(f'{candidate.name}: {type(error).__name__}: {error}')
            continue
        if state.get('contract') != contract or state.get('recovery_version') != RECOVERY_VERSION:
            raise ValueError('Recovery checkpoint scientific contract differs; refuse to restart')
        if state.get('phase') not in ('pretrain', 'flow') or state.get('sampler', {}).get('cursor') != state.get('step'):
            raise ValueError('Recovery checkpoint has inconsistent phase/cursor')
        if candidate != path:
            print(json.dumps({'recovery_fallback': str(candidate), 'primary_errors': errors}), flush=True)
        return state
    raise FileNotFoundError('Resume requires a valid recovery checkpoint; refusing a silent restart. ' + '; '.join(errors))


def initialization_checkpoint(args, path):
    """First durable run artifact: initialization is still zero optimizer steps."""
    atomic_torch_save({'recovery_version': RECOVERY_VERSION,
        'contract': args.training_contract, 'phase': 'initialization', 'step': 0,
        'pretrain_steps_completed': 0, 'flow_steps_completed': 0, **rng_state()}, path)
    record_recovery_progress(args, 'initialization', 0, checkpoint_name=path.name)


def load_initialization(args, path):
    # Only our initialization metadata may exist. Never adopt legacy results or
    # restart a run that contains any scientific state, even with a valid stub.
    allowed = {'initialization.pt', 'config.json', 'recovery_progress.json',
               'preprocessing.json', 'resident_cache.json',
               'encoder_initialization.json', 'training_fingerprint_targets.json'}
    for item in args.output_dir.iterdir():
        metadata_tmp = item.name.endswith('.tmp') and item.name[:-4] in allowed
        initial_state_tmp = item.name.startswith('recovery.pt.') and item.name.endswith('.tmp')
        if item.is_dir() or item.name not in allowed and not metadata_tmp and not initial_state_tmp:
            raise ValueError('Initialization-only recovery refuses existing scientific/unknown artifacts: ' + item.name)
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state.get('contract') != args.training_contract or state.get('recovery_version') != RECOVERY_VERSION:
        raise ValueError('Initialization recovery source/data/scientific contract differs')
    if state.get('phase') != 'initialization' or state.get('step') != 0 or state.get('pretrain_steps_completed') != 0 or state.get('flow_steps_completed') != 0:
        raise ValueError('Initialization recovery is not a verified zero-step state')
    if any(key in state for key in ('model', 'encoder', 'optimizer', 'ema_model', 'ema_encoder')):
        raise ValueError('Initialization recovery must not contain trained scientific state')
    restore_rng(state)
    print(json.dumps({'initialization_only_recovery': str(path), 'committed_optimizer_steps': 0}), flush=True)


def checkpoint(path, model, encoder, ema_model, ema_encoder, optimizer, step, args, best):
    payload = {'model': model.state_dict(), 'encoder': encoder.state_dict(),
               'ema_model': ema_model.state_dict(), 'ema_encoder': ema_encoder.state_dict(),
               'optimizer': optimizer.state_dict(), 'step': step, 'args': vars(args),
               'best_validation': best, 'contract': args.training_contract,
               'phase': 'flow', 'recovery_version': RECOVERY_VERSION,
               'sampler': args._active_sampler.state_dict(), **rng_state(),
               'preprocessing': json.loads((args.manifest_dir / 'arrays' / f'fold_{args.fold}' / 'preprocessing.json').read_text())}
    # Runtime-only live objects must never be serialized in args.
    payload['args'] = {key: value for key, value in vars(args).items() if not key.startswith('_')}
    atomic_torch_save(payload, path, retain_previous=path.name == 'recovery.pt')
    if path.name == 'recovery.pt':
        record_recovery_progress(args, 'flow', step)


def record_recovery_progress(args, phase, step, checkpoint_name='recovery.pt'):
    args._pause.last_checkpoint = time.monotonic()
    path = args.output_dir / 'recovery_progress.json'
    value = {'phase': phase, 'step': step, 'checkpoint': checkpoint_name,
             'pretrain_steps': args.pretrain_steps, 'flow_steps': args.flow_steps,
             'checkpoint_saved_unix': time.time(), 'contract_sha256':
             hashlib.sha256(json.dumps(args.training_contract, sort_keys=True).encode()).hexdigest()}
    durable_json_save(path, value)


def phase1_checkpoint(path, encoder, optimizer, sampler, step, args):
    atomic_torch_save({'encoder': encoder.state_dict(), 'optimizer': optimizer.state_dict(),
                      'contract': args.training_contract, 'phase': 'pretrain',
                      'step': step, 'sampler': sampler.state_dict(),
                      'recovery_version': RECOVERY_VERSION, **rng_state()}, path, retain_previous=True)
    record_recovery_progress(args, 'pretrain', step)


def clean_pause(args, phase, step):
    save_json(args.output_dir / 'recovery_status.json', {
        'state': 'paused', 'phase': phase, 'step': step,
        'reason': args._pause.reason, 'checkpoint': 'recovery.pt', 'exit_code': PAUSE_EXIT_CODE})
    raise CleanPause(f'{phase} paused at committed step {step}: {args._pause.reason}')


def encoder_contract(args):
    return {'variant': args.representation, 'gate_init': args.gate_init,
        'paired_residual': 'exact treatment trunk/fusion with two parameter-free bidirectional contrast-attention residuals per modality',
        'attention_temperature': args.attention_temperature,
        'zero_gate_nesting': 'exact shared-weight treatment forward in eval mode',
        'legacy_arms': 'unchanged RevisionConditionEncoder wrapped by identical optional molecular heads',
        'molecular_alignment': args.molecular_alignment,
        'molecular_head_initialization_seed': args.seed + 6001,
        'molecular_pretrain_weight': args.molecular_pretrain_weight,
        'molecular_flow_weight': args.molecular_flow_weight,
        'output_shape': [2,256]}


def projection_gradient_alignment(encoder, flow_loss, molecular_loss):
    """Low-frequency local alignment diagnostic; does not change gradients."""
    params = [encoder.rna_encoder.trunk.control_projector[1].weight,
              encoder.rna_encoder.trunk.treatment_projector[1].weight,
              encoder.image_encoder.projection[1].weight]
    flow_grad = torch.autograd.grad(flow_loss, params, retain_graph=True, allow_unused=False)
    aux_grad = torch.autograd.grad(molecular_loss, params, retain_graph=True, allow_unused=False)
    a = torch.cat([value.detach().float().flatten() for value in flow_grad])
    b = torch.cat([value.detach().float().flatten() for value in aux_grad])
    return {'diagnostic_scope':'three shared modality output-projection weight matrices',
            'flow_projection_gradient_norm':float(a.norm()),
            'unweighted_aux_projection_gradient_norm':float(b.norm()),
            'flow_aux_projection_gradient_cosine':float(torch.nn.functional.cosine_similarity(a[None], b[None]))}


def encoder_diagnostics(encoder, features):
    result = {}
    if hasattr(encoder, 'gate_values') and encoder.gate_values():
        result['gates'] = encoder.gate_values()
        result['gate_gradients'] = {name: module.raw_gates.grad.detach().float().cpu().tolist()
            if module.raw_gates.grad is not None else None
            for name, module in [('rna', encoder.rna_encoder), ('image', encoder.image_encoder)]}
    for name in ['rna', 'image']:
        values = features[name + '_states'].detach().float()
        result[name + '_slot_norms'] = values.norm(dim=-1).mean(dim=0).cpu().tolist()
        result[name + '_slot_cosine'] = float(torch.nn.functional.cosine_similarity(values[:,0], values[:,1]).mean())
    return result


def _train(args):
    from pretrain_losses import supervised_contrastive_loss, soft_cross_modal_loss
    from models_sra import compute_sra_loss
    seed_all(args.seed)
    device = torch.device(args.device)
    apply_gpu_profile(args, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shared = ('reproduction/conditional_train.py', 'reproduction/gdp_train.py', 'fm_encoders.py',
              'models_sra.py', 'models.py', 'reproduction/pretrain_losses.py')
    args.source_sha256 = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                         for name in (*shared, *args.adapter_sources)}
    training = CachedPairs(args, 'train')
    validation = CachedPairs(args, 'val')
    if args.n_genes != training.base.n_genes or args.n_genes != validation.base.n_genes:
        raise ValueError('Encoder gene width differs from the fold-specific preprocessing')
    contract_keys = ['fold', 'representation', 'n_genes', 'seed', 'batch_size', 'pretrain_steps',
                     'flow_steps', 'schedule_steps', 'selection_weights', 'ema_decay', 'gate_init', 'lr', 'encoder_lr_multiplier', 'sra_weight', 'validate_every',
                     'resident_cache', 'fused_optimizer', 'tf32', 'gpu_profile_sha256', 'workers',
                     'attention_temperature', 'molecular_alignment', 'molecular_pretrain_weight', 'molecular_flow_weight']
    args.training_contract = {key: getattr(args, key) for key in contract_keys}
    if args.encoder_freeze_steps:
        args.training_contract['encoder_freeze_steps'] = args.encoder_freeze_steps
    if args.generator_freeze_steps:
        args.training_contract['generator_freeze_steps'] = args.generator_freeze_steps
    if args.conditioning_lr is not None:
        args.training_contract['conditioning_lr'] = args.conditioning_lr
    if args.pretrain_lr != 3e-4:
        args.training_contract['pretrain_lr'] = args.pretrain_lr
    args.training_contract['source_sha256'] = args.source_sha256
    args.training_contract['recovery_version'] = RECOVERY_VERSION
    args.training_contract['initialization_recovery'] = 'durable zero-step initialization RNG precedes config/bank/model; existing scientific state excludes restart'
    args.training_contract['loader_rng'] = 'single-process iterator construction excludes operational base-seed draws'
    args.training_contract['sampler_recovery'] = 'committed whole-batch cursor and NumPy bit-generator state'
    args.training_contract['validation_split'] = 'val only; test never evaluated during pilot'
    args.training_contract['checkpoint_selection'] = 'validation flow loss using common preflight weights; decoded screening uses final last.pt'
    args.training_contract['architecture'] = encoder_contract(args)
    args.training_contract['sampler'] = 'uniform compound -> uniform condition -> uniform within-condition RNA/image pair; 8 compounds x 4 draws/batch'
    args.training_contract['flow_randomness'] = 'independent dedicated Torch generator seed+17001, excluding representation dropout'
    args.training_contract['preprocessing_sha256'] = hashlib.sha256(
        json.dumps(training.base.preprocessing, sort_keys=True).encode()).hexdigest()
    args.training_contract['feature_config'] = json.loads((args.cache_dir / 'image_config.json').read_text())
    args.training_contract['molecular_cache'] = {key: training.molecules[key]
        for key in ['smiles', 'seed', 'ae_checkpoint', 'augmentations']}
    args.training_contract['input_fingerprints'] = {
        'train_pairs': hashlib.sha256(training.base.pairs.to_json(orient='split').encode()).hexdigest(),
        'validation_pairs': hashlib.sha256(validation.base.pairs.to_json(orient='split').encode()).hexdigest(),
        'molecular_latents': tensor_digest(training.molecules['latents'])
            if 'latents' in training.molecules else None}
    # These are the already permitted materialized train/validation arrays;
    # this code neither discovers nor reads sealed evaluation expression.
    arrays_dir = args.manifest_dir / 'arrays' / f'fold_{args.fold}'
    for filename in ('expression.npy', 'row_positions.npy'):
        path = arrays_dir / filename
        if path.exists():
            digest = hashlib.sha256()
            with path.open('rb') as handle:
                while block := handle.read(1024 * 1024):
                    digest.update(block)
            args.training_contract['input_fingerprints'][filename] = digest.hexdigest()
    targets = TrainingFingerprintTargets(training.base.pairs, device) if args.molecular_alignment else None
    args.training_contract['flow_gradient_clipping_scope'] = 'Trainable generator/encoder parameters only; frozen auxiliary head gradient buffers cleared before flow'
    args.training_contract['molecular_targets'] = targets.metadata if targets is not None else None
    previous_config = args.output_dir / 'config.json'
    if previous_config.exists():
        previous = json.loads(previous_config.read_text())
        if previous.get('training_contract') != args.training_contract:
            raise ValueError('Run settings or preprocessing changed; choose a fresh output directory')
        if not args.resume:
            raise ValueError('Run directory already exists; use --resume for the unchanged protocol')
    recovery_path = args.output_dir / 'recovery.pt'
    previous_recovery_path = args.output_dir / 'recovery.previous.pt'
    initialization_path = args.output_dir / 'initialization.pt'
    completion_path = args.output_dir / 'training_complete.json'
    if completion_path.exists():
        if not args.resume:
            raise FileExistsError('Completed run exists; use --resume to verify and skip')
        completed = json.loads(completion_path.read_text())
        final = torch.load(args.output_dir / 'last.pt', map_location='cpu', weights_only=False)
        if completed.get('contract') != args.training_contract or final.get('contract') != args.training_contract or completed.get('steps') != args.flow_steps or final.get('step') != args.flow_steps:
            raise ValueError('Completed training does not match the scientific contract')
        print(json.dumps({'training_already_complete': True, 'steps': args.flow_steps}), flush=True)
        return
    resume_state = None
    if args.resume:
        if recovery_path.exists() or previous_recovery_path.exists():
            # A corrupt committed recovery must fail closed, never fall back
            # to the zero-step initialization stub and lose scientific work.
            resume_state = load_recovery(recovery_path, args.training_contract)
        elif initialization_path.exists():
            load_initialization(args, initialization_path)
        else:
            raise FileNotFoundError('Resume requires recorded initialization/recovery state; refusing a silent restart')
    else:
        if any(args.output_dir.iterdir()):
            raise FileExistsError('Fresh training requires an empty directory; choose --resume for recorded state')
        initialization_checkpoint(args, initialization_path)
    # The source/data-guarded initialization bootstrap is durable before this
    # atomic configuration write or any bank/model initialization can fail.
    durable_json_save(previous_config, {key:value for key,value in vars(args).items() if not key.startswith('_')})
    save_json(args.output_dir / 'preprocessing.json', training.base.preprocessing)
    bank = None
    if args.resident_cache:
        from revision_gpu_data import ResidentFeatureBank
        bank = ResidentFeatureBank(args, device)
        save_json(args.output_dir / 'resident_cache.json', bank.metadata)
    val_loader = training_loader(validation, args, bank)
    encoder = make_encoder(args).to(device)
    save_json(args.output_dir / 'encoder_initialization.json', {
        'seed':args.seed, 'molecular_head_initialization_seed': args.seed + 6001,
        'base_state_sha256':state_digest({key:value for key,value in encoder.state_dict().items()
            if 'raw_gates' not in key and not key.startswith('molecular_heads.')}),
        'molecular_head_state_sha256':state_digest({key:value for key,value in encoder.state_dict().items()
            if key.startswith('molecular_heads.')}) if args.molecular_alignment else None})
    if targets is not None:
        save_json(args.output_dir / 'training_fingerprint_targets.json',targets.metadata)
    sampler = BalancedBatches(training.base.pairs, args.batch_size, args.pretrain_steps, args.seed)
    optimizer = make_adamw(encoder.parameters(), lr=args.pretrain_lr, fused=args.fused_optimizer)
    pretrain_path = args.output_dir / 'encoder_pretrained.pt'
    pretrain_step = 0
    if resume_state is not None and resume_state['phase'] == 'pretrain':
        encoder.load_state_dict(resume_state['encoder'])
        optimizer.load_state_dict(resume_state['optimizer'])
        sampler.load_state_dict(resume_state['sampler'])
        pretrain_step = resume_state['step']
        restore_rng(resume_state)
    if resume_state is not None and resume_state['phase'] == 'flow':
        # The flow recovery owns the exact encoder state; never redo phase 1.
        encoder.load_state_dict(resume_state['encoder'])
        pretrain_step = args.pretrain_steps
        if not pretrain_path.exists():
            raise FileNotFoundError('Flow recovery requires the recorded completed pretraining checkpoint')
        pretrained = torch.load(pretrain_path, map_location='cpu', weights_only=False)
        if pretrained.get('contract') != args.training_contract or pretrained.get('steps') != args.pretrain_steps:
            raise ValueError('Completed pretraining source contract changed during flow recovery')
        del pretrained
    elif pretrain_path.exists():
        pretrained = torch.load(pretrain_path, map_location='cpu', weights_only=False)
        if pretrained.get('contract') != args.training_contract or pretrained.get('steps') != args.pretrain_steps:
            raise ValueError('Encoder pretraining belongs to another run contract')
        if resume_state is None or resume_state['step'] == args.pretrain_steps:
            encoder.load_state_dict(pretrained['encoder'])
            pretrain_step = args.pretrain_steps
        else:
            raise ValueError('Phase 1 recovery cursor precedes a completed pretraining checkpoint')
    if resume_state is None:
        phase1_checkpoint(recovery_path, encoder, optimizer, sampler, 0, args)
    loader = training_loader(training, args, bank, sampler)
    if pretrain_step < args.pretrain_steps:
        encoder.train()
        with (args.output_dir / 'phase1_training.jsonl').open('a') as phase1_log:
            for step, batch in enumerate(exact_iterator(loader), pretrain_step + 1):
                optimizer.zero_grad(set_to_none=True)
                with amp(device):
                    features = encode_batch(encoder, batch, device)
                    labels = batch['drug_label'].to(device)
                    conditions = batch['condition_label'].to(device)
                    contrastive = supervised_contrastive_loss(features['rna_embedding'].float(), labels, 0.15)
                    cross_modal = soft_cross_modal_loss(features['rna_embedding'].float(),
                        features['image_embedding'].float(), conditions, labels, temperature=0.1)
                    molecular_loss = targets.loss(features['molecular_logits'], labels) if targets is not None else contrastive.new_zeros(())
                    loss = contrastive + 0.3 * cross_modal + args.molecular_pretrain_weight * molecular_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Phase 1 nonfinite loss at step {step}')
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
                optimizer.step()
                if step % args.log_every == 0 or step == 1:
                    entry = {'phase': 'pretrain', 'step': step, 'loss': loss.item(),
                             'contrastive_loss': contrastive.item(), 'cross_modal_loss': cross_modal.item(),
                             'molecular_fingerprint_loss': molecular_loss.item(),
                             'global_grad_norm_before_clip': float(grad_norm)}
                    entry.update(encoder_diagnostics(encoder, features))
                    print(json.dumps(entry), flush=True)
                    phase1_log.write(json.dumps(entry, allow_nan=False) + '\n')
                    phase1_log.flush()
                pause = args._pause.requested('pretrain', step)
                if step % args.checkpoint_every == 0 or step == args.pretrain_steps or args._pause.checkpoint_due() or pause:
                    phase1_checkpoint(recovery_path, encoder, optimizer, sampler, step, args)
                del batch
                if pause:
                    clean_pause(args, 'pretrain', step)
    if not pretrain_path.exists():
        atomic_torch_save({'encoder': encoder.state_dict(), 'contract': args.training_contract,
                          'steps': args.pretrain_steps}, pretrain_path)
    del optimizer, loader
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    # Fingerprint heads are supervised in phase 1 only in the pretrain-only arm.
    if args.molecular_alignment and args.molecular_flow_weight == 0:
        encoder.molecular_heads.requires_grad_(False)
        # Freezing a parameter does not clear its previous optimizer gradient.
        for parameter in encoder.molecular_heads.parameters():
            parameter.grad = None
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
    generator_parameters = dict(model.named_parameters())
    if args.conditioning_lr is not None:
        injection = {name: parameter for name, parameter in generator_parameters.items()
                     if name.startswith(('y_linear.', 'y_to_hidden.')) or '.cross_attn.' in name}
        assert injection and any('.cross_attn.' in name for name in injection)
        generator_parameters = {name: parameter for name, parameter in generator_parameters.items() if name not in injection}
    parameter_groups = [
        {'params': list(generator_parameters.values()), 'lr': args.lr},
        {'params': [p for p in encoder.parameters() if p.requires_grad], 'lr': args.lr * args.encoder_lr_multiplier}]
    if args.conditioning_lr is not None:
        parameter_groups.append({'params': list(injection.values()), 'lr': args.conditioning_lr})
    optimizer = make_adamw(parameter_groups, fused=args.fused_optimizer)
    initial_step, best = 0, float('inf')
    last = args.output_dir / 'last.pt'
    sampler = BalancedBatches(training.base.pairs, args.batch_size, args.flow_steps, args.seed + 1000)
    if resume_state is not None and resume_state['phase'] == 'flow':
        for name, target in [('model', model), ('encoder', encoder), ('ema_model', ema_model), ('ema_encoder', ema_encoder)]:
            target.load_state_dict(resume_state[name])
        optimizer.load_state_dict(resume_state['optimizer'])
        initial_step, best = resume_state['step'], resume_state['best_validation']
        sampler.load_state_dict(resume_state['sampler'])
        restore_rng(resume_state)
    args._active_sampler = sampler
    if resume_state is None or resume_state['phase'] == 'pretrain':
        checkpoint(recovery_path, model, encoder, ema_model, ema_encoder, optimizer, 0, args, best)
    del resume_state
    loader = training_loader(training, args, bank, sampler)
    parameter_counts = {'encoder': sum(p.numel() for p in encoder.parameters()),
                        'generator': sum(p.numel() for p in model.parameters()),
                        'molecular_heads': sum(p.numel() for p in encoder.molecular_heads.parameters()) if args.molecular_alignment else 0,
                        'unused_padding_parameters':0,
                        'pretrain_encoder_trainable':sum(p.numel() for p in encoder.parameters()),
                        'flow_encoder_trainable':sum(p.numel() for p in encoder.parameters() if p.requires_grad),
                        'molecular_heads_frozen_in_flow':bool(args.molecular_alignment and args.molecular_flow_weight == 0),
                        'frozen_head_gradients_cleared_before_flow':not args.molecular_alignment or all(p.grad is None for p in encoder.molecular_heads.parameters()),
                        'all_registered_encoder_parameters_active':not (args.molecular_alignment and args.molecular_flow_weight == 0)}
    save_json(args.output_dir / 'parameters.json', parameter_counts)
    start = time.monotonic()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    logged_step, logged_time = initial_step, start
    generator_frozen = False
    with (args.output_dir / 'training.jsonl').open('a') as log:
        for step, batch in enumerate(exact_iterator(loader), initial_step + 1):
            freeze_generator = step <= args.generator_freeze_steps
            if generator_frozen != freeze_generator:
                for parameter in generator_parameters.values():
                    parameter.requires_grad_(not freeze_generator)
                generator_frozen = freeze_generator
            model.train()
            encoder_frozen = step <= args.encoder_freeze_steps
            encoder.train(not encoder_frozen)
            fraction = step / max(args.schedule_steps, 1)
            multiplier = max(0.01, 0.5 * (1 + math.cos(math.pi * fraction)))
            optimizer.param_groups[0]['lr'] = 0.0 if generator_frozen else args.lr * multiplier
            optimizer.param_groups[1]['lr'] = 0.0 if encoder_frozen else args.lr * args.encoder_lr_multiplier * multiplier
            if args.conditioning_lr is not None:
                optimizer.param_groups[2]['lr'] = args.conditioning_lr * multiplier
            optimizer.zero_grad(set_to_none=True)
            x = batch['latent'].to(device)
            noise = torch.randn(x.shape, generator=SHARED_FLOW_RNG, device=device)
            t = torch.rand(len(x), generator=SHARED_FLOW_RNG, device=device)
            xt = (1 - t[:, None, None, None]) * noise + t[:, None, None, None] * x
            with amp(device):
                with torch.set_grad_enabled(not encoder_frozen):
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
                molecular_loss = targets.loss(features['molecular_logits'], batch['drug_label'].to(device)) if targets is not None and args.molecular_flow_weight > 0 else flow_loss.new_zeros(())
                loss = flow_loss + args.sra_weight * sra + args.molecular_flow_weight * molecular_loss
                teacher_diagnostics = {}
                if FLOW_TEACHER_LOSS is not None:
                    additional, teacher_diagnostics = FLOW_TEACHER_LOSS(batch, features, step, device)
                    loss = loss + additional
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite flow loss at step {step}')
            aux_diagnostic = projection_gradient_alignment(encoder, flow_loss, molecular_loss) if not encoder_frozen and targets is not None and args.molecular_flow_weight > 0 and (step % args.log_every == 0 or step == initial_step + 1) else {}
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_([p for p in list(model.parameters()) + list(encoder.parameters()) if p.requires_grad], 1.0)
            optimizer.step()
            if not generator_frozen or args.conditioning_lr is not None:
                update_ema(ema_model, model, decay=args.ema_decay, foreach=args.fused_optimizer)
            if not encoder_frozen:
                update_ema(ema_encoder, encoder, decay=args.ema_decay, foreach=args.fused_optimizer)
            if step % args.log_every == 0 or step == initial_step + 1:
                entry = {'step': step, 'flow_loss': flow_loss.item(), 'sra_loss': sra.item(),
                         'molecular_fingerprint_loss': molecular_loss.item(), **aux_diagnostic,
                         'elapsed_seconds': time.monotonic() - start,
                         'global_grad_norm_before_clip': float(grad_norm),
                         'generator_lr': optimizer.param_groups[0]['lr'],
                         'encoder_lr': optimizer.param_groups[1]['lr']}
                entry.update(encoder_diagnostics(encoder, features))
                entry.update({name: float(value) for name, value in teacher_diagnostics.items()})
                if args.conditioning_lr is not None:
                    entry['conditioning_lr'] = optimizer.param_groups[2]['lr']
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
                selection_model, selection_encoder = ((ema_model, ema_encoder)
                    if args.selection_weights == 'ema' else (model, encoder))
                score = validation_loss(selection_model, selection_encoder, val_loader, device)
                val_entry = {'step': step, 'validation_flow_loss': score,
                             'weights': args.selection_weights, 'split': 'val'}
                print(json.dumps(val_entry), flush=True)
                with (args.output_dir / 'validation.jsonl').open('a') as val_log:
                    val_log.write(json.dumps(val_entry, allow_nan=False) + '\n')
                if score < best:
                    best = score
                    checkpoint(args.output_dir / 'best.pt', model, encoder, ema_model, ema_encoder,
                               optimizer, step, args, best)
                checkpoint(last, model, encoder, ema_model, ema_encoder, optimizer, step, args, best)
            pause = args._pause.requested('flow', step)
            if step % args.checkpoint_every == 0 or step == args.flow_steps or args._pause.checkpoint_due() or pause:
                checkpoint(recovery_path, model, encoder, ema_model, ema_encoder, optimizer, step, args, best)
            del batch
            if pause and step < args.flow_steps:
                clean_pause(args, 'flow', step)
    # A crash after final last.pt but before the marker resumes with zero steps.
    if initial_step == args.flow_steps and not last.exists():
        raise FileNotFoundError('Final recovery is missing its required last.pt checkpoint')
    save_json(args.output_dir / 'training_complete.json', {'steps': args.flow_steps,
        'schedule_steps': args.schedule_steps, 'best_validation': best, 'contract': args.training_contract,
        'selection_weights': args.selection_weights, 'decoded_selection_checkpoint': 'last.pt',
        'gates': encoder.gate_values() if hasattr(encoder, 'gate_values') else {},
        'scope': 'validation development pilot; no test evaluation'})
    save_json(args.output_dir / 'recovery_status.json', {
        'state': 'complete', 'phase': 'flow', 'step': args.flow_steps,
        'checkpoint': 'last.pt', 'exit_code': 0})



def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['train'])
    p.add_argument('--manifest-dir', type=Path, required=True)
    p.add_argument('--cache-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--representation', choices=REPRESENTATIONS, required=True)
    p.add_argument('--selection-weights', choices=['raw', 'ema'], required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--n-genes', type=int, default=2000)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--pretrain-steps', type=int, default=2000)
    p.add_argument('--pretrain-lr', type=float, default=3e-4)
    p.add_argument('--flow-steps', type=int, default=30000)
    p.add_argument('--schedule-steps', type=int, default=30000)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--encoder-lr-multiplier', type=float, default=0.1)
    p.add_argument('--encoder-freeze-steps', type=int, default=0,
                   help='Initial flow steps with the pretrained phenotype encoder fixed')
    p.add_argument('--generator-freeze-steps', type=int, default=0,
                   help='Fit the encoder with the generator body fixed before joint flow updates')
    p.add_argument('--conditioning-lr', type=float,
                   help='Separate learning rate for the conditioning projection and cross-attention')
    p.add_argument('--sra-weight', type=float, default=0.1)
    p.add_argument('--ema-decay', type=float, default=0.9999)
    p.add_argument('--gate-init', type=float, default=0.1)
    p.add_argument('--attention-temperature', type=float, default=0.2)
    p.add_argument('--molecular-alignment', action='store_true')
    p.add_argument('--molecular-pretrain-weight', type=float, default=0.25)
    p.add_argument('--molecular-flow-weight', type=float, default=0.10)
    p.add_argument('--validate-every', type=int, default=1000)
    p.add_argument('--log-every', type=int, default=250)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--checkpoint-every', type=int, default=5000)
    p.add_argument('--checkpoint-seconds', type=float, default=900)
    p.add_argument('--max-runtime-seconds', type=float, default=0, help='Safe pause cutoff; reserve Slurm time for the checkpoint write')
    p.add_argument('--stop-after-phase', choices=['pretrain', 'flow'], default='flow')
    p.add_argument('--stop-after-step', type=int, default=0, help='Operational safe-stop request; does not change scientific budgets')
    p.set_defaults(gpu_profile=None, resident_cache=False, fused_optimizer=False, tf32=False)
    return p


def train(args):
    global SHARED_FLOW_RNG
    SHARED_FLOW_RNG = None
    if not 0 <= args.encoder_freeze_steps < args.flow_steps:
        raise ValueError('Encoder freeze must leave at least one joint flow step')
    if not 0 <= args.generator_freeze_steps < args.flow_steps or min(args.encoder_freeze_steps, args.generator_freeze_steps):
        raise ValueError('Generator freeze must leave joint steps and may not coincide with encoder freeze')
    if args.pretrain_lr <= 0 or (args.conditioning_lr is not None and args.conditioning_lr <= 0):
        raise ValueError('Pretraining and conditioning learning rates must be positive')
    if args.workers != 0:
        raise ValueError('Exact recovery requires workers=0; worker prefetch/augmentation RNG cannot be recovered')
    if args.checkpoint_every < 1 or args.checkpoint_seconds < 0 or args.max_runtime_seconds < 0 or args.stop_after_step < 0:
        raise ValueError('Invalid operational recovery settings')
    args._pause = PauseController(args)
    try:
        with installed_pause_signals(args._pause):
            _train(args)
    finally:
        for name in ('_pause', '_active_sampler'):
            if hasattr(args, name):
                delattr(args, name)


def main():
    args = parser().parse_args()
    if not 0 < args.flow_steps <= args.schedule_steps:
        raise ValueError('Actual flow budget must be positive and at most planned schedule horizon')
    if args.pretrain_steps < 1 or min(args.log_every, args.validate_every) < 1:
        raise ValueError('Pretraining/logging/validation budgets must be positive')
    if not 0 < args.ema_decay < 1:
        raise ValueError('EMA decay must be in (0,1)')
    if min(args.molecular_pretrain_weight,args.molecular_flow_weight) < 0 or args.attention_temperature <= 0:
        raise ValueError('Auxiliary loss weights must be nonnegative and attention temperature positive')
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not (args.output_dir/'config.json').exists() and not (args.resume and (args.output_dir/'initialization.pt').exists()):
        raise FileExistsError('Refusing to reuse nonempty output without the identical run contract')
    try:
        train(args)
    except CleanPause as pause:
        print(str(pause), flush=True)
        raise SystemExit(PAUSE_EXIT_CODE)


if __name__ == '__main__':
    main()
