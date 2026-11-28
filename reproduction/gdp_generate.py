"""Held-out revision evaluation with paired-noise condition shuffling.

Example (submit substantial inference through SLURM):
  python src/gdp_generate.py --checkpoint results/.../best.pt --output-dir results/.../evaluation

Chemical quality and structure-based conditioning specificity are reported
separately. Structural agreement is a proxy, not evidence that a generated
molecule reproduces gene expression, transcriptional programs, or morphology.
Every decoded draw is retained, including empty/invalid strings. No best-of-N
selection is used. Correct and shuffled conditions share the same initial
noise for each original target/seed/draw, and are integrated in the same batch.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from gdp_train import CachedPairs, amp, encode_batch, load_ae, make_encoder, make_flow, path_key, save_json, seed_all


MATCH_LEVELS = ("cell_line+dose+timepoint", "cell_line+timepoint", "cell_line", "timepoint", "unmatched_context")
CHEMICAL_METRICS = ("valid", "novel", "qed")
SPECIFICITY_METRICS = ("target_tanimoto", "exact_match", "retrieval_top1", "retrieval_top5", "retrieval_top10", "retrieval_top20")


def normalized_context(value):
    if value is None:
        return ""
    try:
        numeric = float(value)
        return f"{numeric:.10g}" if np.isfinite(numeric) else ""
    except (ValueError, TypeError):
        return str(value).strip().lower()


def matching_tier(target, donor):
    same = {key: bool(normalized_context(target.get(key))) and
            normalized_context(target.get(key)) == normalized_context(donor.get(key))
            for key in ("cell_line", "dose", "timepoint")}
    if all(same.values()):
        return 0
    if same["cell_line"] and same["timepoint"]:
        return 1
    if same["cell_line"]:
        return 2
    if same["timepoint"]:
        return 3
    return 4


def make_shuffle_plan(metadata, seed=42):
    """Context-favouring cross-compound permutation, with explicit fallback.

    A minimum-cost assignment preserves the marginal set of conditioning
    profiles. If a dominant compound makes a cross-compound permutation
    impossible, choose the best available cross-compound donor with replacement
    and label that degradation; never substitute a zero/unconditional vector.
    """
    from scipy.optimize import linear_sum_assignment
    if len({row["target_compound"] for row in metadata}) < 2:
        raise ValueError("Shuffled evaluation requires at least two different target compounds")
    rng = np.random.default_rng(seed)
    size = len(metadata)
    tiers = np.array([[matching_tier(a, b) for b in metadata] for a in metadata], dtype=np.int8)
    forbidden = np.array([[a["target_compound"] == b["target_compound"] for b in metadata]
                          for a in metadata], dtype=bool)
    costs = tiers.astype(float) + rng.uniform(0, 1e-5, (size, size))
    costs[forbidden] = 1e9
    target_indices, assigned = linear_sum_assignment(costs)
    donors = np.empty(size, dtype=int)
    donors[target_indices] = assigned
    is_permutation = not forbidden[np.arange(size), donors].any()
    if not is_permutation:
        for index in range(size):
            candidates = np.flatnonzero(~forbidden[index])
            best = tiers[index, candidates].min()
            donors[index] = rng.choice(candidates[tiers[index, candidates] == best])
    plan = []
    for index, donor in enumerate(donors):
        tier = int(tiers[index, donor])
        plan.append({"target_index": index, "donor_index": int(donor),
                     "match_level": MATCH_LEVELS[tier], "match_degraded": tier > 0,
                     "donors_form_permutation": bool(is_permutation)})
    return plan


def draw_noise(condition_ids, seed, draw, shape=(64, 127, 1)):
    """CPU RNG per target identity makes initial noise independent of batching."""
    return draw_task_noise(condition_ids, seed, [draw] * len(condition_ids), shape)


def draw_task_noise(condition_ids, seed, draws, shape=(64, 127, 1)):
    """The original per-target hash, permitting multiple draw IDs in one batch."""
    if len(condition_ids) != len(draws):
        raise ValueError("Each task must have one condition ID and one draw ID")
    noises, noise_seeds = [], []
    for condition_id, draw in zip(condition_ids, draws):
        value = int(path_key(f"revision-noise|{seed}|{draw}|{condition_id}")[:16], 16) % (2**63 - 1)
        generator = torch.Generator(device="cpu").manual_seed(value)
        noises.append(torch.randn(shape, generator=generator))
        noise_seeds.append(value)
    return torch.stack(noises), noise_seeds


def generation_task_batches(condition_count, seeds, draws, draws_per_batch, batch_size):
    """Yield (seed, [(draw, condition_index), ...]); batch size counts task slots.

    With draws_per_batch=1 the order and batch boundaries are the original ones.
    Larger draw groups allow a batch to exceed the number of held-out conditions.
    Every task still receives its own keyed noise, original target, and donor.
    """
    if min(condition_count, draws, draws_per_batch, batch_size) < 1:
        raise ValueError("Condition count, draws, draw grouping and batch size must be positive")
    for seed in seeds:
        for first_draw in range(0, draws, draws_per_batch):
            tasks = [(draw, index) for draw in range(first_draw, min(first_draw + draws_per_batch, draws))
                     for index in range(condition_count)]
            for start in range(0, len(tasks), batch_size):
                yield seed, tasks[start:start + batch_size]


@torch.no_grad()
def decode_latents(generated, ae_model, batch_size=None, bf16=False, decoder=None):
    """Cap AE memory independently; preserve input/output order and greedy k=1.

    BF16 is opt-in and may change token argmaxes. Microbatching also changes GEMM
    batch shapes and the existing decoder's batch-wide stopping groups; run all
    compared models under the same explicit settings. No KV-cache rewrite.
    """
    if decoder is None:
        from utils import AE_SMILES_decoder
        decoder = AE_SMILES_decoder
    batch_size = len(generated) if batch_size is None else batch_size
    if batch_size < 1:
        raise ValueError("decode batch size must be positive")
    smiles = []
    for start in range(0, len(generated), batch_size):
        latents = generated[start:start + batch_size].squeeze(-1).permute(0, 2, 1)
        with amp(generated.device) if bf16 else nullcontext():
            decoded = decoder(latents, ae_model, stochastic=False, k=1)
        if len(decoded) != len(latents):
            raise ValueError("Decoder returned an unexpected number of molecules")
        smiles.extend(decoded)
    return smiles


class EvaluationProfiler:
    """Opt-in synchronized stage timing and observed process CUDA peak memory.

    These are measured bytes and throughput, not an estimate of GPU occupancy.
    Synchronization is added only when profiling is explicitly requested.
    """
    def __init__(self, device, enabled=False):
        self.device, self.enabled = torch.device(device), enabled
        self.started = time.perf_counter()
        self.cuda = enabled and self.device.type == "cuda"
        self.total_bytes = torch.cuda.get_device_properties(self.device).total_memory if self.cuda else None
        self.stages = {}

    @contextmanager
    def stage(self, name, samples=0):
        if not self.enabled:
            yield
            return
        if self.cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        yield
        if self.cuda:
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - started
        stage = self.stages.setdefault(name, {"calls": 0, "samples": 0, "seconds": 0.0,
            "peak_allocated_bytes": None, "peak_reserved_bytes": None,
            "allocated_bytes_after": None, "reserved_bytes_after": None})
        stage["calls"] += 1
        stage["samples"] += samples
        stage["seconds"] += elapsed
        if self.cuda:
            for key, value in (("peak_allocated_bytes", torch.cuda.max_memory_allocated(self.device)),
                               ("peak_reserved_bytes", torch.cuda.max_memory_reserved(self.device))):
                stage[key] = max(stage[key] or 0, value)
            stage["allocated_bytes_after"] = torch.cuda.memory_allocated(self.device)
            stage["reserved_bytes_after"] = torch.cuda.memory_reserved(self.device)

    def report(self):
        stages = {}
        for name, record in self.stages.items():
            stages[name] = dict(record, samples_per_second=record["samples"] / record["seconds"]
                               if record["seconds"] > 0 else None)
            if self.cuda:
                stages[name]["peak_allocated_fraction"] = record["peak_allocated_bytes"] / self.total_bytes
                stages[name]["peak_reserved_fraction"] = record["peak_reserved_bytes"] / self.total_bytes
        return {"device": str(self.device), "cuda_profile": bool(self.cuda),
                "device_total_bytes": self.total_bytes,
                "elapsed_seconds": time.perf_counter() - self.started, "stages": stages,
                "interpretation": "Observed process memory and synchronized wall-time throughput. Memory usage is not GPU compute occupancy; timings include profile synchronization overhead."}


@torch.no_grad()
def integrate_flow(model, noise, y, pad_mask, steps=50, cfg_image=4.0, cfg_rna=5.0):
    """Euler integration; one forward call per step includes every CFG branch."""
    if steps < 1:
        raise ValueError("steps must be positive")
    x = noise.clone()
    guided = cfg_image != 1.0 or cfg_rna != 1.0
    if guided:
        rna_only, image_only = y.clone(), y.clone()
        rna_only[..., :128] = 0
        image_only[..., 128:] = 0
        conditions = torch.cat([y, rna_only, image_only])
        masks = pad_mask.repeat(3, 1)
    for step in range(steps):
        t = torch.full((len(x),), 999.0 * step / steps, device=x.device)
        with amp(x.device):
            output = model(torch.cat([x, x, x]) if guided else x,
                           t.repeat(3) if guided else t,
                           y=conditions if guided else y,
                           pad_mask=masks if guided else pad_mask)
        velocity = output[0] if isinstance(output, tuple) else output
        if velocity.shape[1:] != x.shape[1:]:
            raise ValueError(f"Flow velocity shape {velocity.shape} does not match latent {x.shape}")
        if guided:
            full, rna, image = velocity.chunk(3)
            velocity = image + cfg_image * (full - image) + cfg_rna * (rna - image)
        x = x + velocity.float() / steps
    return x


def latent_retrieval(query, candidates, candidate_smiles, target_smiles):
    """Both tensors use [N,64,127,1]; candidate structures must be unique."""
    if query.shape[1:] != candidates.shape[1:]:
        raise ValueError("Query and candidate latent axes differ; refusing a flattened comparison")
    if len(candidate_smiles) != len(set(candidate_smiles)) or len(candidates) != len(candidate_smiles):
        raise ValueError("Retrieval candidates must contain one latent per unique canonical SMILES")
    q = torch.nn.functional.normalize(query.float().flatten(1), dim=1)
    c = torch.nn.functional.normalize(candidates.to(query.device).float().flatten(1), dim=1)
    scores = q @ c.T
    # Stable tie-breaking follows the persisted candidate list.
    ranks = torch.argsort(scores, dim=1, descending=True, stable=True).cpu().tolist()
    output = []
    for order, target in zip(ranks, target_smiles):
        hit = next((rank for rank, index in enumerate(order, 1) if candidate_smiles[index] == target), None)
        row = {"retrieved_smiles": candidate_smiles[order[0]], "retrieval_rank": hit or 0}
        row.update({f"retrieval_top{k}": int(hit is not None and hit <= k) for k in (1, 5, 10, 20)})
        output.append(row)
    return output


class MoleculeScorer:
    def __init__(self, training_smiles):
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator
        self.Chem = Chem
        self.generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        self.training = {self.canonical(smiles) for smiles in training_smiles}
        self.training.discard("")
        self.cache = {}

    def canonical(self, smiles):
        molecule = self.Chem.MolFromSmiles(str(smiles)) if smiles else None
        return self.Chem.MolToSmiles(molecule, canonical=True) if molecule is not None and molecule.GetNumAtoms() else ""

    def features(self, smiles):
        from rdkit.Chem import QED
        if smiles not in self.cache:
            canonical = self.canonical(smiles)
            molecule = self.Chem.MolFromSmiles(canonical) if canonical else None
            self.cache[smiles] = (canonical, self.generator.GetFingerprint(molecule) if molecule else None,
                                  float(QED.qed(molecule)) if molecule else 0.0)
        return self.cache[smiles]

    def score(self, smiles, target_smiles, conditioning_smiles):
        from rdkit import DataStructs
        canonical, fingerprint, qed = self.features(smiles)
        target, target_fp, _ = self.features(target_smiles)
        _, donor_fp, _ = self.features(conditioning_smiles)
        if not target or target_fp is None or donor_fp is None:
            raise ValueError("Reference/conditioning SMILES are invalid")
        return {"canonical_generated_smiles": canonical, "valid": int(bool(canonical)),
                "novel": int(bool(canonical) and canonical not in self.training), "qed": qed,
                "target_tanimoto": float(DataStructs.TanimotoSimilarity(fingerprint, target_fp)) if fingerprint else 0.0,
                "conditioning_tanimoto": float(DataStructs.TanimotoSimilarity(fingerprint, donor_fp)) if fingerprint else 0.0,
                "exact_match": int(bool(canonical) and canonical == target)}


def bootstrap_compounds(values, repeats=2000, seed=42):
    """Equal-weight compound mean; resample compound blocks, never molecules."""
    vector = np.asarray(list(values.values()), dtype=float)
    if not len(vector):
        return {"mean": None, "ci95": [None, None], "compounds": 0}
    if not np.isfinite(vector).all() or repeats < 1:
        raise ValueError("Finite compound values and positive bootstrap repeats required")
    rng = np.random.default_rng(seed)
    sampled = vector[rng.integers(len(vector), size=(repeats, len(vector)))].mean(axis=1)
    return {"mean": float(vector.mean()), "ci95": np.quantile(sampled, [0.025, 0.975]).tolist(),
            "compounds": len(vector), "single_compound_interval_uninformative": len(vector) == 1}


def compound_means(rows, metric):
    conditions = defaultdict(list)
    for row in rows:
        conditions[(row["target_compound"], row["condition_id"])].append(float(row[metric]))
    compounds = defaultdict(list)
    for (compound, _condition), values in conditions.items():
        compounds[compound].append(float(np.mean(values)))
    return {compound: float(np.mean(values)) for compound, values in sorted(compounds.items())}


def summarize(rows, bootstrap_repeats=2000, seed=42):
    summaries = {"chemical_quality": {}, "structural_conditioning_specificity": {},
                 "biological_specificity": {"status": "not_measured",
                    "explanation": "Structural target agreement and latent retrieval do not establish induced gene-expression or morphological responses."}}
    for mode in ("correct", "shuffled"):
        selected = [row for row in rows if row["conditioning_mode"] == mode]
        valid = [row for row in selected if row["valid"]]
        chemical = {"draws": len(selected), "valid_draws": len(valid),
                    "raw_validity": len(valid) / len(selected) if selected else None,
                    "valid_unique_fraction": len({r['canonical_generated_smiles'] for r in valid}) / len(valid) if valid else None,
                    "novelty_among_valid": float(np.mean([r["novel"] for r in valid])) if valid else None,
                    "qed_among_valid": float(np.mean([r["qed"] for r in valid])) if valid else None,
                    "compound_macro": {metric: bootstrap_compounds(compound_means(selected, metric), bootstrap_repeats, seed)
                                       for metric in CHEMICAL_METRICS},
                    "denominator_note": "Macro novel and QED include invalid draws as zero; valid-only summaries are explicitly labelled. Uniqueness uses all valid draws and has no bootstrap interval."}
        summaries["chemical_quality"][mode] = chemical
        summaries["structural_conditioning_specificity"][mode] = {
            "compound_macro": {metric: bootstrap_compounds(compound_means(selected, metric), bootstrap_repeats, seed)
                               for metric in SPECIFICITY_METRICS},
            "target_tanimoto_among_valid": float(np.mean([r["target_tanimoto"] for r in valid])) if valid else None,
            "invalid_target_tanimoto": 0,
        }
    keyed = {mode: {(r["condition_id"], r["seed"], r["draw"]): r for r in rows if r["conditioning_mode"] == mode}
             for mode in ("correct", "shuffled")}
    if set(keyed["correct"]) != set(keyed["shuffled"]):
        raise ValueError("Correct and shuffled outputs must contain exactly the same target/seed/draw keys")
    if sum(len(v) for v in keyed.values()) != len(rows):
        raise ValueError("Duplicate target/seed/draw/mode rows")
    contrasts, exact_context_contrasts = [], []
    exact_keys = set()
    for key, correct in keyed["correct"].items():
        shuffled = keyed["shuffled"][key]
        contrast = {"condition_id": correct["condition_id"], "target_compound": correct["target_compound"],
                    **{metric: correct[metric] - shuffled[metric] for metric in SPECIFICITY_METRICS}}
        contrasts.append(contrast)
        if shuffled.get("shuffle_match_level") == MATCH_LEVELS[0]:
            exact_keys.add(key)
            exact_context_contrasts.append(contrast)
    specificity = summaries["structural_conditioning_specificity"]
    specificity["secondary_all_contexts"] = {
        "draw_pairs": len(contrasts),
        "conditions": len({row["condition_id"] for row in contrasts}),
        "paired_correct_minus_shuffled": {
        metric: bootstrap_compounds(compound_means(contrasts, metric), bootstrap_repeats, seed)
        for metric in SPECIFICITY_METRICS},
        "interpretation": "Includes context-matching fallbacks. Differences may reflect cell line, dose, or timepoint changes and cannot isolate compound-specific conditioning.",
    }
    primary = {
        "draw_pairs": len(exact_context_contrasts),
        "conditions": len({row["condition_id"] for row in exact_context_contrasts}),
        "compounds": len({row["target_compound"] for row in exact_context_contrasts}),
        "status": "available" if exact_context_contrasts else "no_exact_context_matches",
        "paired_correct_minus_shuffled": {
            metric: bootstrap_compounds(compound_means(exact_context_contrasts, metric), bootstrap_repeats, seed)
            for metric in SPECIFICITY_METRICS},
        "interpretation": "Primary structural specificity comparison: different conditioning compound with identical cell line, dose, and timepoint. Both correct and shuffled outputs are filtered using the shuffled donor's match status for the original target.",
    }
    for mode in ("correct", "shuffled"):
        matched = [row for key, row in keyed[mode].items() if key in exact_keys]
        primary[mode] = {metric: bootstrap_compounds(compound_means(matched, metric), bootstrap_repeats, seed)
                         for metric in SPECIFICITY_METRICS}
    specificity["primary_exact_context_matched"] = primary
    summaries["uncertainty"] = "95% percentile bootstrap over equally weighted target compounds; conditions and all paired draws remain grouped. Single trained checkpoint uncertainty only."
    return summaries


def selected_condition_indices(dataset, maximum):
    """All conditions by default; smoke subsets alternate across compounds."""
    if maximum is None:
        return list(range(len(dataset)))
    if maximum < 2:
        raise ValueError("--max-conditions must be at least 2 for cross-compound shuffling")
    if dataset.base.sampling != "condition" or dataset.base.replicates != 1:
        raise ValueError("Evaluation expects one fixed profile per condition")
    groups = defaultdict(list)
    for index, group in enumerate(dataset.base.groups):
        groups[str(dataset.base.pairs.iloc[group[0]].compound)].append(index)
    selected = []
    for position in range(max(map(len, groups.values()), default=0)):
        for compound in sorted(groups):
            if position < len(groups[compound]):
                selected.append(groups[compound][position])
                if len(selected) == maximum:
                    return selected
    return selected


def plain(value):
    return value.item() if torch.is_tensor(value) and value.ndim == 0 else value


def encode_fixed_conditions(encoder, dataset, indices, batch_size, workers, device):
    metadata, conditions, masks = [], [], []
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False, num_workers=workers)
    with torch.no_grad():
        for batch in loader:
            with amp(device):
                encoded = encode_batch(encoder, batch, device)
            conditions.append(encoded["y"].float().cpu())
            masks.append(encoded["pad_mask"].cpu())
            for index, condition_id in enumerate(batch["condition_id"]):
                row = {key: plain(batch[key][index]) for key in (
                    "target_smiles", "cell_line", "dose", "timepoint", "pair_id",
                    "sample_id", "control_sample_id", "image_id", "control_image_id",
                    "control_image_path", "treatment_image_path") if key in batch}
                row.update(condition_id=str(condition_id), target_compound=str(batch["compound"][index]))
                metadata.append(row)
    if not metadata:
        raise ValueError("Empty held-out evaluation split")
    return metadata, torch.cat(conditions), torch.cat(masks)


def validate_checkpoint_lineage(state, training_args, dataset):
    """Reject feature/label caches that differ from the checkpoint's contract.

    Run before constructing models or encoding evaluation conditions. Matching
    tensor widths alone cannot establish the identity/order of RNA features.
    Hash serialization deliberately matches gdp_train.train.
    """
    contract = state.get("contract")
    saved = state.get("preprocessing")
    required = {"fold", "representation", "n_genes", "preprocessing_sha256",
                "feature_config", "molecular_cache"}
    if not isinstance(contract, dict) or not required.issubset(contract):
        raise ValueError("Checkpoint lacks a complete training lineage contract")
    if getattr(training_args, "training_contract", None) != contract:
        raise ValueError("Checkpoint arguments and saved training contract disagree")
    for key in ("fold", "representation", "n_genes"):
        if getattr(training_args, key) != contract[key]:
            raise ValueError(f"Checkpoint {key} disagrees with its training contract")
    if not isinstance(saved, dict):
        raise ValueError("Checkpoint lacks saved RNA preprocessing")

    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    expected = contract["preprocessing_sha256"]
    if digest(saved) != expected:
        raise ValueError("Saved checkpoint preprocessing disagrees with its contract hash")
    current = dataset.base.preprocessing
    if digest(current) != expected:
        raise ValueError("Current RNA preprocessing differs from checkpoint (including ordered genes)")
    if dataset.base.n_genes != contract["n_genes"] or current.get("n_genes") != contract["n_genes"]:
        raise ValueError("RNA preprocessing dimension differs from checkpoint")
    if current.get("fold") != contract["fold"]:
        raise ValueError("RNA preprocessing fold differs from checkpoint")
    feature_config = json.loads((training_args.cache_dir / "image_config.json").read_text())
    if feature_config != contract["feature_config"]:
        raise ValueError("Current image feature cache differs from checkpoint training contract")
    keys = ("smiles", "seed", "ae_checkpoint", "augmentations")
    if any(key not in dataset.molecules for key in keys):
        raise ValueError("Current molecular cache lacks required lineage metadata")
    molecular = {key: dataset.molecules[key] for key in keys}
    if molecular != contract["molecular_cache"]:
        raise ValueError("Current molecular cache differs from checkpoint training contract")
    expected_shape = (len(molecular["smiles"]), molecular["augmentations"], 64, 127, 1)
    if tuple(dataset.molecules["latents"].shape) != expected_shape:
        raise ValueError("Molecular cache latent dimensions disagree with its declared metadata")
    return {"preprocessing_sha256": expected, "training_contract_sha256": digest(contract),
            "cache_metadata_matches_checkpoint": True}


def evaluate(args):
    import pandas as pd
    from utils import AE_SMILES_decoder
    device = torch.device(args.device)
    profiler = EvaluationProfiler(device, enabled=args.gpu_profile is not None)
    seed_all(args.seed)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    training_args = argparse.Namespace(**state["args"])
    for key in ("manifest_dir", "cache_dir"):
        setattr(training_args, key, Path(getattr(args, key) or getattr(training_args, key)))
    dataset = CachedPairs(training_args, args.split)
    lineage = validate_checkpoint_lineage(state, training_args, dataset)
    weights_model, weights_encoder = state["ema_model"], state["ema_encoder"]
    checkpoint_step = state["step"]
    checkpoint_validation = state["best_validation"]
    del state
    model = make_flow(training_args).eval().requires_grad_(False)
    encoder = make_encoder(training_args).eval().requires_grad_(False)
    model.load_state_dict(weights_model, strict=True)
    encoder.load_state_dict(weights_encoder, strict=True)
    del weights_model, weights_encoder
    model, encoder = model.to(device), encoder.to(device)
    indices = selected_condition_indices(dataset, args.max_conditions)
    with profiler.stage("condition_encoding", samples=len(indices)):
        metadata, y, masks = encode_fixed_conditions(encoder, dataset, indices, args.batch_size, args.workers, device)
    plan = make_shuffle_plan(metadata, args.seed)
    compounds = pd.read_csv(training_args.manifest_dir / "compounds.csv")
    training_smiles = compounds.loc[(compounds.fold == training_args.fold) & (compounds.split == "train"), "canonical_smiles"].tolist()
    scorer = MoleculeScorer(training_smiles)
    candidates, candidate_smiles, seen = [], [], set()
    for index, smiles in enumerate(dataset.molecules["smiles"]):
        canonical = scorer.canonical(smiles)
        if not canonical:
            raise ValueError("Invalid candidate molecule")
        if canonical not in seen:
            candidates.append(dataset.molecules["latents"][index, 0])
            candidate_smiles.append(canonical)
            seen.add(canonical)
    candidates = torch.stack(candidates).to(device)
    candidate_compounds = {scorer.canonical(row.canonical_smiles): row.compound
                          for row in compounds.itertuples()}
    ae_checkpoint = args.ae_checkpoint or Path(dataset.molecules["ae_checkpoint"])
    ae = load_ae(ae_checkpoint, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.output_dir / "fixed_conditions.json", metadata)
    save_json(args.output_dir / "shuffle_plan.json", [dict(entry,
        target_condition_id=metadata[entry["target_index"]]["condition_id"],
        donor_condition_id=metadata[entry["donor_index"]]["condition_id"]) for entry in plan])
    seeds = args.seeds or [args.seed]
    if len(seeds) != len(set(seeds)):
        raise ValueError("--seeds must not contain duplicates")
    rows = []
    with (args.output_dir / "generated.csv").open("w", newline="") as handle:
        writer = None
        task_batches = generation_task_batches(len(metadata), seeds, args.draws, args.draws_per_batch, args.batch_size)
        for batch_index, (seed, tasks) in enumerate(task_batches):
            draw_ids = [draw for draw, _index in tasks]
            selected = [index for _draw, index in tasks]
            donor_indices = [plan[index]["donor_index"] for index in selected]
            target_ids = [metadata[index]["condition_id"] for index in selected]
            with profiler.stage("task_preparation", samples=2 * len(tasks)):
                noise, noise_seeds = draw_task_noise(target_ids, seed, draw_ids)
                paired_noise = torch.cat([noise, noise]).to(device)
                paired_y = torch.cat([y[selected], y[donor_indices]]).to(device)
                paired_masks = torch.cat([masks[selected], masks[donor_indices]]).to(device)
            with profiler.stage("flow", samples=2 * len(tasks)):
                generated = integrate_flow(model, paired_noise, paired_y, paired_masks,
                                           args.steps, args.cfg_image, args.cfg_rna)
            with profiler.stage("decode", samples=2 * len(tasks)):
                smiles = decode_latents(generated, ae, batch_size=args.decode_batch_size,
                                        bf16=args.bf16_decode, decoder=AE_SMILES_decoder)
            with profiler.stage("latent_retrieval", samples=2 * len(tasks)):
                targets = [scorer.canonical(metadata[index]["target_smiles"]) for index in selected] * 2
                retrieved = latent_retrieval(generated, candidates, candidate_smiles, targets)
            with profiler.stage("cpu_scoring_and_csv", samples=2 * len(tasks)):
                for mode_index, mode in enumerate(("correct", "shuffled")):
                    for offset, (draw, index) in enumerate(tasks):
                        output_index = mode_index * len(tasks) + offset
                        donor = index if mode == "correct" else donor_indices[offset]
                        original, conditioning = metadata[index], metadata[donor]
                        row = dict(original,
                            conditioning_compound=conditioning["target_compound"],
                            conditioning_condition_id=conditioning["condition_id"],
                            conditioning_smiles=conditioning["target_smiles"],
                            conditioning_mode=mode, draw=draw, seed=seed, noise_seed=noise_seeds[offset],
                            generated_smiles=smiles[output_index],
                            exact_context_match=plan[index]["match_level"] == MATCH_LEVELS[0],
                            shuffle_match_level="correct" if mode == "correct" else plan[index]["match_level"],
                            shuffle_match_degraded=False if mode == "correct" else plan[index]["match_degraded"],
                            shuffle_is_permutation=plan[index]["donors_form_permutation"])
                        row.update(scorer.score(row["generated_smiles"], row["target_smiles"], row["conditioning_smiles"]))
                        row.update(retrieved[output_index])
                        row["retrieved_compound"] = candidate_compounds.get(row["retrieved_smiles"], "")
                        if writer is None:
                            writer = csv.DictWriter(handle, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        rows.append(row)
                handle.flush()
            print(json.dumps({"seed": seed, "task_batch": batch_index,
                              "draws_in_batch": sorted(set(draw_ids)), "completed_rows": len(rows)}), flush=True)
    with profiler.stage("summary_statistics", samples=len(rows)):
        summary = summarize(rows, args.bootstrap_repeats, args.seed)
    summary["metadata"] = {
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_step": checkpoint_step,
        "checkpoint_best_validation": checkpoint_validation, "weights": "ema_model+ema_encoder",
        "fold": training_args.fold, "representation": training_args.representation,
        "manifest_dir": str(training_args.manifest_dir), "cache_dir": str(training_args.cache_dir),
        "split": args.split, "conditions": len(metadata), "full_split_conditions": len(dataset),
        "smoke_subset": args.max_conditions is not None, "draws_per_condition_per_seed": args.draws,
        "steps": args.steps, "seeds": seeds, "cfg_image": args.cfg_image, "cfg_rna": args.cfg_rna,
        "task_batch_size": args.batch_size, "draws_per_batch": args.draws_per_batch,
        "decode_batch_size": args.decode_batch_size, "bf16_decode": args.bf16_decode,
        "decoder_precision": "bf16_autocast" if args.bf16_decode else "fp32",
        "batching_note": "Initial-noise tensors are keyed by target/seed/draw and unchanged by grouping. Precision or microbatch changes can alter numerical/token outputs; use identical settings across compared runs.",
        "cfg_expression": "If both scales equal 1, use v_full; otherwise use the legacy expression: v_image + cfg_image*(v_full-v_image) + cfg_rna*(v_rna-v_image)",
        "checkpoint_lineage": lineage,
        "decoder": "greedy stochastic=False k=1", "same_noise_for_correct_and_shuffled": True,
        "candidate_unique_structures": len(candidate_smiles), "candidate_smiles": candidate_smiles,
        "candidate_scope": "All manifest compounds, including held-out targets; frozen SMILES AE augmentation 0. This is identification among a fixed library, not de novo generation.",
        "novelty_reference": "Only this fold's supervised-training compounds",
        "shuffle_matching_counts": dict(Counter(entry["match_level"] for entry in plan)),
        "shuffle_donors_form_permutation": all(entry["donors_form_permutation"] for entry in plan),
        "shuffle_fallback": None if all(entry["donors_form_permutation"] for entry in plan) else "Cross-compound permutation infeasible; best-context donors sampled with replacement.",
        "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    save_json(args.output_dir / "summary.json", summary)
    if args.gpu_profile is not None:
        profile = profiler.report()
        profile["generation_settings"] = {key: summary["metadata"][key] for key in (
            "task_batch_size", "draws_per_batch", "decode_batch_size", "bf16_decode", "steps", "cfg_image", "cfg_rna")}
        profile["generated_samples"] = len(rows)
        profile["samples_per_second_overall"] = len(rows) / profile["elapsed_seconds"]
        profile["flow_batch_multiplier"] = 6 if args.cfg_image != 1.0 or args.cfg_rna != 1.0 else 2
        save_json(args.gpu_profile, profile)
    print(f"Saved {len(rows)} unselected raw draws to {args.output_dir}", flush=True)
    return summary


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--manifest-dir", type=Path)
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--ae-checkpoint", type=Path)
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=8,
                   help="Target/draw task slots per flow batch; actual batch is x2 modes, x3 when CFG is enabled")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-conditions", type=int)
    p.add_argument("--draws", type=int, default=10)
    p.add_argument("--draws-per-batch", type=int, default=1,
                   help="Number of draw rounds available for each group of task batches; 1 preserves original batch boundaries")
    p.add_argument("--decode-batch-size", type=int,
                   help="Maximum actual generated latents per AE call; default decodes the complete two-mode flow output")
    p.add_argument("--bf16-decode", action="store_true",
                   help="Opt in to BF16 CUDA autocast for greedy AE decoding; may change argmax outputs")
    p.set_defaults(gpu_profile=None)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--cfg-image", type=float, default=4.0)
    p.add_argument("--cfg-rna", type=float, default=5.0)
    p.add_argument("--bootstrap-repeats", type=int, default=2000)
    return p


if __name__ == "__main__":
    arguments = parser().parse_args()
    if min(arguments.batch_size, arguments.draws, arguments.draws_per_batch, arguments.steps,
           arguments.bootstrap_repeats, arguments.decode_batch_size if arguments.decode_batch_size is not None else 1) < 1:
        raise SystemExit("Batch sizes, draws, draw grouping, steps and bootstrap repeats must be positive")
    evaluate(arguments)
