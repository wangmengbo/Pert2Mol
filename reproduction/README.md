# Reproduction

Run commands from the repository root with `PYTHONPATH="$PWD"`. Obtain the specified data and weights from their providers or the corresponding author. The documented original run outputs and per-method settings are separate protocols in `protocols.json`.

## Command scope

The root README gives ordinary training/generation examples: `train_pert2mol.py --epochs 300 --batch-size 32` and `generate.py --inference-mode generation --batch-size 32 --num-sampling-steps 50`, with the required data/model flags shown there. These do not by themselves reproduce a published score. The additional comparisons below use their own step-based training budgets, checkpoint rules and frozen inputs; the original 300-epoch budget does not replace these protocols. Commands with shell variables are templates: supply the stated experiment inputs and selected checkpoints. Saved-output scoring commands reproduce their specified endpoints from those records, not the upstream training run.

Table and figure numbers below refer to the final manuscript. Supplementary **section** numbers remain S1–S8 and are distinct from supplementary table numbers S1–S6. The repository does not include study data or checkpoints.

## GDP compound-grouped generation and structural scores (Table 2)

Prepare the official assay inputs and an image manifest containing `image_id` and `file_path`. RNA metadata, image metadata, H5AD row identity and the compound table are checked during manifest construction. Prepare RNA arrays separately for each fold. Highly variable genes are fitted only on the training compound partition and the fitting wells' matched controls.

```bash
python reproduction/gdp_data.py manifest --rna-metadata "$RNA_METADATA" \
  --image-metadata "$IMAGE_METADATA" --h5ad "$RNA_COUNTS" \
  --image-manifest "$IMAGE_MANIFEST" --drug-table "$DRUG_TABLE" \
  --output-dir work/gdp/manifest
for fold in 0 1 2 3 4; do
  python reproduction/gdp_data.py prepare-arrays --manifest-dir work/gdp/manifest --fold "$fold"
done
python reproduction/gdp_train.py cache --manifest-dir work/gdp/manifest --cache-dir work/gdp/cache \
  --openphenom "$OPENPHENOM_SNAPSHOT" --ae-checkpoint "$MOLECULAR_AE"
for fold in 0 1 2 3 4; do
  for arm in treatment difference concat paired; do
    run="work/gdp/fold${fold}_${arm}_seed42"
    python reproduction/gdp_train.py train --manifest-dir work/gdp/manifest --cache-dir work/gdp/cache \
      --fold "$fold" --representation "$arm" --seed 42 --batch-size 32 \
      --pretrain-steps 2000 --flow-steps 30000 --lr 1e-4 --output-dir "$run"
    python reproduction/gdp_generate.py --checkpoint "$run/best.pt" --output-dir "$run/evaluation" \
      --manifest-dir work/gdp/manifest --cache-dir work/gdp/cache --ae-checkpoint "$MOLECULAR_AE" \
      --draws 10 --steps 50 --seed 42 --cfg-image 4 --cfg-rna 5
  done
done
python reproduction/score_structure.py --protocol gdp --draws 10 --output work/gdp/paired.json \
  work/gdp/fold{0,1,2,3,4}_paired_seed42/evaluation/generated.csv
```

The grouped decoder reads the validation-selected EMA weights from `best.pt`. Repeat scoring for each representation. All-attempt scores assign zero to invalid SMILES. Valid-only scoring averages valid draws within each condition, then conditions within compound, then compounds. Conditions with zero valid draws are omitted from the valid-only average. The report records the number of compounds covered by valid draws. This is distinct from division of the all-attempt mean by validity.

## GDP measured RNA neighbours (Table S6; Supplementary Section S8)

Use the same grouped GDP manifest, fold-local expression arrays and seed-42 ten-draw candidate records as Table 2. Only fitting parents from the same cell line, dose and assay time provide reference responses. The score uses matched DMSO subtraction, a Morgan Tanimoto threshold of 0.60, and fitting-context, neighbour-count-matched random and same-context query reassignment controls. The output includes attempt- and query-level coverage, parent-level intervals, and explicit omissions when a comparison has no supported queries.

```bash
python -m reproduction.gdp_measured_neighbour --manifest-dir work/gdp/manifest \
  --runs-dir work/gdp --output-dir work/gdp/measured_neighbours
```

The archived readout contains no verified GDP mechanism/target annotation map.

## GDP matched wells and matched conditions (Table 3)

Obtain the frozen `well` and `condition` assignments. They use whole physical treatment and control wells and retain `manifest/{compounds,images,pairs,rna_samples}.csv` and `manifest/config.json`. `pairs.csv` supplies the explicit split and joins the measured RNA rows and microscopy features. Place each scope's manifest as `work/gdp_seen/$scope/manifests`. Run `reproduction/gdp_seen_data.py` to prepare fold-fit arrays, and use the common GDP cache command with the corresponding `--manifest-dir`. For each scope and representation run the following at seeds 42, 43 and 44.

```bash
python reproduction/gdp_seen_data.py --manifest-dir "work/gdp_seen/$scope/manifests"
python reproduction/gdp_seen_generate.py prepare-plan --base work/gdp_seen --scope "$scope"
python reproduction/gdp_seen_train.py train --representation "$arm" --seed "$seed" \
  --manifest-dir "work/gdp_seen/$scope/manifests" --cache-dir work/gdp_seen/cache \
  --batch-size 32 --pretrain-steps 2000 --flow-steps 30000 --output-dir "$run"
python reproduction/gdp_seen_generate.py evaluate --checkpoint "$run/last.pt" \
  --manifest-dir "work/gdp_seen/$scope/manifests" --cache-dir work/gdp_seen/cache \
  --ae-checkpoint "$MOLECULAR_AE" --output-dir "$run/evaluation" \
  --draws 10 --steps 50 --seed 42 --cfg-image 4 --cfg-rna 5
```

This decoder reads EMA weights from `last.pt`. Decoding records correct and across-compound permuted inputs with common draws. The grouped and seen-compound protocols use a teacher with independent per-example forward-time advances in `[0,0.05)`. Their scope-specific preparation, target rosters and nuisance-control fits should be kept separate.

## GDP seed-5601 guidance evaluation (Table 3 and Supplementary Section S6)

Use the saved `inner/ARM/{frozen_flow,last}` summaries and receipts to verify inner checkpoint selection. Use the selected `development/ARM` summaries, receipts and per-attempt `generated.csv` plus `selection/ARM.json` to replay the registered four-arm aggregates. The fixed guided row uses image/RNA guidance 4/5 and the 15,000-step checkpoints. The unguided row uses 1/1, the 5,000-step treatment checkpoint and 15,000-step checkpoints in the other arms. The generation exports retain ten attempts per condition and mode with common noise. Interval resampling operates over 39 target parents.

```bash
python -m reproduction.gdp_seed5601 select --run-dir "$GDP_UNGUIDED" --arm treatment --output chosen.json
python -m reproduction.gdp_seed5601 report --run-dir "$GDP_GUIDED" --setting guided --output guided.csv
python -m reproduction.gdp_seed5601 report --run-dir "$GDP_UNGUIDED" --setting unguided --output unguided.csv
```

This workflow replays saved generation outputs. Exact raw checkpoint regeneration uses the corresponding archived encoder and sampling configuration.

## Way structure scoring (Table 2 and Supplementary Section S5)

The designated Way evaluation uses 191 fixed parents, draws 0–15 per seed, and three seed-specific checkpoints selected on 106 separate parents. `score_structure.py` accepts the generation-record schema `compound,condition_id,target_smiles,training_seed,conditioning_mode,draw,canonical_generated_smiles`. Group by arm before passing its three inputs. The chemistry-only molecular autoencoder exposure is distinct from phenotype-supervised fitting. Use fitting-library reference files designated for each cohort and preserve each reference's candidate budget.

```bash
python reproduction/score_structure.py --protocol way --draws 16 --output way_simple.json \
  way_simple_seed1.csv way_simple_seed2.csv way_simple_seed3.csv
```

The separate 128-parent development panel (Table S2; Supplementary Section S5) uses its own saved treatment, difference, concat and multi-token paired generations and a matched 16-draw budget. Score all three seeds and both conditioning modes together. Supply the 16 reference draws from each of the three fitting-library methods as one CSV, or reconstruct them with `--fit-pairs` and the ordered fit-standardized `--profiles` NPZ. Library references use random fitting parents, RNA nearest and CP nearest. The random reference uses its fixed condition-specific RNG and the nearest references rank normalized phenotype differences before deduplicating parents.

```bash
python -m reproduction.way_panel128 --references "$WAY128_REFERENCES" \
  --output-dir work/way128/scored way128_generated/*.csv
```

The generated files record `representation`, `training_seed`, `condition_id`, `compound`, `target_smiles`, `conditioning_mode`, `draw`, `donor_condition_id`, `noise_seed` and `canonical_generated_smiles`. Saved references record `arm`, `condition_id`, `parent` (the query parent), `draw` and `canonical_generated_smiles`. The evaluator records all-attempt and valid-only Tanimoto, best-of-16, Hit@0.30, validity, candidate counts and parent-paired gains.

## Tahoe RNA and annotation-transfer readouts (Figure 6, Tables S4/S5 and Figures S1/S2; Supplementary Sections S4/S8)

The exact-structure evaluator takes distinct query and independent measurement `pairs.csv`/`arrays.npz` directories, a 2,000-gene panel NPZ, and the MSigDB H v2025.1 HGNC symbols GMT acquired from its provider. `pairs.csv` lists the condition ID, canonical structure, cell line, dose, plate, assay time, and JSON lists of treatment and control samples. `arrays.npz` contains one `signed_response` row per assay. The evaluator separates shared and independent DMSO and compares against context-matched other-compound responses.

```bash
python reproduction/tahoe_measured.py --query-assay "$QUERY_ASSAY" \
  --independent-bank "$MEASURED_BANK" --gene-panel "$GENE_PANEL" \
  --hallmark-gmt "$HALLMARK_GMT" --output-dir work/tahoe/measured tahoe_generations/*.csv
python reproduction/tahoe_rna_neighbours.py --prepared-root "$TAHOE_MATCHED_PREPARATION" \
  --output work/tahoe/rna_neighbours.csv ordered_scaffold_generations/*.csv
python reproduction/tahoe_neighbour_annotations.py --prepared-root "$TAHOE_MATCHED_PREPARATION" \
  --drug-metadata "$TAHOE_DRUG_METADATA" --output work/tahoe/annotations.txt ordered_scaffold_generations/*.csv
python reproduction/tahoe_strict_moa.py --prepared-root "$TAHOE_FOLD_LOCAL_PREPARATION" \
  --drug-metadata "$TAHOE_DRUG_METADATA" --output work/tahoe/strict_moa.csv strict_fold0_generations.csv
```

Use the fixed roster and order of generation inputs for each matched-random comparison. The thresholded RNA procedure uses the fitting-compound mean RNA signatures and reports coverage. The annotation procedure assigns the nearest fitting structure's existing MoA or target labels. The stricter scaffold-fold analysis keeps invalid attempts as misses and compares against a fitting-library class-frequency reference.

## Way preparation, training and decoding

`way_prepare.py` takes the frozen condition-order roster (`--pairs`, `--eval-manifest`) and numeric well profiles (`--rna-values`, `--cp-values`) indexed by `measurement_id`. Supply the treated and control assay mapping CSVs with `--rna-treated`, `--rna-controls`, `--cp-treated`, and `--cp-controls`. For fitting, the pairs specify `preprocess_role=fit/inner`. The control maps identify measurement ID and plate. The treatment maps add role and condition ID. For evaluation, use the same ordered feature panel and `--fit-scaling` from the fitting output. This applies the fit-control mean/scale and frozen CP feature mask. A fitting directory requires the compatible molecule-only autoencoder latent cache via `--molecular-cache`.

For a signed fitting directory and each seed 1–3, run the following for `treatment`, `difference_input`, `concat` and `control_delta_simple`. Use the specific training budget and exact checkpoint chosen for the seed and arm on the 106-parent selection panel.

```bash
python reproduction/way_train.py train --manifest-dir "$WAY_FIT" --cache-dir "$WAY_FIT" \
  --representation "$arm" --seed "$seed" --n-genes 978 --selection-weights raw \
  --pretrain-steps 1000 --encoder-freeze-steps 500 --flow-steps "$steps" --schedule-steps "$steps" \
  --molecular-alignment --molecular-pretrain-weight 0.1 --molecular-flow-weight 0.1 \
  --checkpoint-every 250 --output-dir "$run"
python reproduction/way_generate.py --prepared "$WAY_EVAL" --fitting-dir "$WAY_FIT" \
  --checkpoint "$WAY_SELECTED_CHECKPOINT" --ae-checkpoint "$MOLECULAR_AE" \
  --panel compound_disjoint --donors "$WAY_FROZEN_DONOR_MAP" --output "$run/generated.csv"
```

Use `--panel selection` with the 106-parent roster for checkpoint selection. For the designated 191-parent roster the decoder verifies disjoint connected parents and the frozen condition permutation. The three output CSVs feed the Way structure command above.

## GDP plain-baseline properties and candidates (Table 4 and Table S3; Supplementary Section S6)

Use the fixed seed-5741 selector and development preparation with cached patches, fit-only normalization, the same aligned condition data and shared chemistry-only initialization. The data contract identifies source files and their checksums. `gdp_plain_train.py` supports treatment, plain difference and concat with the original ReT/SERE generator. Supply the author-provided prepared directories and hashes required by `--help`, including the chemistry-only prior. Set `--seed 5741 --pretrain-steps 1200 --flow-steps 12000 --schedule-steps 12000 --selection-weights raw --molecular-pretrain-weight 0 --molecular-flow-weight 0`.

```bash
python reproduction/gdp_plain_generate.py prepare --prepared-dir "$GDP_DEVELOPMENT" --plan-dir "$GDP_PLAN"
python reproduction/gdp_plain_generate.py decode --prepared-dir "$GDP_DEVELOPMENT" --plan-dir "$GDP_PLAN" \
  --cache-dir "$GDP_CACHE" --checkpoint "$FINAL_RAW_CHECKPOINT" --ae-checkpoint "$MOLECULAR_AE" \
  --output plain_generated.csv
python reproduction/gdp_plain_metrics.py plain_generated.csv --output plain_metrics.json
```

The property command uses the fixed 1,000-attempt sample and the 39 equally weighted reference structures. The candidate command reports the first 16 correct and permuted draws per query. Each manuscript comparator uses its stated evaluation design.
