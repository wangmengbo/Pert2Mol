# Pert2Mol

Pert2Mol generates molecular structures from matched control and treatment phenotypes. Its multimodal representation combines transcriptomic and Cell Painting inputs. The latent generator uses rectified flow and student–teacher self-representation learning. The frozen OpenPhenom picture path and trainable bulk RNA path are implemented in `fm_encoders.py`.

## Installation

Use Python 3.10 and run the commands from the checkout directory. `requirements.yaml` records the original Linux CUDA environment and includes the HDF5 and single-cell data readers. A compatible CUDA driver is required for model training and generation. Structure and measured-response scoring run on CPU.

```bash
conda env create -f requirements.yaml
conda activate pert2mol
export PYTHONPATH="$PWD"
```

For CSV, Parquet and RNA array scoring without model training, install `requirements-evaluation.txt` instead in a Python environment.

## Data and pretrained components

Acquire the GDP RNA and microscopy measurements through [Ginkgo Datapoints](https://datapoints.ginkgo.bio/updates/GDPx3-dataset) under the provider's terms. Arrange matching sample metadata and image fields as follows. `PERT2MOL_GDP_DATA_DIR` points to the folder containing `processed_data/GDPx1x2_metadata.csv` and `GDPx3/metadata_updated.csv`. The image JSON, compound table and gene count array are explicit command-line inputs. Input formats and pairing rules are defined in `dataloaders/dataset_gdp.py` and `reproduction/gdp_data.py`.

Acquire the public Way [RNA and Cell Painting measurements](https://doi.org/10.1016/j.cels.2022.10.001) and [Tahoe-100M](https://huggingface.co/datasets/tahoebio/Tahoe-100M) from their providers. Exact manuscript runs additionally require the specified experiment manifests, ordered feature panels and assay files. Use the corresponding author to arrange access where distribution is permitted. The repository distributes software. Data files, third-party model weights and trained Pert2Mol checkpoints use their respective distribution terms.

Get the frozen microscopy backbone from [Recursion OpenPhenom](https://huggingface.co/recursionpharma/OpenPhenom) and a compatible pretrained molecular autoencoder from the corresponding author. Trained revision checkpoints are available from the corresponding author upon request. See [Reproduction](reproduction/README.md) for checkpoint and data requirements by table.

## Training and generation

The commands below are ordinary interface examples with the manuscript training budget (300 epochs, batch size 32). Exact reported-result reproduction additionally requires the corresponding frozen inputs, checkpoint and protocol in `reproduction/README.md`. The original training and inference interfaces remain available. Use `--foundation-backbone` for the paired OpenPhenom and bulk RNA configuration. The image backbone's control and treatment patch sequences feed the trainable image adapter. The RNA and image adapters supply two state-specific condition slots. The legacy SERE path uses the same interpolated latent with an offset teacher time embedding. The grouped and three-seed GDP refit commands described below interpolate a separate, less noisy teacher latent on the same rectified-flow trajectory.

```bash
export PERT2MOL_GDP_DATA_DIR=data/gdp
python train_pert2mol.py --dataset gdp --foundation-backbone --model pert2molSRA \
  --epochs 300 --batch-size 32 --lr 1e-4 --scheduler cosine \
  --vae checkpoints/checkpoint_autoencoder.ckpt \
  --drug-data-path data/gdp/chemistry/preprocessed_drugs.synonymous.pkl \
  --raw-drug-csv-path data/gdp/chemistry/complete_drug_data.csv \
  --image-json-path data/gdp/processed_data/image_paths.json \
  --gene-count-matrix-path data/gdp/processed_data/gene_counts.parquet
```

Use the same dataset flags, `--foundation-backbone` and `--vae` with `generate.py --ckpt PATH --model pert2molSRA --use-test-split --inference-mode generation --batch-size 32 --num-sampling-steps 50`. Use `evaluate.py --ckpt PATH --model pert2molSRA --run-generation` for molecule evaluation or `--run-conventional-retrieval` for profile retrieval. `diff_train_pert2mol.py` retains the diffusion training interface. The legacy `generate.py` example uses its own 2/2 compositional guidance and confidence-ranked candidate output; it is not an exact replay of the manuscript's anchored 4/5 GDP evaluation. The separate experiment entrypoints retain their specified sampling protocols. Confirm options with each entry point's `--help`.

## Additional experiments

[Reproduction](reproduction/README.md) describes GDP compound-grouped and independent-well/condition runs, the GDP guidance replay and measured-neighbour test, Way generation and candidate-panel scoring, and Tahoe RNA and annotation transfer. The machine-readable protocol specifications are in [`reproduction/protocols.json`](reproduction/protocols.json).

## License

Pert2Mol-authored code and documentation are licensed under the [MIT License](LICENSE). Third-party sources retain their own notices and terms. The Salesforce-origin `xbert.py` carries its redistribution terms in the file. The Meta-origin DiT download utility and related upstream material retain the [DiT upstream terms](https://github.com/facebookresearch/DiT/blob/main/LICENSE.txt). Refer to the data and model providers for their terms.
