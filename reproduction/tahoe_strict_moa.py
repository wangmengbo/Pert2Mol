"""Tahoe fold-local parent-disjoint fine-mechanism scoring and fitting-library class-frequency reference."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--prepared-root', required=True, type=Path)
parser.add_argument('--output', required=True, type=Path)
parser.add_argument('--drug-metadata', required=True, type=Path)
parser.add_argument('inputs', nargs='+', type=Path)
args = parser.parse_args()
R = str(args.prepared_root.resolve()) + "/"
meta = pd.read_parquet(args.drug_metadata).drop_duplicates('drug').set_index('drug')
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
rng = np.random.default_rng(0)
panels = {}


def panel(setting, fold):
    if (setting, fold) not in panels:
        pairs = pd.read_csv(R + f'prepared_fl_{setting}_f{fold}/pairs.csv', keep_default_na=False)
        smi = pairs[pairs.split.eq('train')].drop_duplicates('compound').set_index('compound').canonical_smiles
        assert smi.index.isin(meta.index).all(), 'panel compound without provenance'
        panels[setting, fold] = (list(smi.index), [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smi], meta.loc[smi.index, 'moa-fine'].to_numpy())
    return panels[setting, fold]


def boot(x):
    x = np.asarray(x)
    return np.percentile([x[rng.integers(len(x), size=len(x))].mean() for _ in range(1000)], [2.5, 97.5])


rows, export = [], []
for path in args.inputs:
    d = pd.read_csv(path, keep_default_na=False)
    d = d[d.variant.eq('correct')]
    setting, fold = d.setting.iloc[0], int(d.fold.iloc[0])
    names, fps, panel_moa = panel(setting, fold)
    for arm, a in d.groupby('arm'):
        recs = []
        for r in a.itertuples():
            moa = meta['moa-fine'][r.compound]
            if moa == 'unclear':
                continue
            n_same = int((panel_moa == moa).sum())
            hit, nn_name, sim = 0.0, '', np.nan
            if r.valid == 1:
                sims = DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(Chem.MolFromSmiles(r.canonical_generated_smiles)), fps)
                nn = int(np.argmax(sims))
                hit, nn_name, sim = float(panel_moa[nn] == moa), names[nn], sims[nn]
            plate, line, _, dose = r.condition_id.split('|')
            recs.append(dict(compound=r.compound, moa=moa, hit=hit, null=n_same / len(names), supported=n_same > 0))
            export.append(dict(arm=arm, setting=setting, fold=fold, condition_id=r.condition_id, draw=r.draw, cell_line=line, dose=float(dose), compound=r.compound, moa=moa,
                               generated=r.canonical_generated_smiles, valid=r.valid, neighbour=nn_name, neighbour_moa=panel_moa[nn] if r.valid == 1 else '', similarity=sim,
                               hit=hit, null=n_same / len(names)))
        m = pd.DataFrame(recs).groupby('compound').agg(moa=('moa', 'first'), hit=('hit', 'mean'), null=('null', 'first'), supported=('supported', 'first'))
        for stratum, g in (('all', m), ('supported', m[m.supported]), ('unsupported', m[~m.supported])):
            if not len(g):
                continue
            excess = g.hit - g.null
            balanced = g.groupby('moa').hit.mean().mean()
            rows.append(dict(arm=arm, setting=setting, fold=fold, stratum=stratum, n_compounds=len(g), n_classes=g.moa.nunique(), hit=g.hit.mean(), null=g.null.mean(),
                             excess=excess.mean(), lo=boot(excess)[0], hi=boot(excess)[1], class_balanced_hit=balanced))
out = pd.DataFrame(rows)
mol = pd.DataFrame(export)
mol.to_csv(str(args.output).replace('.csv', '_molecules.csv'), index=False)
# descriptive strata (condition rows; no compound-level inference): dose, cell line, and similarity of the nearest panel structure
mol['similarity_bin'] = pd.cut(mol.similarity, [0, .2, .3, .4, 1.01], right=False).astype(str)
strata = pd.concat([mol.groupby(['arm', 'setting', col]).agg(n_draws=('hit', 'size'), n_valid=('valid', 'sum'), hit=('hit', 'mean'), null=('null', 'mean')).reset_index()
                    .rename(columns={col: 'level'}).assign(by=col) for col in ('dose', 'cell_line', 'similarity_bin')])
strata['excess'] = strata.hit - strata.null
strata.to_csv(str(args.output).replace('.csv', '_strata.csv'), index=False)
out.to_csv(str(args.output), index=False)
print(out[out.stratum.isin(['all', 'supported'])].round(3).to_string(index=False))
