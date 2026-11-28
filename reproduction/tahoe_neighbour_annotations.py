"""Tahoe five-fold chemical-neighbour fine mechanism and shared-target annotation transfer."""
import re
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
P = str(args.prepared_root.resolve()) + "/"
meta = pd.read_parquet(args.drug_metadata).drop_duplicates('drug').set_index('drug')
moa = meta['moa-fine']
targets = meta.targets.map(lambda t: set(t.replace(' ', '').split(',')) if t else set())
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
with np.load(P + 'prepared_measured/arrays.npz') as a:
    delta = a['treatment'] - a['control'][pd.read_csv(P + 'prepared_measured/pairs.csv').control_row.to_numpy()]
rng = np.random.default_rng(0)
rows = []
for path in args.inputs:
    name = path.name[:-len('_gen.csv')]
    k = re.search(r'cho_.*_f(\d)_', name).group(1)
    pairs = pd.read_csv(P + 'prepared_measured_heldout_f%s/pairs.csv' % k)
    train = pairs[pairs.split.eq('train')]
    smiles = train.drop_duplicates('compound').set_index('compound').canonical_smiles
    names = list(smiles.index)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
    profile = {key: delta[g.index.to_numpy()].mean(0) for key, g in train.groupby(['cell_line', 'compound'])}
    cond = pairs.set_index('condition_id')
    g = pd.read_csv(path)
    g = g[g.variant.eq('correct') & g.valid.eq(1)]
    for r in g.itertuples():
        t = cond.loc[r.condition_id]
        if moa[t.compound] == 'unclear':
            continue
        nn = names[int(np.argmax(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(Chem.MolFromSmiles(r.canonical_generated_smiles)), fps)))]
        rand = names[rng.integers(len(names))]
        cands = [c for (line, c) in profile if line == t.cell_line]
        pn = cands[int(np.argmax([np.corrcoef(profile[(t.cell_line, c)], delta[t.pair_id])[0, 1] for c in cands]))] if r.draw == 0 else None
        row = dict(run=name, compound=t.compound, moa_gen=moa[nn] == moa[t.compound], moa_rand=moa[rand] == moa[t.compound],
                   tgt_gen=bool(targets[nn] & targets[t.compound]) if targets[t.compound] else np.nan,
                   tgt_rand=bool(targets[rand] & targets[t.compound]) if targets[t.compound] else np.nan)
        if pn:
            row.update(moa_profile=moa[pn] == moa[t.compound], tgt_profile=bool(targets[pn] & targets[t.compound]) if targets[t.compound] else np.nan)
        rows.append(row)
d = pd.DataFrame(rows)
d['arm'] = [re.sub(r'_f\d_seed\d+$', '', r) for r in d.run]
boot = lambda x: np.percentile([x.iloc[rng.integers(len(x), size=len(x))].mean() for _ in range(1000)], [2.5, 97.5])
out = []
for arm, a in d.groupby('arm'):
    m = a.groupby('compound')[['moa_gen', 'moa_rand', 'moa_profile', 'tgt_gen', 'tgt_rand', 'tgt_profile']].mean()
    dm, dt = (m.moa_gen - m.moa_rand), (m.tgt_gen - m.tgt_rand).dropna()
    out.append(dict(arm=arm, compounds=len(m), moa_gen=m.moa_gen.mean(), moa_random=m.moa_rand.mean(), moa_profile_nn=m.moa_profile.mean(), moa_diff=dm.mean(), lo=boot(dm)[0], hi=boot(dm)[1],
                    tgt_gen=m.tgt_gen.mean(), tgt_random=m.tgt_rand.mean(), tgt_profile_nn=m.tgt_profile.mean(), tgt_diff=dt.mean(), tlo=boot(dt)[0], thi=boot(dt)[1]))
open(str(args.output), 'w').write(pd.DataFrame(out).round(3).to_string(index=False))
print(pd.DataFrame(out).round(3).to_string(index=False))
