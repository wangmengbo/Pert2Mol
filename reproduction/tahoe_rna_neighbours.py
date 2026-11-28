"""Tahoe thresholded measured-neighbour signed RNA agreement with matched random and cell-line comparisons."""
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
parser.add_argument('inputs', nargs='+', type=Path)
args = parser.parse_args()
P = str(args.prepared_root.resolve()) + "/"
TAUS = (0.4, 0.5, 0.6, 0.7)
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
with np.load(P + 'prepared_measured/arrays.npz') as a:
    delta = a['treatment'] - a['control'][pd.read_csv(P + 'prepared_measured/pairs.csv').control_row.to_numpy()]
rng = np.random.default_rng(0)


def pearson(x, y):
    x, y = x - x.mean(), y - y.mean()
    return float(x @ y / np.sqrt((x @ x) * (y @ y)))


def run(path):
    name = path.name[:-len('_gen.csv')]
    fold = re.search(r'cho_.*_f(\d)_', name)
    pairs = pd.read_csv(P + ('prepared_measured_heldout_f%s' % fold.group(1) if fold else 'prepared_measured') + '/pairs.csv')
    assert (pairs.pair_id.to_numpy() == np.arange(len(pairs))).all()
    train = pairs[pairs.split.eq('train')]
    smiles = train.drop_duplicates('compound').set_index('compound').canonical_smiles
    fps = {c: gen.GetFingerprint(Chem.MolFromSmiles(s)) for c, s in smiles.items()}
    names = list(fps)
    profile = {k: delta[g.index.to_numpy()].mean(0) for k, g in train.groupby(['compound', 'cell_line'])}
    by_line = {}
    for (c, l), v in profile.items():
        by_line.setdefault(l, {})[c] = v
    cond = pairs.set_index('condition_id')
    g = pd.read_csv(path)
    g = g[g.variant.eq('correct') & g.valid.eq(1)]
    out = []
    for r in g.itertuples():
        t = cond.loc[r.condition_id]
        target = delta[t.pair_id]
        other = pairs[pairs.cell_line.eq(t.cell_line) & pairs.compound.ne(t.compound)]
        shuffled = delta[other.pair_id.iloc[rng.integers(len(other))]]
        rand = names[rng.integers(len(names))]
        while rand == t.compound or (rand, t.cell_line) not in profile:
            rand = names[rng.integers(len(names))]
        fp = gen.GetFingerprint(Chem.MolFromSmiles(r.canonical_generated_smiles))
        sims = np.array(DataStructs.BulkTanimotoSimilarity(fp, [fps[c] for c in names]))
        pool = [c for c in names if c != t.compound and (c, t.cell_line) in profile]
        for tau in TAUS:
            nb = [profile[(c, t.cell_line)] for c, s in zip(names, sims) if s >= tau and c != t.compound and (c, t.cell_line) in profile]
            out.append(dict(run=name, condition_id=r.condition_id, cell_line=t.cell_line, compound=t.compound, tau=tau, covered=bool(nb),
                            line_mean=pearson(np.mean([v for c, v in by_line[t.cell_line].items() if c != t.compound], 0), target),
                            real=pearson(np.mean(nb, 0), target) if nb else np.nan,
                            shuffled=pearson(np.mean(nb, 0), shuffled) if nb else np.nan,
                            random_molecule=pearson(profile[(rand, t.cell_line)], target),
                            random_matched=pearson(np.mean([profile[(c, t.cell_line)] for c in rng.choice(pool, len(nb), replace=False)], 0), target) if nb else np.nan))
    return pd.DataFrame(out)


if __name__ == '__main__':
    pd.concat([run(f) for f in args.inputs]).to_csv(str(args.output), index=False)
