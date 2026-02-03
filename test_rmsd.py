import pickle
import sys
from pathlib import Path

#load data from pdb file
pdb_paths = sys.argv[1:]

print('alt_id,pdb_id,rmsd')
for path_to_pdb in pdb_paths:
    path_to_pdb = Path(path_to_pdb)

    with open(path_to_pdb.parent/'metrics.pkl', 'rb') as f:
        metrics = pickle.load(f)
    rmsd = min(metrics['rmsd'][-1])

    print(f'{path_to_pdb.parent.stem},{path_to_pdb.stem},{rmsd}')
