import sys
from pathlib import Path
from chroma.layers.structure.rmsd import CrossRMSD
from chroma import Protein
from chroma import Chroma
# from chroma.data.protein import Protein

chroma = Chroma()

#load data from pdb file
pdb_paths = sys.argv[1:]

print('alt_id,pdb_id,elbo')
for path_to_pdb in pdb_paths:
    path_to_pdb = Path(path_to_pdb)
    gen= Protein.from_PDB(str(path_to_pdb))

    elbo = chroma.score_backbone(gen)['elbo'].score

    print(f'{path_to_pdb.parent.stem},{path_to_pdb.stem},{elbo}')

