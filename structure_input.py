"""Read one ordered RNA trace per file in the supplied model order."""
import numpy as np


def read_trace(path, chain_id):
    try:
        import gemmi
    except ImportError as exc:
        raise ValueError('structure files require Gemmi: python -m pip install gemmi') from exc
    structure = gemmi.read_structure(str(path))
    if len(structure) != 1:
        raise ValueError(f'{path}: expected one model per file')
    chains = [chain for chain in structure[0] if chain.name == chain_id]
    if len(chains) != 1:
        raise ValueError(f'{path}: expected a single chain with ID {chain_id!r}')
    residues, points = [], []
    seen = set()
    for residue in chains[0]:
        if residue.is_water():
            continue
        if residue.name not in ('A', 'C', 'G', 'U'):
            raise ValueError(f'{path}: unsupported residue {residue.name} at {residue.seqid}')
        key = (residue.seqid.num, residue.seqid.icode)
        if key in seen:
            raise ValueError(f'{path}: duplicate residue ID {residue.seqid}')
        seen.add(key)
        atoms = [atom for atom in residue if atom.name == "C3'"]
        if len(atoms) != 1:
            raise ValueError(f"{path}: expected exactly one C3' at residue {residue.seqid}")
        residues.append((key, residue.name))
        points.append(list(atoms[0].pos))
    if len(points) < 2:
        raise ValueError(f'{path}: need at least two RNA residues')
    return residues, points


def read_pool(files, chain_id):
    if len(files) == 1 and files[0].suffix.lower() == '.npz':
        if chain_id is not None:
            raise ValueError('--chain applies only to structure files')
        with np.load(files[0], allow_pickle=False) as pool:
            return np.asarray(pool['coords'], dtype=float)
    if len(files) < 2 or chain_id is None:
        raise ValueError('supply at least two structure files and --chain')
    reference = None
    models = []
    for path in files:
        residues, points = read_trace(path, chain_id)
        if reference is None:
            reference = residues
        elif residues != reference:
            raise ValueError(f'{path}: residue identities, numbering or order differ from {files[0]}')
        models.append(points)
    return np.asarray(models, dtype=float)
