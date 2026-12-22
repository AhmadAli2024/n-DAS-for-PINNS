"""Locations of the run data and caches; make_figures.py sets DAS_DATA and DAS_WORK."""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('DAS_DATA', os.path.join(ROOT, 'cache', 'data'))
WORK = os.environ.get('DAS_WORK', os.path.join(ROOT, 'cache'))
NPZ = os.path.join(WORK, 'npz')
SOL = os.path.join(WORK, 'sol')
BURGERS_REF = os.path.join(WORK, 'burgers_exact_201.npy')
