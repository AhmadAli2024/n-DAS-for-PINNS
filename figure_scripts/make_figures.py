"""Regenerate the figures and the table rows of the paper from the 42 training runs.

Usage: python make_figures.py OUT_DIR RUNS [RUNS ...]

Each RUNS is a folder that holds one subfolder per run (with run.json and model.pt, as
train.py writes them) or a zip file of such a folder. Together they must hold all 42 runs;
the benchmark is recognized by the start of the run name (wave_, heat_, poisson2d_, burgers_).
Writes OUT_DIR/figures (all figures except the spurious-alignment figure, whose runs with
p=921 are not among the 42), OUT_DIR/table_rows.txt (the LaTeX rows of the result tables),
and a cache in OUT_DIR/cache so that later calls skip the conversion.
Needs numpy, scipy, and matplotlib, about 2 GB of memory, and a few minutes.
"""
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from preprocess import convert

FOLDER = {'wave': 'paper_section_sgd_wave', 'heat': 'paper_section_sgd_heat',
          'poisson2d': 'paper_section_gn_poisson2d', 'burgers': 'burgers'}
EXPECTED = {'paper_section_sgd_wave': 9, 'paper_section_sgd_heat': 9,
            'paper_section_gn_poisson2d': 9, 'burgers': 15}
SAFE = re.compile(r'^[A-Za-z0-9._-]+$')


def folder_of(run):
    for prefix, folder in FOLDER.items():
        if run.startswith(prefix + '_'):
            return folder
    return None


def runs_in_folder(path):
    for run in sorted(os.listdir(path)):
        files = [os.path.join(path, run, n) for n in ('run.json', 'model.pt')]
        if all(os.path.isfile(f) for f in files):
            yield run, (lambda f=files[0]: open(f, 'rb')), (lambda f=files[1]: open(f, 'rb').read())


def runs_in(z):
    for name in z.namelist():
        parts = [p for p in name.split('/') if p not in ('', '.')]
        if len(parts) == 2 and parts[1] == 'run.json':
            base = name[:-len('run.json')]
            yield parts[0], (lambda n=name: z.open(n)), (lambda b=base: z.read(b + 'model.pt'))
        elif len(parts) == 1 and parts[0].endswith('.zip'):
            inner = zipfile.ZipFile(io.BytesIO(z.read(name)))
            files = {m.rsplit('/', 1)[-1]: m for m in inner.namelist()}
            if 'run.json' in files and 'model.pt' in files:
                yield (parts[0][:-4], (lambda i=inner, m=files['run.json']: i.open(m)),
                       (lambda i=inner, m=files['model.pt']: i.read(m)))


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    out, sources = os.path.abspath(sys.argv[1]), sys.argv[2:]
    cache = os.path.join(out, 'cache')
    data, npz = os.path.join(cache, 'data'), os.path.join(cache, 'npz')
    found = {f: 0 for f in EXPECTED}
    for path in sources:
        folder_given = os.path.isdir(path)
        with contextlib.nullcontext(path) if folder_given else zipfile.ZipFile(path) as z:
            for run, open_json, read_model in (runs_in_folder(z) if folder_given else runs_in(z)):
                folder = folder_of(run)
                if folder is None or not SAFE.match(run):
                    continue
                found[folder] += 1
                rundir = os.path.join(data, folder, run)
                os.makedirs(rundir, exist_ok=True)
                model = os.path.join(rundir, 'model.pt')
                if not os.path.exists(model):
                    with open(model, 'wb') as f:
                        f.write(read_model())
                if not os.path.exists(os.path.join(npz, folder, run + '.npz')):
                    with open_json() as f:
                        n, p = convert(json.load(f), folder, run, npz)
                    print('converted', folder, run, '(%d log entries, p=%d)' % (n, p), flush=True)
    missing = {f: (found[f], EXPECTED[f]) for f in EXPECTED if found[f] != EXPECTED[f]}
    if missing:
        sys.exit('runs found / expected: %s' % missing)
    figs = os.path.join(out, 'figures')
    os.makedirs(figs, exist_ok=True)
    env = dict(os.environ, DAS_DATA=data, DAS_WORK=cache)
    for step in [['solutions.py'], ['fig_wave.py', figs], ['fig_poisson.py', figs], ['fig_heat.py', figs],
                 ['fig_burgers.py', figs], ['fig_overview.py', figs], ['fig_main_extra.py', figs],
                 ['fig_sm_solutions.py', figs, 'galleries']]:
        subprocess.run([sys.executable, '-I', os.path.join(HERE, step[0])] + step[1:], env=env, check=True)
    with open(os.path.join(out, 'table_rows.txt'), 'w') as f:
        subprocess.run([sys.executable, '-I', os.path.join(HERE, 'tables.py')], env=env, check=True, stdout=f)
    print('figures in', figs, 'and table rows in', os.path.join(out, 'table_rows.txt'))


if __name__ == '__main__':
    main()
