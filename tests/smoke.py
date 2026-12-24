"""Exercise the local CLI on disposable numerical fixtures, without a dataset."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env, check=True)


def smoke(folder):
    rng = np.random.default_rng(123)
    config = yaml.safe_load((ROOT / 'data/tomato.yaml').read_text(encoding='utf8'))
    for split, count in [('train', 8), ('val', 4)]:
        images, labels = folder / 'images' / split, folder / 'labels' / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        config[split] = images.as_posix()
        for i in range(count):
            noise = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
            if not cv2.imwrite(str(images / f'{i}.png'), noise):
                raise OSError('Cannot write temporary test input')
            x = 0.3 + 0.05 * i
            (labels / f'{i}.txt').write_text(f'{i % 3} {x} {1-x} {0.2+x/5} {0.3-x/6}\n', encoding='utf8')
    data = folder / 'fixture.yaml'
    data.write_text(yaml.safe_dump(config), encoding='utf8')
    opts = ['--data', data, '--device', 'cpu', '--batch-size', '8', '--workers', '0',
            '--img-size', '128', '--project', folder]
    # Exactly one batch. Check wiring, never report these numbers as model accuracy.
    run('train.py', *opts, '--name', 'fit', '--epochs', '1', '--noautoanchor')
    best = folder / 'fit/weights/best.pt'
    run('test.py', *opts, '--weights', best, '--name', 'eval')
    result = json.loads((folder / 'eval/metrics.json').read_text(encoding='utf8'))
    assert result['images'] == 4
    run('detect.py', '--weights', best, '--source', images / '0.png', '--device', 'cpu',
        '--project', folder, '--name', 'infer', '--img-size', '128')
    assert (folder / 'infer/0.png').is_file()
    run('benchmark.py', '--weights', best, '--images', images, '--rounds', '1',
        '--device', 'cpu', '--output', folder / 'timing.csv')
    assert 'with_nms_p50_ms' in (folder / 'timing.csv').read_text(encoding='utf8')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='tomato-check-') as tmp:
        smoke(Path(tmp))
    print('Smoke test passed. All fixtures and test outputs removed.')
