"""Report model sizes or compare local checkpoints at batch one."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from thop import profile

from models.yolo import Model
from models.experimental import attempt_load
from utils.datasets import letterbox
from utils.general import non_max_suppression

ROOT = Path(__file__).resolve().parent
SIZE = 640


def profiles():
    sample = torch.zeros(1, 3, SIZE, SIZE)
    for config in sorted((ROOT / 'models').glob('*.yaml')):
        model = Model(str(config)).eval()
        output = model(sample)[0]
        if output.shape != (1, 25200, 8) or not torch.isfinite(output).all():
            raise RuntimeError(f'Bad outputs from {config.stem}')
        params = sum(p.numel() for p in model.parameters())
        macs, _ = profile(model, inputs=(sample,), verbose=False)
        yield dict(model=config.stem, parameters=params, estimated_GFLOPs=round(macs * 2e-9, 3))


def load_inputs(folder, device, dtype):
    files = sorted(p for p in folder.rglob('*') if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'})
    if not files:
        raise ValueError('Supply a folder containing local images')
    for i in np.linspace(0, len(files) - 1, min(32, len(files)), dtype=int):
        img = cv2.imread(str(files[i]))
        if img is None:
            raise ValueError('Could not decode a benchmark image')
        padded = letterbox(img, SIZE, auto=False)[0]
        rgb = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
        yield torch.from_numpy(rgb).to(device=device, dtype=dtype).div_(255).unsqueeze(0)


def measure(weights, folder, device, rounds):
    dtype = torch.float16 if device.type == 'cuda' else torch.float32
    images = list(load_inputs(folder, device, dtype))
    models, rows = [], []
    for idx, path in enumerate(weights):
        model = attempt_load(str(path), map_location=device).eval().to(dtype=dtype)
        for x in images:
            non_max_suppression(model(x)[0], 0.25, 0.45)
        models.append(model)
        rows.append(dict(input_order=idx + 1, model=path.stem, device=str(device),
                         precision=str(dtype), samples=len(images)*rounds, batch=1))
    sync = torch.cuda.synchronize if device.type == 'cuda' else lambda: None
    order = list(range(len(models)))
    for mode in ('forward', 'with_nms'):
        samples = [[] for _ in models]
        for i in range(rounds):
            start_idx = i % len(models)
            seq = order[start_idx:] + order[:start_idx]
            for j in (seq if i < rounds / 2 else seq[::-1]):
                model = models[j]
                sync()
                for x in images:
                    start = perf_counter()
                    pred = model(x)[0]
                    if mode == 'with_nms':
                        non_max_suppression(pred, 0.25, 0.45)
                    sync()
                    samples[j].append((perf_counter() - start) * 1000)
        for row, values in zip(rows, samples):
            for q in (50, 95):
                row[f'{mode}_p{q}_ms'] = round(float(np.percentile(values, q)), 3)
    return rows


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', nargs='+', type=Path, help='trusted local .pt checkpoints, in order')
    parser.add_argument('--images', type=Path, help='folder of local images')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--rounds', type=int, default=8)
    parser.add_argument('--output', type=Path, help='optional new CSV file')
    args = parser.parse_args()
    if bool(args.weights) != bool(args.images) or args.rounds < 1:
        parser.error('Use both --weights and --images or neither. Rounds must be positive.')
    if args.weights and args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable. Use --device cpu.')
    torch.set_num_threads(3)
    torch.manual_seed(1)
    rows = measure(args.weights, args.images, torch.device(args.device), args.rounds) if args.weights else list(profiles())
    for row in rows:
        print(row)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', newline='', encoding='utf8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
