"""Repeat the 10-worker comparison of thesis 4.4.3 with 12 seeds and 5 timed epochs.

Three configurations, each in a fresh process:
  orig-w10-persistent  original muKG collate_fn, 10 workers kept alive between epochs (primary)
  orig-w10-default     same, with the original DataLoader arguments (workers restarted every epoch)
  M10-GPU              proposed method 2, timed by confirmation_jobs.update_epoch as in thesis table 4.4

The sealed package src/py/experiments/formal_v1 is imported, never written.
Rules for reading the result: docs/formal_v1/SUPPL_W10_TIMING_BRIEF.md

    python3 scripts/thesis_bench_w10/bench_w10.py run --out output/results/thesis_w10_timing_v1
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
CONFIGS = ('orig-w10-persistent', 'orig-w10-default', 'M10-GPU')
SEALED = 'src/py/experiments/formal_v1'
WORKERS = 10


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def original_epoch(root, model, opt, loader, cfg, epoch, mode):
    """confirmation_jobs.update_epoch with the batches coming from the original loader."""
    import torch
    from src.py.experiments.formal_v1 import core, runtime
    runtime.gpu_snapshot(root, epoch, f'before_{mode}')
    model.train()
    losses = torch.zeros((), device='cuda')
    steps = examples = wait = 0
    runtime.sync('cuda')
    start = time.perf_counter_ns()
    batches = iter(loader)
    while True:
        t0 = time.perf_counter_ns()
        data = next(batches, None)
        wait += time.perf_counter_ns() - t0
        if data is None:
            break
        opt.zero_grad(set_to_none=True)
        data = data.to('cuda')
        n = data.shape[1] // (cfg.negatives + 1)
        ph, pr, pt = data[:, :n]
        nh, nr, nt = data[:, n:].reshape(3, n, cfg.negatives)
        loss = core.adversarial_loss(model(ph, pr, pt)[:, None], model(nh, nr, nt), cfg.adv)
        loss.backward()
        opt.step()
        losses += loss.detach()
        steps += 1
        examples += n
    runtime.sync('cuda')
    elapsed = time.perf_counter_ns() - start
    mean_loss = float(losses.cpu()) / steps
    if not math.isfinite(mean_loss):
        raise FloatingPointError('Nonfinite training loss')
    runtime.gpu_snapshot(root, epoch, f'after_{mode}')
    runtime.append(root/'epochs.csv', {'epoch': epoch, 'phase': mode, 'epoch_time_ns': elapsed,
                   'examples': examples, 'steps': steps, 'mean_batch_loss': mean_loss,
                   'data_wait_ns': wait})


def worker(args):
    import torch
    from torch.utils.data import DataLoader
    from src.py.experiments.formal_v1 import confirmation_jobs as jobs, data, runtime
    from src.py.experiments.formal_v1.protocol import Config
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(10)
    cfg = Config(protocol='thesis-w10-timing-v1')
    dataset = data.load(args.data, include_test=False)
    train = dataset['train']
    if args.config != 'M10-GPU':
        from src.py.experiments.formal_v1.reference.dataloader import PyTorchTrainDataset
        kgs = SimpleNamespace(relation_triples_list=train, entities_list=list(range(dataset['entities'])))
        source = PyTorchTrainDataset(train, cfg.negatives, kgs)
        runtime.seed_all(args.seed)
        loader = DataLoader(source, batch_size=cfg.batch_size, collate_fn=source.collate_fn, shuffle=True,
                            pin_memory=True, num_workers=WORKERS, drop_last=False,
                            persistent_workers=args.config == 'orig-w10-persistent')
        model, opt, _ = jobs.build(dataset, cfg, 'M10-GPU', args.seed, 'cuda')
    else:
        model, opt, sampler = jobs.build(dataset, cfg, 'M10-GPU', args.seed, 'cuda')
    for epoch in range(1, args.epochs + 2):
        mode = 'warmup' if epoch == 1 else 'measured'
        if args.config == 'M10-GPU':
            jobs.update_epoch(root, model, opt, sampler, train, cfg, args.seed, epoch, mode)
        else:
            original_epoch(root, model, opt, loader, cfg, epoch, mode)
    write(root/'status.json', {'status': 'complete', 'config': args.config, 'seed': args.seed})


def read(root, config, seed, epochs, triples):
    with (root/'epochs.csv').open() as f:
        rows = list(csv.DictReader(f))
    if [r['phase'] for r in rows] != ['warmup'] + ['measured'] * epochs:
        raise ValueError(f'{root}: unexpected epochs')
    if any(int(r['examples']) != triples or int(r['steps']) != math.ceil(triples/5000) for r in rows):
        raise ValueError(f'{root}: an epoch did not cover the training data once')
    measured = rows[1:]
    seconds = [int(r['epoch_time_ns'])/1e9 for r in measured]
    row = {'config': config, 'seed': seed, 'epoch_seconds': seconds, 'mean_seconds': statistics.mean(seconds)}
    if 'data_wait_ns' in rows[0]:
        row['mean_wait_seconds'] = statistics.mean(int(r['data_wait_ns'])/1e9 for r in measured)
    return row


def shell(*command):
    return subprocess.run(command, cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def run(args):
    import scipy
    import torch
    from src.py.experiments.formal_v1.protocol import paired_summary
    out = (REPO/args.out).resolve()
    if out.exists():
        raise SystemExit(f'{out} already exists; stop')
    if shell('git', 'status', '--porcelain', '--', SEALED, 'scripts/thesis_bench_w10'):
        raise SystemExit('Sealed package or benchmark script differs from the commit; stop')
    if shell('nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'):
        raise SystemExit('Another process is using the GPU; stop')
    if os.getloadavg()[0] > args.max_load:
        raise SystemExit(f'CPU load {os.getloadavg()[0]:.1f} is above {args.max_load}; stop')
    out.mkdir(parents=True)
    write(out/'environment.json', {
        'commit': shell('git', 'rev-parse', 'HEAD'), 'started_unix': time.time(),
        'loadavg': os.getloadavg(), 'python': sys.version, 'torch': torch.__version__,
        'scipy': scipy.__version__, 'platform': platform.platform(), 'logical_cores': os.cpu_count(),
        'gpu': shell('nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'),
        'seeds': [args.first_seed, args.first_seed + args.seeds - 1], 'timed_epochs': args.epochs})
    rows = []
    for i in range(args.seeds):
        seed = args.first_seed + i
        for j in range(3):
            config = CONFIGS[(i + j) % 3]
            root = out/'jobs'/f'{config}-{seed}'
            root.parent.mkdir(exist_ok=True)
            with (out/f'jobs/{config}-{seed}.log').open('w') as log:
                code = subprocess.run([sys.executable, '-B', __file__, 'worker', '--config', config, '--seed', str(seed),
                                       '--epochs', str(args.epochs), '--data', str(REPO/args.data), '--out', str(root)],
                                      cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
            if code:
                raise SystemExit(f'{config} seed {seed} failed (exit {code}); see {log.name}')
            rows.append(read(root, config, seed, args.epochs, 272115))
            print(f"{len(rows)}/{3*args.seeds} {config} {seed} {rows[-1]['mean_seconds']:.4f} s", flush=True)
    table = {(r['config'], r['seed']): r['mean_seconds'] for r in rows}
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    summary = {'complete': len(rows), 'expected': 3*args.seeds, 'runs': rows, 'seconds': {}, 'ratio_to_M10_GPU': {}}
    for config in CONFIGS:
        values = [table[config, s] for s in seeds]
        summary['seconds'][config] = {'mean': statistics.mean(values),
                                      'std': statistics.stdev(values) if len(values) > 1 else None}
        if config != 'M10-GPU':
            summary['ratio_to_M10_GPU'][config] = paired_summary([table[config, s]/table['M10-GPU', s] for s in seeds])
    write(out/'summary.json', summary)
    print(json.dumps({k: summary[k] for k in ('complete', 'expected', 'seconds')}, indent=2))
    for config, value in summary['ratio_to_M10_GPU'].items():
        print(config, 'geometric mean', value['geometric_mean'], 'ci95', value['ci95'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run')
    r.add_argument('--out', required=True)
    r.add_argument('--seeds', type=int, default=12)
    r.add_argument('--first-seed', type=int, default=561)
    r.add_argument('--max-load', type=float, default=2.0)
    w = sub.add_parser('worker')
    w.add_argument('--out', required=True)
    w.add_argument('--config', choices=CONFIGS, required=True)
    w.add_argument('--seed', type=int, required=True)
    for p in (r, w):
        p.add_argument('--epochs', type=int, default=5)
        p.add_argument('--data', default='src/py/data/FB15K237')
    args = parser.parse_args()
    {'run': run, 'worker': worker}[args.command](args)


if __name__ == '__main__':
    main()
