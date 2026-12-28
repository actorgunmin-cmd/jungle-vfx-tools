"""Make paired ComfyUI UI/API graphs per block. Never sends jobs to a server."""
from pathlib import Path
import argparse
import json

ROOT = Path(__file__).resolve().parents[1] / 'workflows'


def blocks(count, size=32, margin=4):
    """Return read start, read length, head trim and output length."""
    if count < 1 or size < 1 or margin < 0:
        raise ValueError("Positive frame count and block size required, margin >= 0")
    for start in range(0, count, size):
        stop = min(count, start + size)
        left = max(0, start - margin)
        right = min(count, stop + margin)
        yield left, right - left, start - left, stop - start


def dump(path, obj):
    with path.open('x', encoding='utf-8') as fp:
        json.dump(obj, fp, ensure_ascii=False, indent=2)
        fp.write('\n')


def prepare(video, hints, output, fps=24, size=32):
    if not video or '/' in video or '\\' in video or ':' in video:
        raise ValueError('Use just the filename of the video in ComfyUI/input')
    if fps < 1:
        raise ValueError('FPS must be positive')
    hints = hints.resolve(strict=True)
    images = sorted(p for p in hints.iterdir() if p.is_file() and
                    p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.webp', '.tiff', '.bmp'})
    if not images or any(p.suffix.lower() != '.png' or not p.stem.isdecimal() or
                         int(p.stem) != i for i, p in enumerate(images)):
        raise ValueError('Supply one PNG per source frame, zero-based with padded names')
    windows = list(blocks(len(images), size))
    ui, api = [json.loads((ROOT / f'CorridorKey2_Rope_{mode}.json').read_text(encoding='utf-8'))
               for mode in ('workflow', 'api')]
    nodes = {n['id']: n for n in ui['nodes']}
    output.mkdir(parents=True, exist_ok=False)
    manifest = []
    for left, length, trim, keep in windows:
        first = left + trim
        tag = f'{first:06d}'
        def put(i, key, value):
            node = api[str(i)]
            if node['class_type'] != nodes[i]['type'] or key not in node['inputs']:
                raise ValueError(f'Template node {i} changed')
            node['inputs'][key] = nodes[i]['widgets_values'][0] = value
        put(1, 'file', video)
        for i, value in enumerate((left, length, trim, keep), 2):
            put(i, 'value', value)
        for i in (6, 7):
            put(i, 'expression', f'a / {fps}')
        put(10, 'folder', hints.as_posix())
        put(14, 'filename_prefix', f'Jungle/{tag}/key')
        put(15, 'fps', float(fps))
        put(16, 'filename_prefix', f'Jungle/{tag}/qc')
        for i in (18, 20):
            put(i, 'batch_index', min(4, keep - 1))
        dump(output / f'{tag}.json', ui)
        dump(output / f'{tag}.api.json', api)
        manifest.append(dict(first=first, last=first+keep-1, read=left,
                             length=length, trim=trim, keep=keep))
    dump(output / 'blocks.json', manifest)
    return manifest


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('video', help='Video filename inside ComfyUI/input')
    cli.add_argument('hints', type=Path, help='Folder of aligned, single-channel PNGs')
    cli.add_argument('output', type=Path, help='New graph directory')
    cli.add_argument('--fps', type=int, default=24)
    cli.add_argument('--block', type=int, default=32)
    args = cli.parse_args()
    print(len(prepare(args.video, args.hints, args.output, args.fps, args.block)),
          'blocks prepared. Check the first graph in ComfyUI before rendering.')
