"""Recompose ordered PNG passes, make a registered breakdown or check a CFR export."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import tempfile
import av
import cv2 as cv
import numpy as np


def load(path):
    image = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if image is None or image.dtype not in (np.uint8, np.uint16):
        raise ValueError(f'Expected an 8 or 16 bit PNG at {path}')
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError(f'Expected RGB or RGBA at {path}')
    return image.astype(np.float32) / np.iinfo(image.dtype).max


def over(back, layer, mode):
    if layer.shape[:2] != back.shape[:2]:
        raise ValueError('Layer dimensions disagree')
    color = layer[:, :, :3]
    if mode in ('add', 'subtract'):
        return back + color if mode == 'add' else back - color
    if mode not in ('straight', 'premultiplied'):
        raise ValueError(f'Unknown alpha mode {mode}')
    alpha = layer[:, :, 3:] if layer.shape[2] == 4 else 1.0
    if mode == 'straight':
        color = color * alpha
    return back * (1 - alpha) + color


def frames(start, stop, edit, first_pov):
    if not 0 <= start < stop:
        raise ValueError('Empty frame range')
    if edit in ('pov', 'rotate') and not start <= first_pov < stop:
        raise ValueError('Specify an in-range --first-pov')
    if edit == 'reverse':
        return list(range(stop - 1, start - 1, -1))
    if edit == 'rotate':
        return list(range(first_pov, stop)) + list(range(start, first_pov))
    return list(range(first_pov if edit == 'pov' else start, stop))


def passes(config, number):
    layers = json.loads(config.read_text(encoding='utf-8-sig'))['layers']
    comp = None
    for entry in layers:
        p = config.parent / entry['path'].format(frame=number)
        plane = load(p)
        if comp is None:
            comp = np.zeros_like(plane[:, :, :3])
        comp = over(comp, plane, entry['mode'])
        if entry.get('show', True):
            yield comp
    if not layers or not layers[-1].get('show', True):
        raise ValueError('End on a visible pass')


def display(a):
    return np.rint(np.clip(a, 0, 1)*255).astype('uint8')


def slides(images, wipe, hold):
    if wipe < 1 or hold < 1:
        raise ValueError('Positive wipe and hold lengths required')
    prev = None
    for image in images:
        new = display(image)
        if prev is not None:
            for i in range(1, wipe+1):
                t = i / wipe
                x = round(new.shape[1] * (0.60*t + 0.40*t*t*(3-2*t)))
                view = prev.copy()
                view[:, :x] = new[:, :x]
                if i < wipe:
                    view[:, max(0,x-1):x+1] = (230, 239, 234)
                yield view
        for _ in range(hold):
            yield new
        prev = new


def audit(path, fps, expected=None):
    count = 0
    with av.open(str(path)) as src:
        stream = src.streams.video[0]
        if stream.average_rate != fps:
            raise ValueError('Unexpected frame rate')
        size = stream.codec_context.width, stream.codec_context.height
        for f in src.decode(stream):
            if f.is_corrupt or f.pts is None or f.pts * f.time_base != Fraction(count, fps):
                raise ValueError(f'Decode error or uneven timestamp at frame {count}')
            if (f.width, f.height) != size:
                raise ValueError('Frame dimensions changed')
            count += 1
    if not count or (expected is not None and count != expected):
        raise ValueError(f'Expected {expected} frames, got {count}')
    return dict(width=size[0], height=size[1], frames=count, fps=fps, seconds=count/fps)


def write_movie(images, out, fps):
    if out.exists() or out.suffix.lower() != '.mp4' or fps <= 0:
        raise ValueError('Choose an unused .mp4 path and a positive FPS')
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/'render.mp4'
        count = 0
        with av.open(str(stage), 'w', options={'movflags':'+faststart'}) as mux:
            for im in images:
                if not count:
                    h, w = im.shape[:2]
                    if w % 2 or h % 2:
                        raise ValueError('Use even dimensions for 4:2:0')
                    s = mux.add_stream('libx264', rate=fps)
                    x = s.codec_context
                    x.width, x.height, x.pix_fmt = w, h, 'yuv420p'
                    x.colorspace = x.color_trc = x.color_primaries = x.color_range = 1
                    x.options = {'crf':'12','preset':'medium'}
                if im.shape != (h,w,3):
                    raise ValueError('Frame dimensions changed')
                f = av.VideoFrame.from_ndarray(np.ascontiguousarray(im), format='bgr24')
                f = f.reformat(format='yuv420p', dst_colorspace='ITU709', dst_color_range='MPEG')
                f.pts, f.time_base = count, Fraction(1,fps)
                for packet in s.encode(f):
                    mux.mux(packet)
                count += 1
            if not count:
                raise ValueError('No frames')
            for packet in s.encode():
                mux.mux(packet)
        report = audit(stage, fps, count)
        # Both paths share a filesystem. Exclusive create keeps existing deliveries safe.
        import shutil
        with stage.open('rb') as src, out.open('xb') as dest:
            shutil.copyfileobj(src, dest)
        return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest='command', required=True)
    for kind in ('render', 'slides', 'check'):
        p = cmds.add_parser(kind)
        p.add_argument('input', type=Path)
        p.add_argument('--fps', type=int, default=24)
        if kind != 'check':
            p.add_argument('output', type=Path)
        if kind == 'render':
            p.add_argument('--start', type=int, default=0)
            p.add_argument('--stop', type=int, required=True, help='exclusive')
            p.add_argument('--edit', choices=['original','rotate','pov','reverse'], default='original')
            p.add_argument('--first-pov', type=int, default=-1)
        if kind == 'slides':
            p.add_argument('--frame', type=int, required=True)
            p.add_argument('--hold', type=int, default=12)
            p.add_argument('--wipe', type=int, default=6)
        if kind == 'check':
            p.add_argument('--frames', type=int)
    a = cli.parse_args()
    if a.command == 'check':
        return audit(a.input, a.fps, a.frames)
    if a.command == 'slides':
        images = slides(passes(a.input,a.frame), a.wipe, a.hold)
    else:
        order = frames(a.start, a.stop, a.edit, a.first_pov)
        def full(n):
            for comp in passes(a.input,n):
                pass
            return display(comp)
        images = (full(n) for n in order)
    return write_movie(images, a.output, a.fps)


if __name__ == '__main__':
    print(json.dumps(main()))
