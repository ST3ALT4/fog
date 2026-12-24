"""Training throughput of each device alone and running together.

Each device gets its own process: loading torchvulkan breaks CUDA's backward
pass in the same process, so only Vulkan workers may import it.
Data is synthetic and already on the device, so data loading is not measured.

    uv run bench/devices.py [--seconds 3] [--rounds 3] [--models cnn gpt]
"""
import argparse, json, subprocess, time
import torch.multiprocessing as mp

CPU_THREADS = 6


def build(name):
    import torch
    from torch import nn
    import torch.nn.functional as F

    class Block(nn.Module):
        def __init__(s, i, o, st):
            super().__init__()
            s.c1 = nn.Conv2d(i, o, 3, st, 1, bias=False); s.b1 = nn.BatchNorm2d(o)
            s.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); s.b2 = nn.BatchNorm2d(o)
            s.d = (nn.Sequential(nn.Conv2d(i, o, 1, st, bias=False), nn.BatchNorm2d(o))
                   if st > 1 or i != o else nn.Identity())
        def forward(s, x):
            return F.relu(s.b2(s.c2(F.relu(s.b1(s.c1(x))))) + s.d(x))

    class GPT(nn.Module):
        def __init__(s, V=8192, D=384, L=6, H=6, T=256):
            super().__init__()
            s.H = H
            s.e = nn.Embedding(V, D); s.p = nn.Parameter(torch.randn(T, D) * .02)
            s.l = nn.ModuleList(nn.ModuleDict(dict(
                n1=nn.LayerNorm(D), q=nn.Linear(D, 3 * D), o=nn.Linear(D, D),
                n2=nn.LayerNorm(D), a=nn.Linear(D, 4 * D), b=nn.Linear(4 * D, D))) for _ in range(L))
            s.n = nn.LayerNorm(D); s.h = nn.Linear(D, V)
        def forward(s, x):
            B, T = x.shape
            x = s.e(x) + s.p
            for m in s.l:
                q, k, v = m['q'](m['n1'](x)).view(B, T, 3, s.H, -1).permute(2, 0, 3, 1, 4).unbind(0)
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                x = x + m['o'](y.transpose(1, 2).reshape(B, T, -1))
                x = x + m['b'](F.gelu(m['a'](m['n2'](x))))
            return s.h(s.n(x))

    torch.manual_seed(0)
    if name == 'cnn':  # ResNet-18 on 128x128 images
        layers, i = [nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(3, 2, 1)], 64
        for o, st in [(64, 1), (64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (512, 2), (512, 1)]:
            layers.append(Block(i, o, st)); i = o
        model = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 100))
        def batch(n):
            g = torch.Generator().manual_seed(1)
            return torch.randn(n, 3, 128, 128, generator=g), torch.randint(100, (n,), generator=g)
    else:
        model = GPT()
        def batch(n):
            g = torch.Generator().manual_seed(1)
            return torch.randint(8192, (n, 256), generator=g), torch.randint(8192, (n, 256), generator=g)
    loss = lambda out, y: F.cross_entropy(out.float().flatten(0, -2), y.flatten())
    return model, batch, loss


def worker(dev, conn):
    import torch
    kind = dev.split(':')[0]
    label = dev
    if kind == 'vulkan':
        import torchvulkan as tv
        sync = lambda: tv.synchronize(dev)
        label += ' ' + tv.get_device_name(int(dev.split(':')[1]))
    elif kind == 'cuda':
        sync = torch.cuda.synchronize
        label += ' ' + torch.cuda.get_device_name(0)
    else:
        torch.set_num_threads(CPU_THREADS)
        sync = lambda: None
    conn.send(label)
    st = {}

    def step(x, y, amp=True):
        with torch.autocast(kind, dtype=torch.float16, enabled=amp and kind != 'cpu'):
            out = st['model'](x)
        l = st['loss'](out, y)
        l.backward()
        return l

    def train(x, y):
        step(x, y); st['opt'].step(); st['opt'].zero_grad()

    def run(cmd, *a):
        if cmd == 'load':
            st.clear()
            model, batch, loss = build(a[0])
            st.update(model=model.to(dev), batch=batch, loss=loss)
            st['opt'] = torch.optim.SGD(st['model'].parameters(), lr=1e-4, momentum=.9)
            return sum(p.numel() for p in st['model'].parameters())
        if cmd == 'grads':
            x, y = (t.to(dev) for t in st['batch'](4))
            step(x, y, amp=False)
            g = torch.cat([p.grad.float().cpu().flatten() for p in st['model'].parameters()])
            st['opt'].zero_grad()
            return g.numpy()
        if cmd == 'warm':  # run until step time settles (torchvulkan tunes kernels at first use)
            x, y = (t.to(dev) for t in st['batch'](a[0]))
            t0, hist = time.perf_counter(), []
            while time.perf_counter() - t0 < 20:
                t = time.perf_counter(); train(x, y); sync(); hist.append(time.perf_counter() - t)
                if len(hist) >= 8 and max(hist[-5:]) < 1.15 * min(hist): break
            return time.perf_counter() - t0
        if cmd == 'run':
            bs, start, secs = a
            x, y = (t.to(dev) for t in st['batch'](bs))
            train(x, y); sync()
            while time.time() < start: time.sleep(.0005)
            t0, n = time.perf_counter(), 0
            while time.perf_counter() - t0 < secs:
                train(x, y); sync(); n += bs
            return n / (time.perf_counter() - t0)
        if cmd == 'xfer':  # one gradient out, one averaged gradient back in (fp32), median of 10
            n = sum(p.numel() for p in st['model'].parameters())
            f = torch.zeros(n, device=dev); host = torch.empty(n)
            if kind == 'cuda': host = host.pin_memory()
            ts = []
            for _ in range(10):
                sync(); t = time.perf_counter()
                host.copy_(f); f.copy_(host); sync(); ts.append(time.perf_counter() - t)
            return sorted(ts)[5]

    while (m := conn.recv()) is not None:
        try: conn.send(('ok', run(*m)))
        except Exception as e: conn.send(('err', f'{type(e).__name__}: {str(e)[:300]}'))


def gpu_state():
    q = 'clocks.sm,power.draw,temperature.gpu,pstate,clocks_event_reasons.active'
    try: return subprocess.run(['nvidia-smi', f'--query-gpu={q}', '--format=csv,noheader'], capture_output=True, text=True, timeout=3).stdout.strip()
    except Exception: return ''


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seconds', type=float, default=3)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--models', nargs='+', default=['cnn', 'gpt'])
    p.add_argument('--main', default='cuda:0')
    p.add_argument('--igpu', default='vulkan:1')
    p.add_argument('--alt', default='vulkan:0', help='main GPU through Vulkan, measured alone')
    a = p.parse_args()
    ctx = mp.get_context('spawn')
    W = {}
    for d in [a.main, a.igpu, 'cpu', a.alt]:
        c, k = ctx.Pipe()
        ctx.Process(target=worker, args=(d, k), daemon=True).start()
        W[d] = c; print(c.recv(), flush=True)

    def ask(d, *m):
        W[d].send(m); s, r = W[d].recv()
        if s == 'err': raise RuntimeError(f'{d} {m[0]}: {r}')
        return r

    def together(devs, bs):
        start = time.time() + 1
        for d in devs: W[d].send(('run', bs[d], start, a.seconds))
        time.sleep(1 + a.seconds / 2)
        gpu = gpu_state()
        out = {}
        for d in devs:
            s, r = W[d].recv()
            if s == 'err': raise RuntimeError(f'{d}: {r}')
            out[d] = r
        return out, gpu

    res = {}
    sizes = {'cnn': {a.main: 64, a.alt: 64, a.igpu: 32, 'cpu': 8}, 'gpt': {a.main: 16, a.alt: 16, a.igpu: 4, 'cpu': 2}}
    combos = [(a.main,), (a.main, a.igpu), (a.main, 'cpu'), (a.main, a.igpu, 'cpu'), (a.alt, a.igpu), (a.igpu,), ('cpu',)]
    for name in a.models:
        bs = sizes[name]; r = res[name] = {'devices': {}, 'rounds': []}
        print(f'\n== {name}', flush=True)
        ref = None
        for d in ['cpu', a.main, a.igpu, a.alt]:
            r['params'] = ask(d, 'load', name)
            g = ask(d, 'grads')
            if ref is None: ref = g
            err = float(((g - ref) ** 2).sum() ** .5 / (ref ** 2).sum() ** .5)
            w = ask(d, 'warm', bs[d]); x = ask(d, 'xfer') * 1e3
            r['devices'][d] = dict(grad_rel_err=err, warm_s=w, xfer_ms=x)
            print(f'{d:9} grad rel err {err:.1e}  warmup {w:5.1f}s  grad round trip {x:5.1f} ms', flush=True)
        # Laptop clocks drift, so every round measures every combination and
        # speedups are taken against the baseline of the same round.
        for k in range(a.rounds):
            row = {}
            for c in (combos if k % 2 == 0 else combos[::-1]):
                o, gpu = together(c, bs)
                row['+'.join(c)] = o
                print(f"{k} {'+'.join(c):23}" + '  '.join(f'{d} {v:.1f}' for d, v in o.items()) + f'   [{gpu}]', flush=True)
            r['rounds'].append(row)
        med = lambda v: sorted(v)[len(v) // 2]
        print('total throughput vs main alone, median (min-max):')
        for c in combos:
            key = '+'.join(c)
            v = [sum(w[key].values()) / w[a.main][a.main] for w in r['rounds']]
            r.setdefault('speedup', {})[key] = v
            print(f'  {key:23} {med(v):.2f}x ({min(v):.2f}-{max(v):.2f})', flush=True)
    for c in W.values(): c.send(None)
    for name in res: json.dump(res[name], open(f'bench/devices-{name}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
