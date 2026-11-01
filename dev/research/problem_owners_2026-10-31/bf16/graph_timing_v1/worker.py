# SPDX-License-Identifier: Apache-2.0
"""Future H200-only worker. Local source tests NEVER call real(). No JIT/build path."""
import argparse
import ctypes
import os
from pathlib import Path
import sys
import time
from core import BASE, ROOT, contract, join, mode, module, need, sha, verify, write


def mapped(path, pointer=None):
    path = path.resolve()
    st = path.stat()
    rows = []
    for line in Path('/proc/self/maps').read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) != 6 or parts[5] != str(path):
            continue
        lo, hi = [int(x, 16) for x in parts[0].split('-')]
        dev = ':'.join(f'{v:02x}' for v in (os.major(st.st_dev), os.minor(st.st_dev)))
        need(parts[3] == dev and int(parts[4]) == st.st_ino, 'mapped_inode_device')
        rows.append({'lo': lo, 'hi': hi, 'permissions': parts[1], 'inode': st.st_ino, 'path': str(path)})
    need(rows and any('x' in r['permissions'] for r in rows), 'native_not_mapped_executable')
    if pointer is not None:
        need(any(r['lo'] <= pointer < r['hi'] and 'x' in r['permissions'] for r in rows), 'kernel_host_pointer_mapping')
    return rows


def tensor_sha(t):
    # BF16 bit bytes; no numpy. Bounded (16 MiB largest), setup/check only.
    cpu = t.detach().contiguous().view(__import__('torch').uint8).cpu()
    return __import__('hashlib').sha256(ctypes.string_at(cpu.data_ptr(),cpu.numel())).hexdigest()


def l2_size():
    # CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE=38; actual driver measurement, not SKU guess.
    driver = ctypes.CDLL('libcuda.so.1')
    value, device = ctypes.c_int(), ctypes.c_int()
    need(driver.cuDeviceGet(ctypes.byref(device), 0) == 0, 'L2_driver_device')
    need(driver.cuDeviceGetAttribute(ctypes.byref(value), 38, device) == 0, 'L2_driver_query')
    need(0 < value.value <= 512*1024*1024, 'L2_bounds')
    return value.value


def setup(torch, native, c, arm, w, data):
    if c['packet'] == 'I1':
        prep = BASE/'prepared_v2'
        plan = module('plan', prep/'plan.py')
        backend = module('graph_i1_backend', prep/'torch_backend.py').TorchBackend(torch, native, 'cuda:0')
        state = plan.prepare_o(backend, w, {'A': 'A0', 'AA': 'AA0', 'B': 'B0'}[arm])
        path = plan.require_primary(data, state)
        desc = dict(state.descriptors[mode(arm), c['m']])
        need(desc['binary_version'] >= 90, 'binary_arch')
        pointer = desc['kernel_pointer']
        binding = {'kernel_descriptor': desc, 'weight_pointer': state.weight.data_ptr(),
                   'x_pointer': data['x'].data_ptr(), 'output_pointer': state.outputs[c['m']].data_ptr()}
        path = dict(path, geometry={k: list(v) if isinstance(v, tuple) else v for k,v in path['geometry'].items()})
        payload, tables, layout = tensor_sha(state.weight), [], plan.LAYOUT
        allocation = {'payload': state.weight.numel()*2, 'sidecar': 0}
        requested = {'weight_bytes': 8192*1024*2, 'x_bytes': c['m']*1024*2,
                     'output_bytes': c['m']*8192*2, 'basis': 'logical source operands, not HBM counters/cache transactions'}
        launch = lambda: plan.kernel_fn(data, state)
    else:
        prep = BASE/'i2_compact_source_v1'
        for name in ('pinned', 'sidecar', 'emit'):
            module(name, prep/(name+'.py'))
        plan = module('graph_i2_adapter', prep/'adapter.py')
        state = plan.prepare(torch, native, w, 'compact' if mode(arm) else 'fixed')
        path = dict(plan.require_primary(state), mode=state.mode, m=8, symbol=c['symbols'][str(mode(arm))])
        pointer = None  # ABI has no function-pointer inspect; exact mapping + mode + trace gates instead.
        binding = {'context': list(state.context), 'pointers': list(state.pointers), 'x_pointer': data['x'].data_ptr(),
                   'native_query2': native.launch(state.mode, state.wp.data_ptr(), data['x'].data_ptr(),
                    state.output.data_ptr(), state.esc.data_ptr(), state.words, state.t01, state.u01,
                    torch.cuda.current_stream().cuda_stream, state.context[2], 2)}
        need(binding['native_query2'] > 0, 'native_attributes')
        payload, tables = tensor_sha(state.wp), [state.t01, state.u01]
        layout = {'format': 1, 'geometry': [1,1,8,2,1], 'precision': 'lossless BF16 C12+escapes',
                  'generated_cuda_sha256': c['source_sha256']}
        allocation = {'payload': state.wp.numel()*state.wp.element_size(), 'sidecar': state.esc.numel()*4}
        # Counts source escape requests from metadata, separately from storage capacity.
        esc = [v & 0xffffffff for v in state.esc.cpu().tolist()]
        if mode(arm):
            entries = esc[4096]
            requests = (2*4096 + entries)*4
        else:
            entries = sum(v != 0xffffffff for v in esc)
            requests = 4096*32*4
        binding['sidecar_sha256'] = tensor_sha(state.esc)
        binding['escape_entries'] = entries
        requested = {'packed_payload_bytes': allocation['payload'], 'escape_source_request_bytes': requests,
                     'x_bytes': 8*1024*2, 'output_bytes': 8*8192*2,
                     'basis': 'logical per-group source requests; repeated X loads and physical HBM traffic NOT measured'}
        launch = lambda: plan.kernel_fn(data, state)
    return launch, path, pointer, binding, payload, tables, layout, allocation, requested


def real(a, c):
    import torch
    need(torch.cuda.is_available(), 'CUDA_unavailable')
    torch.cuda.set_device(0)
    need(torch.cuda.get_device_capability() == (9,0) and 'H200' in torch.cuda.get_device_name(), 'H200_required')
    need(sha(a.binary) == c['binary_sha256'] and a.binary.name == c['module']+'.so', 'exact_binary')
    native = module(c['module'], a.binary.resolve())
    stamp = getattr(native, c['stamp_function'])()
    need(stamp == c['source_sha256'], 'source_stamp')
    before = mapped(a.binary)
    module('checks', ROOT/'checks.py')
    ref = module('graph_reference', ROOT/'reference.py')
    wgen = torch.Generator(device='cuda:0').manual_seed(c['weight_seed'])
    w = (torch.randn((8192,1024), generator=wgen, device='cuda:0')/32).to(torch.bfloat16)
    # Identical fresh X for every matching block/arm, independent W and X RNGs.
    seed = c['x_seed_base'] + (100 if a.stage == 'profile' else max(a.block, 0))
    data = ref.generate_input(c['m'], 'o', seed=seed)
    xsha, wsha = tensor_sha(data['x']), tensor_sha(w)
    saved_x = data['x'].clone()
    launch, path, pointer, binding, payload, tables, layout, allocation, requested = setup(torch,native,c,a.arm,w,data)
    from core import validate_path
    validate_path(c, a.arm, path)
    before = mapped(a.binary, pointer)
    print('[path] '+__import__('json').dumps(path, sort_keys=True), flush=True)
    checks = []

    def check(out, phase):
        torch.cuda.synchronize()
        ok, message = ref.check_implementation(data, out, {'o': w})
        checks.append({'phase': phase, 'ok': bool(ok), 'checker': message})
        need(ok, 'checker:'+phase+':'+message)

    check(launch(), 'eager')
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch(); launch()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = launch()
    out.fill_(float('nan')); graph.replay(); check(out, 'poisoned_graph')
    data['x'].zero_(); data['x'][0,15] = 8
    out.fill_(float('nan')); graph.replay(); check(out, 'changed_graph')
    data['x'].copy_(saved_x)
    l2 = l2_size()
    flush_bytes = max(2*l2 + 1024*1024, c['min_flush_bytes'])
    flush = torch.zeros(flush_bytes, dtype=torch.uint8, device='cuda:0')
    torch.cuda.synchronize()
    count = 1 if a.stage == 'warm' else c['replays']
    gross = []
    window_start = time.time_ns()
    if a.stage == 'profile':
        torch.cuda.cudart().cudaProfilerStart()
    # Single stream: flush is queued BEFORE the start event, completely outside
    # the gross graph interval. Each graph contains the entire selected op only.
    for base in range(0, count, c['chunk']):
        size = min(c['chunk'], count-base)
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(size)] if a.stage == 'clean' else []
        for i in range(size):
            flush.add_(1)
            if events: events[i][0].record()
            graph.replay()
            if events: events[i][1].record()
        torch.cuda.synchronize()
        if events: gross.extend(s.elapsed_time(e)*1000 for s,e in events)
    if a.stage == 'profile':
        torch.cuda.cudart().cudaProfilerStop()
    window_end = time.time_ns()
    check(out, 'final_graph')
    need(tensor_sha(data['x']) == xsha, 'input_changed_during_replay')
    need(sha(a.binary) == c['binary_sha256'], 'binary_changed')
    after = mapped(a.binary, pointer)
    verify(c['packet'], a.seal_md5)
    result = {'evidence': 'MEASURED_H200', 'verdict': a.stage.upper()+'_PASS', 'packet': c['packet'],
              'stage': a.stage, 'block': a.block, 'arm': a.arm, 'pid': os.getpid(),
              'native_path': str(a.binary.resolve()), 'native_sha256': c['binary_sha256'],
              'mapping_before': before, 'mapping_after': after, 'path': path, 'bindings': binding,
              'w_sha256': wsha, 'x_sha256': xsha, 'payload_sha256': payload, 'tables': tables, 'layout': layout,
              'checks': checks, 'l2_bytes': l2, 'flush_bytes': flush_bytes, 'sample_count': count,
              'gross_graph_us': gross, 'busy_window_epoch_ns': [window_start, window_end],
              'source_requested_bytes': requested, 'allocation_capacity_bytes': allocation,
              'observed_hbm_bytes': None, 'torch_version': torch.__version__, 'cuda_version': torch.version.cuda,
              'binary_scope': 'on-disk bytes + actual mapped inode + source/mode/path; driver-loaded SASS not authenticated'}
    join(c, (a.stage,a.block,a.arm), result, 0)
    write(a.receipt, result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--packet', required=True, choices=('I1','I2'))
    p.add_argument('--stage', required=True, choices=('warm','clean','profile'))
    p.add_argument('--arm', required=True, choices=('A','B','AA'))
    p.add_argument('--block', required=True, type=int)
    p.add_argument('--binary', required=True, type=Path)
    p.add_argument('--receipt', required=True, type=Path)
    p.add_argument('--seal-md5', required=True)
    a = p.parse_args()
    try:
        verify(a.packet, a.seal_md5)
        real(a, contract(a.packet))
        return 0
    except Exception as exc:
        if not a.receipt.exists():
            write(a.receipt, {'verdict': 'INVALID', 'error_type': type(exc).__name__, 'error': str(exc)[:1000]})
        return 3


if __name__ == '__main__':
    raise SystemExit(main())
