"""Best-effort local memory observations and bounded audio-buffer planning."""
import os
from pathlib import Path

MIB = 1024**2


class ResourceLimit(RuntimeError):
    pass


def available_ram():
    try:
        if os.name == 'nt':
            import ctypes
            class Status(ctypes.Structure):
                _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in ('total','available','page_total','page_available',
                        'virtual_total','virtual_available','extended')]
            status = Status()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.available)
            return None
        values = dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
        available = int(values['MemAvailable'].split()[0])*1024
        # Container limits can be much smaller than the host's available RAM.
        limit_path, current_path = Path('/sys/fs/cgroup/memory.max'), Path('/sys/fs/cgroup/memory.current')
        if limit_path.exists() and current_path.exists():
            limit = limit_path.read_text().strip()
            if limit != 'max':
                available = min(available, max(0, int(limit)-int(current_path.read_text())))
        return available
    except (OSError, ValueError, KeyError):
        return None


def process_peak_ram():
    try:
        if os.name == 'nt':
            import ctypes
            class Counters(ctypes.Structure):
                _fields_ = [('size',ctypes.c_ulong),('faults',ctypes.c_ulong)] + [
                    (name,ctypes.c_size_t) for name in ('peak_working','working','peak_paged','paged',
                        'peak_nonpaged','nonpaged','pagefile','peak_pagefile')]
            counters = Counters()
            counters.size = ctypes.sizeof(counters)
            kernel = ctypes.windll.kernel32
            kernel.GetCurrentProcess.restype = ctypes.c_void_p
            query = ctypes.windll.psapi.GetProcessMemoryInfo
            query.argtypes = [ctypes.c_void_p,ctypes.c_void_p,ctypes.c_ulong]
            if query(kernel.GetCurrentProcess(),ctypes.byref(counters),counters.size):
                return int(counters.peak_working)
            return None
        import resource
        import sys
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    except (ImportError,OSError,ValueError,AttributeError):
        return None


def snapshot(torch=None):
    peak = process_peak_ram()
    gpu = None
    if torch is not None:
        try:
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                gpu = {'free_bytes':int(free), 'total_bytes':int(total),
                       'peak_allocated_bytes':int(torch.cuda.max_memory_allocated())}
        except (AttributeError, RuntimeError, TypeError):
            pass
    return {'available_ram_bytes':available_ram(), 'peak_process_ram_bytes':peak, 'gpu':gpu}


def plan(duration, options, observations=None, disk_free=None):
    safe = options.get('memory_safe', True)
    effective_chunk = options.get('chunk_seconds', 0)
    if safe and not effective_chunk and duration > 120:
        effective_chunk = 60
    from server.options import needs_stems
    needs = needs_stems(options)
    count = (7 if options.get('refine_other') else 4) if needs else 0
    seconds_in_ram = min(duration, 74) if safe else duration
    # Lower bound for audio tensors only; excludes model weights and activations.
    buffers = round(seconds_in_ram*44100*2*4*(8 if options.get('refine_other') else 6)) if needs else 0
    working = round(min(duration, effective_chunk+10 if effective_chunk else duration)*44100*2*4)
    output = round(duration*44100*2*4*count)
    available = (observations or snapshot()).get('available_ram_bytes')
    warnings = ['必要RAMは音声バッファの概算下限です。モデル・推論中の使用量は別に必要です。']
    if available is not None and buffers > available*.8:
        warnings.append('音声バッファに対して空きRAMが少ないため、区間を短くしてください。')
    if disk_free is not None and output+working > disk_free:
        warnings.append('分離音声と作業ファイルの推定容量が空き容量を超えています。')
    return {'memory_safe':safe, 'duration':duration, 'requested_chunk_seconds':options.get('chunk_seconds',0),
            'effective_chunk_seconds':effective_chunk, 'separation_window_seconds':60 if safe else 0,
            'audio_buffer_lower_bound_bytes':buffers, 'output_audio_bytes':output,
            'working_audio_bytes':working, 'cache_copy_estimate_bytes':output if options.get('use_cache',True) else 0,
            'available_ram_bytes':available, 'disk_free_bytes':disk_free, 'warnings':warnings}


def ensure(plan):
    available = plan['available_ram_bytes']
    if available is not None and plan['audio_buffer_lower_bound_bytes'] > available*.8:
        raise ResourceLimit('音声バッファを確保する空きRAMが足りません。メモリ節約を有効にするか解析区間を短くしてください。')
    free = plan['disk_free_bytes']
    if free is not None and plan['working_audio_bytes'] > free:
        raise ResourceLimit('作業用の空き容量が足りません。保存先の容量を確保してください。')


def is_oom(error):
    text = str(error).lower()
    return isinstance(error, MemoryError) or getattr(error, 'winerror', None) == 1455 or type(error).__name__ == 'OutOfMemoryError' or any(
        marker in text for marker in ('cuda out of memory','hip out of memory','cuda error: out of memory',
                                      'defaultcpuallocator: not enough memory', 'os error 1455'))


def write_recovery(directory, data):
    import json
    path = Path(directory)/'recovery.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False),encoding='utf-8')
    temporary.replace(path)
