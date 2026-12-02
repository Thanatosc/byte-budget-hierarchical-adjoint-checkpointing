"""Isolated runtime and read-only input access for the local reproduction runs."""
from pathlib import Path
import os
import sys
import json
import hashlib
import ctypes
import subprocess
import uuid
from datetime import datetime, timezone

OUT = Path(__file__).resolve().parent
ROOT = OUT
for directory in ("data", "results", "logs", "references", "cache", "tmp"):
    (OUT / directory).mkdir(exist_ok=True)
sys.dont_write_bytecode = True
for name in ('TEMP', 'TMP', 'TMPDIR'):
    os.environ[name] = str(OUT / 'tmp')
os.environ.update(PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                  NUMBA_NUM_THREADS='1', NUMBA_CACHE_DIR=str(OUT / 'cache'),
                  OMP_DYNAMIC='FALSE')
sys.path[:0] = [str(OUT / 'src'), str(OUT / 'vendor')]
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def save(path, value):
    path = OUT / path
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')

def append(path, value):
    with (OUT / path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')

def environment():
    import psutil
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    n = ctypes.c_ulong(0)
    k.GetLogicalProcessorInformationEx(0, None, ctypes.byref(n))
    buffer = ctypes.create_string_buffer(n.value)
    if not k.GetLogicalProcessorInformationEx(0, buffer, ctypes.byref(n)):
        raise ctypes.WinError(ctypes.get_last_error())
    data, offset, cores = buffer.raw, 0, []
    while offset < len(data):
        rel = int.from_bytes(data[offset:offset+4], 'little')
        size = int.from_bytes(data[offset+4:offset+8], 'little')
        if rel == 0:
            ids = []
            for g in range(int.from_bytes(data[offset+30:offset+32], 'little')):
                start = offset + 32 + 16*g
                mask = int.from_bytes(data[start:start+8], 'little')
                group = int.from_bytes(data[start+8:start+10], 'little')
                ids.extend(group*64+i for i in range(64) if mask & (1 << i))
            cores.append(dict(efficiency_class=data[offset+9], logical_ids=ids))
        offset += size
    fastest = max(c['efficiency_class'] for c in cores)
    selected = [c['logical_ids'][0] for c in cores if c['efficiency_class'] == fastest]
    class Power(ctypes.Structure):
        _fields_ = [('ac', ctypes.c_byte), ('flag', ctypes.c_byte),
                    ('percent', ctypes.c_byte), ('status', ctypes.c_byte),
                    ('life', ctypes.c_ulong), ('full', ctypes.c_ulong)]
    power = Power()
    k.GetSystemPowerStatus(ctypes.byref(power))
    overlay = (ctypes.c_ubyte*16)()
    overlay_api = ctypes.WinDLL('powrprof').PowerGetEffectiveOverlayScheme
    overlay_api.argtypes = [ctypes.POINTER(ctypes.c_ubyte*16)]
    overlay_api.restype = ctypes.c_ulong
    overlay_rc = overlay_api(ctypes.byref(overlay))
    overlay_guid = str(uuid.UUID(bytes_le=bytes(overlay))) if overlay_rc == 0 else None
    return dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), python=sys.version,
                cores=cores, pcore_logical_ids=selected, ac_connected=power.ac == 1,
                power_scheme=subprocess.check_output(['powercfg', '/getactivescheme'],
                                                       text=True).strip(),
                effective_overlay_guid=overlay_guid,
                best_performance_overlay=overlay_guid=='ded574b5-45a0-4f42-8737-46345c09c238',
                available_memory_bytes=psutil.virtual_memory().available,
                total_memory_bytes=psutil.virtual_memory().total)

def bind(threads):
    import psutil
    env = environment()
    ids = env['pcore_logical_ids'][:threads]
    if len(ids) != threads or threads > 8:
        raise ValueError('Requested physical P-cores unavailable')
    psutil.Process().cpu_affinity(ids)
    os.environ.update(OMP_NUM_THREADS=str(threads), OMP_PROC_BIND='close', OMP_PLACES='cores')
    return dict(logical_ids=ids, physical_pcores=threads,
                confirmed_affinity=psutil.Process().cpu_affinity(), **env)

if __name__ == '__main__':
    env = environment()
    save('ENVIRONMENT.json', env)
    print(json.dumps(env, ensure_ascii=False))
