"""Probe-only instrumentation and version-safe one-slot decoded cache."""
from common import OUT, ROOT
from time import perf_counter
from itertools import pairwise
import ctypes
import psutil
import numpy as np
import devito
from devito_windows import configure_windows

devito.configuration['log-level'] = 'ERROR'
DLL_DIRECTORY = configure_windows()
from devito_checkpoint import (CheckpointRun, WaveOperators, RuntimeCosts, load_model,
                               replay_with_tail, telemetry, relative_error, validate,
                               revolve_schedule, select_anchors, CALIBRATION_SHOT,
                               TEST_SHOTS, GRADIENT_TARGET)

class InstrumentedRun(CheckpointRun):
    def __init__(self, *args, **kwargs):
        self.forward_compute = 0.0
        self.cache_hits = self.cache_misses = self.cache_invalidations = self.read_actions = 0
        super().__init__(*args, **kwargs)

    def advance(self, first, end):
        forward = self.loss is None
        tick = perf_counter()
        super().advance(first, end)
        if forward:
            self.forward_compute += perf_counter()-tick

    def finish(self, peak, **extra):
        row = super().finish(peak, **extra)
        row.update(forward_compute_seconds=self.forward_compute,
                   stencil_seconds=self.forward_compute+self.replay_seconds+self.adjoint_seconds,
                   cache_hits=self.cache_hits, cache_misses=self.cache_misses,
                   cache_invalidations=self.cache_invalidations, read_actions=self.read_actions)
        return row

    def hrevolve_cached(self, plan):
        actions, writes, final_reads = plan
        position = peak = live_bytes = 0
        stored, versions = {}, {}
        cached_key = cached_pair = None
        now_reverse = self.wave.steps
        for i, action in enumerate(actions):
            kind, idx = action.type, action.index
            if kind in ('Forward','Forwards'):
                low,high = (idx,idx) if kind=='Forward' else idx
                assert position == low*self.stride
                end=min((high+1)*self.stride,self.wave.steps)
                self.advance(position,end);position=end
            elif kind=='Write':
                assert position==idx[1]*self.stride
                if i in writes:
                    if cached_key is not None and cached_key[0]==position:
                        cached_key=cached_pair=None;self.cache_invalidations+=1
                    code=self.encode(position)
                    live_bytes += len(code)-len(stored.get(position,b''))
                    if live_bytes>self.budget:
                        return dict(completed=False,needed_checkpoint_bytes=live_bytes,
                                    seconds_before_overflow=perf_counter()-self.start,
                                    peak_checkpoint_bytes=peak,cache_hits=self.cache_hits)
                    stored[position]=code
                    versions[position]=versions.get(position,0)+1
                    del code
                    peak=max(peak,live_bytes)
            elif kind=='Read':
                position=idx[1]*self.stride
                assert self.loss is not None
                self.read_actions+=1
                if position:
                    key=(position,versions[position])
                    if key==cached_key:
                        self.cache_hits+=1
                    else:
                        # Release the prior decoded slot before allocating its replacement.
                        cached_key=cached_pair=None
                        cached_pair=self.decode(stored[position]);cached_key=key
                        self.cache_misses+=1
                    self.restore(position,cached_pair)
                else:
                    self.restore(0,None)
                if i in final_reads:
                    live_bytes-=len(stored.pop(position))
                    if cached_key is not None and cached_key[0]==position:
                        cached_key=cached_pair=None;self.cache_invalidations+=1
            elif kind=='Discard':
                pos=idx[1]*self.stride
                live_bytes-=len(stored.pop(pos,b''))
                if cached_key is not None and cached_key[0]==pos:
                    cached_key=cached_pair=None;self.cache_invalidations+=1
            elif kind=='Backward':
                assert position==idx*self.stride
                end=min(position+self.stride,self.wave.steps)
                assert end==now_reverse
                if self.loss is None:
                    assert end==self.wave.steps
                    self.advance(position,end);self.begin_reverse()
                else:self.advance(position,end-1)
                self.reverse(position,end);now_reverse=position
            else:raise ValueError(kind)
        cached_key=cached_pair=None
        assert now_reverse==0
        return self.finish(peak)

def memory():
    info=psutil.Process().memory_info()
    return dict(peak_rss_bytes=info.peak_wset,peak_commit_bytes=info.peak_pagefile,
                available_memory_bytes=psutil.virtual_memory().available)

def thread_affinities():
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.OpenThread.argtypes=[ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong]
    k.OpenThread.restype=ctypes.c_void_p
    k.CloseHandle.argtypes=[ctypes.c_void_p]
    class Group(ctypes.Structure):
        _fields_=[('mask',ctypes.c_size_t),('group',ctypes.c_ushort),('reserved',ctypes.c_ushort*3)]
    k.GetThreadGroupAffinity.argtypes=[ctypes.c_void_p,ctypes.POINTER(Group)]
    result=[]
    for t in psutil.Process().threads():
        handle=k.OpenThread(0x40,False,t.id)
        if handle:
            group=Group()
            if k.GetThreadGroupAffinity(handle,ctypes.byref(group)):
                result.append(dict(tid=t.id,user_time=t.user_time,
                                   logical_ids=[group.group*64+i for i in range(64) if group.mask&(1<<i)]))
            k.CloseHandle(handle)
    return result
