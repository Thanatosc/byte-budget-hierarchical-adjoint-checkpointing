"""Native Windows support for the Devito CPU experiment."""

import ctypes
import os
from pathlib import Path
import re
import shutil
import subprocess


def configure_windows():
    from devito.arch import compiler
    from devito.data.allocators import MemoryAllocator, register_allocator

    gcc = shutil.which("gcc")
    if not gcc:
        raise RuntimeError("Put the MSYS2 UCRT gcc and libgomp on PATH")
    dll_directory = os.add_dll_directory(str(Path(gcc).parent))
    cache = Path(__file__).resolve().with_name(".devito_jit")

    def make_tempdir(prefix):
        directory = cache / prefix
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    # On Windows, preserve the drive and directory separators in codepy's arguments.
    def cmdline(self, files, object=False):
        return super(compiler.Compiler, self)._cmdline(files, object=object)

    def get_dependencies(self, source_files):
        # GCC's Makefile output wraps lines and contains Windows drive letters.
        args = [self.cc, "-MM", "-MT", "devito_jit.o", *self.cflags,
                *(f"-D{d}" for d in self.defines), *(f"-U{u}" for u in self.undefines),
                *(f"-I{p}" for p in self.include_dirs), *source_files]
        result = subprocess.check_output(args, text=True).replace("\\\n", " ")
        return {part.replace("\\ ", " ") for part in
                re.findall(r"(?:\\ |[^\s])+", result.split(":", 1)[1])}

    compiler.make_tempdir = make_tempdir
    compiler.Compiler._cmdline = cmdline
    compiler.Compiler.get_dependencies = get_dependencies

    class WindowsAllocator(MemoryAllocator):
        lib = ctypes.CDLL("ucrtbase")
        lib._aligned_malloc.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
        lib._aligned_malloc.restype = ctypes.c_void_p
        lib._aligned_free.argtypes = [ctypes.c_void_p]
        lib._aligned_free.restype = None

        def _alloc_C_libcall(self, size, ctype):
            address = self.lib._aligned_malloc(size * ctypes.sizeof(ctype), 4096)
            if address is None:
                return None, ()
            pointer = ctypes.c_void_p(address)
            return pointer, (pointer,)

        def free(self, pointer):
            self.lib._aligned_free(pointer)

    register_allocator("default", WindowsAllocator())
    return dll_directory
