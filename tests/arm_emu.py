"""Run a static 64-bit ARM Linux program (built against musl) under the
Unicorn processor emulator, with just enough of Linux behind it: a stack, a
heap, and a dozen system calls. One thread, no files.

This is how tests/test_neon_emulated.py runs the core's NEON kernels on an
x86 machine. Unicorn is QEMU's instruction emulation; it is not an Apple or
any other real processor, and says nothing about speed.

    python arm_emu.py program [args...]        (ARMRUN_ENV="A=1;B=2" for its environment)
"""
import struct, sys, os, time
from unicorn import *
from unicorn.arm64_const import *

def run(path, argv, env=(), max_insn=0, quiet=False):
    data = open(path, 'rb').read()
    assert data[:4] == b'\x7fELF' and data[4] == 2
    (e_type, e_mach, _, e_entry, e_phoff, _, _, _, e_phentsize, e_phnum) = struct.unpack_from('<HHIQQQIHHH', data, 16)
    assert e_mach == 183
    uc = Uc(UC_ARCH_ARM64, UC_MODE_ARM)
    try:
        uc.ctl_set_cpu_model(UC_CPU_ARM64_MAX)
    except Exception as e:
        print('cpu model:', e, file=sys.stderr)
    PG = 0x1000
    brk = 0
    phdr_addr = 0
    for i in range(e_phnum):
        (p_type, p_flags, p_off, p_va, _, p_fsz, p_msz, _) = struct.unpack_from('<IIQQQQQQ', data, e_phoff + i * e_phentsize)
        if p_type != 1: continue
        lo = p_va & ~(PG - 1); hi = (p_va + p_msz + PG - 1) & ~(PG - 1)
        for pg in range(lo, hi, PG):          # a page two segments share is mapped once
            try: uc.mem_map(pg, PG)
            except UcError: pass
        uc.mem_write(p_va, data[p_off:p_off + p_fsz])
        brk = max(brk, hi)
        if p_off <= e_phoff < p_off + p_fsz: phdr_addr = p_va + (e_phoff - p_off)
    brk0 = brk
    HEAP = 0x40000000; heap_top = [HEAP]
    uc.mem_map(HEAP, 0x30000000)             # mmap arena, handed out linearly
    STK = 0x7f000000; SSZ = 0x800000
    uc.mem_map(STK - SSZ, SSZ)
    sp = STK - 0x1000
    def push_bytes(b):
        nonlocal sp
        sp -= len(b); uc.mem_write(sp, b); return sp
    rnd = push_bytes(bytes(range(16)))
    aptr = [push_bytes(a.encode() + b'\0') for a in argv]
    eptr = [push_bytes(a.encode() + b'\0') for a in env]
    sp &= ~0xf
    aux = [(3, phdr_addr), (4, e_phentsize), (5, e_phnum), (6, PG), (25, rnd), (16, 0), (9, e_entry), (0, 0)]
    vec = [len(argv)] + aptr + [0] + eptr + [0]
    for k, v in aux: vec += [k, v]
    if len(vec) % 2: vec.append(0)
    sp -= 8 * len(vec)
    uc.mem_write(sp, struct.pack('<%dQ' % len(vec), *vec))
    uc.reg_write(UC_ARM64_REG_SP, sp)
    uc.reg_write(UC_ARM64_REG_CPACR_EL1, 3 << 20)      # FP/NEON on
    out = []
    state = {'exit': None, 'brk': brk}
    def rstr(a):
        s = b''
        while True:
            c = uc.mem_read(a, 1)
            if c == b'\0': return s.decode()
            s += c; a += 1
    def sysc(uc, intno, _):
        nr = uc.reg_read(UC_ARM64_REG_X8)
        a = [uc.reg_read(UC_ARM64_REG_X0 + i) for i in range(6)]
        if os.environ.get('ARMRUN_TRACE') and nr not in (64, 66): print('sys', nr, [hex(v) for v in a], file=sys.stderr)
        r = -38
        if nr == 64:                                   # write
            b = bytes(uc.mem_read(a[1], a[2]))
            if a[0] in (1, 2):
                out.append(b)
                if not quiet: sys.stdout.write(b.decode(errors='replace')); sys.stdout.flush()
            r = a[2]
        elif nr == 66:                                 # writev
            tot = 0
            for i in range(a[2]):
                base, ln = struct.unpack('<QQ', uc.mem_read(a[1] + 16 * i, 16))
                b = bytes(uc.mem_read(base, ln)); tot += ln
                out.append(b)
                if not quiet: sys.stdout.write(b.decode(errors='replace')); sys.stdout.flush()
            r = tot
        elif nr in (93, 94):                           # exit, exit_group
            state['exit'] = a[0] & 0xff; uc.emu_stop(); return
        elif nr == 214:                                # brk
            if a[0] > state['brk']:
                new = (a[0] + PG - 1) & ~(PG - 1); cur = (state['brk'] + PG - 1) & ~(PG - 1)
                if new > cur: uc.mem_map(cur, new - cur)
                state['brk'] = a[0]
            r = state['brk']
        elif nr == 222:                                # mmap (anonymous only)
            ln = (a[1] + PG - 1) & ~(PG - 1)
            r = heap_top[0]; heap_top[0] += ln
            uc.mem_write(r, b'\0' * 0) 
        elif nr in (215, 226, 233):                    # munmap, mprotect, madvise
            r = 0
        elif nr == 96: r = 1                           # set_tid_address
        elif nr in (172, 178): r = 1                   # getpid, gettid
        elif nr == 29: r = -25                         # ioctl -> ENOTTY
        elif nr == 113:                                # clock_gettime
            t = time.time(); uc.mem_write(a[1], struct.pack('<qq', int(t), int((t % 1) * 1e9))); r = 0
        elif nr == 123:                                # sched_getaffinity: one processor
            n = min(a[1], 8); uc.mem_write(a[2], (1).to_bytes(n, 'little')); r = n
        elif nr in (134, 135, 99, 261, 122): r = 0     # sigaction, sigprocmask, robust list, prlimit
        elif nr == 278:                                # getrandom
            uc.mem_write(a[0], bytes(a[1])); r = a[1]
        elif nr == 56: r = -2                          # openat -> ENOENT
        elif nr == 131 or nr == 129: state['exit'] = 134; uc.emu_stop(); return
        else:
            print('unhandled syscall', nr, a, file=sys.stderr)
        uc.reg_write(UC_ARM64_REG_X0, r & 0xffffffffffffffff)
    uc.hook_add(UC_HOOK_INTR, sysc)
    def bad(uc, access, address, size, value, _):
        print('bad access %d at %#x size %d; mmap top %#x' % (access, address, size, heap_top[0]), file=sys.stderr)
        return False
    uc.hook_add(UC_HOOK_MEM_READ_UNMAPPED | UC_HOOK_MEM_WRITE_UNMAPPED | UC_HOOK_MEM_FETCH_UNMAPPED, bad)
    try:
        uc.emu_start(e_entry, 0, count=max_insn)
    except UcError as e:
        pc = uc.reg_read(UC_ARM64_REG_PC)
        print('emulation error %s at pc=%#x' % (e, pc), file=sys.stderr)
        return 255, b''.join(out)
    return state['exit'], b''.join(out)

if __name__ == '__main__':
    code, _ = run(sys.argv[1], sys.argv[1:], env=[e for e in os.environ.get('ARMRUN_ENV', '').split(';') if e])
    sys.exit(code if code is not None else 254)
