# ti84-vm: demand-paged virtual memory for the TI-84 Plus CE, backed by the PC

## Goal

Give programs on the TI-84 Plus CE a large virtual address space (hundreds of
MB). Most of it lives in the PC's RAM. When a virtual address is touched, a
small kernel on the calculator translates it. If the page isn't resident, the
kernel handles the page fault: it fetches the page over USB from a host daemon
into calculator RAM. When frames run out, it evicts pages and writes dirty ones
back.

The showcase workload: run GPT-2 small (124M parameters) on the calculator. It
should produce a few dozen tokens over a couple of hours, with every weight and
the KV cache reached through the virtual memory system.

### Decisions made by the user

- **Hardware.** A real TI-84 Plus CE and a USB cable are available, so measure
  on real hardware. The hardware revision isn't known yet: read it from the
  calculator in milestone 0 and record it here.
  **Recorded 2026-12-12: hardware revision D** (the letter on the back-case
  label, as the user read it). Software reports only "hw ver 7", which does not
  distinguish revisions.
- **Model.** GPT-2 small, 124M parameters.
  **Quantization, decided 2026-12-13: int8** (the w8g64 image: int8 weights in
  groups of 64, activation groups of 64). The user chose quality over the
  ~30% speed of int4. Numbers: docs/m3.md.
- **The PC is only backing RAM.** All computation happens on the calculator:
  - tokenizing the prompt (BPE)
  - embeddings and every layer
  - sampling
  - detokenizing
  - drawing the text on the calculator screen

  The PC daemon serves and stores pages and nothing else: no tokenizer, no
  math, no model logic. Its only model-specific job is to load a memory image
  file into RAM at startup.
- **Output.** The generated text shows on the calculator, and the final result
  stays on its screen. The PC may log fault and transfer statistics, but it
  never sees tokens as text.

This is a new project with no code yet. Your first job is to measure
(milestone 0), not to build.

## The hard constraint: the eZ80 has no MMU

The user's mental model is "when an address is read, the kernel intercepts
it". On this CPU that cannot happen in hardware:

- The eZ80 has a flat 24-bit address space with no MMU, no page tables, and no
  restartable faults.
- Reading an unmapped address does not trap; it returns open-bus or mirror
  data.

So the kernel must get control on virtual memory accesses through software.
The options:

1. **Compiler-visible virtual pointers (recommended).**
   - Code that uses virtual memory goes through a `vptr<T>` / `vref<T>` type,
     or later a clang `address_space(N)` lowering in the ez80 toolchain.
   - Every access runs an inline fast path: compare (page number) with a
     one-entry or small TLB, add the frame base.
   - Only a miss calls the kernel: walk the page table, take the fault, evict,
     fetch.
   - This is how software DSM and pointer-swizzling systems do it. It keeps
     the hot path to tens of cycles.
2. **An interpreter or VM for guest code.** The guest ISA's loads and stores go
   through the pager. This is fully transparent, but 10–100× slower. Use it
   only if transparency matters more than speed.
3. **Hardware protection trap (research spike, probably a dead end).**
   - The CE ASIC has protected-memory-range ports that raise an NMI when the
     range is violated.
   - The NMI vector sits in the boot code (flash), and the eZ80 doesn't record
     enough state to restart the faulting instruction.
   - Timebox it to a few hours of reading (WikiTI, CEmu source); don't build
     on it unless it holds up.

**"Extend the OS" in practice.**
- TI-OS is closed and signed, and its flash must not be modified (bricking
  risk). Do not write to OS or boot flash.
- The kernel is a native program. While it runs it owns the machine:
  interrupts, USB, LCD, and all RAM, including VRAM.
- It must hand the machine back to TI-OS cleanly when it exits. MATHQ in
  ~/code/ti84-retrieval already does this.

## Rough budget (verify every number in milestone 0)

**Compute.** Measured in ~/code/ti84-retrieval, in CEmu at 48 MHz:
- The 8×8 `MLT` multiply-accumulate kernel costs ~61 cycles per element with
  both vectors in RAM, about 0.79 M MAC/s.
- With one operand written into the code it is ~46 cycles per element.
- Compiled C costs several hundred cycles per byte, so every inner loop must be
  assembly.

**Per token, 100M parameters.**
- ~100M MACs, about 2–3 minutes of compute alone.
- In GPT-2 small, the 50257 × 768 output head (tied embedding) is ~38M MACs of
  those.

**Transfer.**
- Every weight streams in once per token: ~100 MB at int8, or ~50 MB at int4.
- USB full speed is 12 Mbit/s raw. The real CDC throughput on the CE is
  unknown, so measure it.
- At ~500 KB/s that is 100–200 s per token. At ~1 MB/s it is 50–100 s.

**Total.** Roughly 3–5 minutes per token, which is 25–40 tokens in two hours.
Use a smaller or narrower model if the measurements say so.

**Overlap.** USB DMA can transfer while the CPU computes, which nearly halves
the time. The design should double-buffer: prefetch page N+1 while computing
on page N.

**Calculator memory.**
- About 150 KB of user RAM.
- 150 KB of VRAM at 0xD40000. Keep one 76.8 KB 8bpp buffer for the screen and
  use the rest as page frames.
- Programs have a size limit of about 64 KB.
- Verify the exact free regions before relying on them.

**KV cache.**
- GPT-2 small: 12 layers × 2 × 768 = ~18 KB per token at int8. That is over
  1 MB for 40+ tokens, so it lives in virtual memory too.
- It is read-mostly and append-only, which is a good test of dirty write-back.

## Architecture (proposal; refine it, but keep the layering)

### Calculator side: C++23 plus eZ80 assembly, CE toolchain

**`vm/` kernel**
- Page table:
  - Choose the page size from measurements; start at 1–4 KB.
  - Two-level, or flat if the virtual space allows.
- Frame pool across RAM and VRAM.
- Small TLB, plus the inline fast path above.
- Replacement: CLOCK or LRU.
- Dirty bits and write-back.
- Sequential prefetch, plus an explicit `vm_prefetch(range)` hint.
- Pin and unpin for frames that compute kernels are using.
- Counters: faults, evictions, bytes in and out, stall time.

**`store/`: the backing-store interface the pager calls**

The pager calls `read(page, frame)`, `write(page, frame)`, and asynchronous
variants for prefetch. Two backends are planned; compare both in milestone 0.

*1. PC RAM backend (primary; what the user asked for).*
- The calculator must be the USB device, because PC ports are hosts only.
- The installed CE libraries (~/CEdev-nightly/include) offer two ways to do
  that:
  - **`usbdrvce` in device mode with vendor bulk endpoints**: custom
    descriptors, `usb_ScheduleTransfer`, and libusb or pyusb on the PC. This
    has the least overhead and is the likely winner.
  - **`srldrvce` CDC-ACM** (`srl_GetCDCStandardDescriptors`): the PC sees a
    serial port. Simpler, but has more framing overhead.
- Use a framed protocol whichever is chosen:
  - Messages: `READ page`, `WRITE page data`, `PREFETCH range`, `STATS`.
  - Every message carries a sequence number and a CRC.
  - Unplugs and timeouts must not wedge the calculator.
- `usbdrvce` notes:
  - `tice.h` functions can't be used between `usb_Init` and `usb_Cleanup`.
  - `usb_Cleanup` must run before exit, or TI-OS misbehaves.

*2. USB flash drive backend (comparison and fallback).*
- Uses `msddrvce` and `fatdrvce`. The calculator is the USB host with an OTG
  adapter, and no PC is involved.
- The image is a file on a FAT32 stick.
- Make it contiguous and use `msd_ReadAsync`/`msd_WriteAsync` on raw LBAs for
  speed (512-byte sectors). Use FAT only to locate the file.
- Measure its read and write throughput against the PC link. Writes wear the
  flash, which matters for the KV cache.

The pager must not know which backend it is using.

**`infer/`**
- An integer-only transformer: no FPU.
- int8 or int4 weights, with per-row or per-group scales in fixed point.
- LayerNorm, softmax and GELU done with fixed-point arithmetic and lookup
  tables.
- Assembly kernels for matrix-vector products over pinned pages.

### Host side: PC daemon (a dumb page server)

- Python (pyusb) or C++ (libusb).
- Loads one image file into RAM and serves page reads and writes.
- Logs a timeline of faults and transfers.
- Knows nothing about GPT-2.

### Image builder (PC, offline)

- Converts GPT-2 small into one flat virtual memory image with a header the
  calculator parses. The header holds a layout table: virtual address, size
  and quantization of each tensor. The image contains:
  - quantized weights and scales
  - token embeddings
  - BPE vocabulary bytes and merge ranks, laid out for lookup on the
    calculator
  - fixed-point lookup tables
  - zeroed space for the KV cache
- The same image file feeds both the daemon and the flash drive backend.

### On-calculator text

- Prompt entry on the keypad. MATHQ's input routine in ~/code/ti84-retrieval
  (targets/ti84ce/src/main.cpp) is a starting point.
- BPE encoding through virtual memory.
- Tokens are drawn as they arrive, with progress shown: token k of n,
  time per token, fault rate.
- The full text stays on screen at the end.

### Reference implementation (PC)

- Bit-exact with the calculator's integer inference.
- It is the correctness oracle: compare logits or token ids layer by layer.
- ti84-retrieval has the same parity discipline: `trcli --parity` and
  tests/test_parity.py.

## Milestones

0. **Measure.**
   - Real-hardware throughput and round-trip latency for 256 B–4 KB
     transfers, for each of:
     - `usbdrvce` vendor bulk endpoints
     - `srldrvce` CDC
     - a flash drive through `msddrvce`

     Also check whether the CPU can compute while a transfer runs.
   - Read the calculator's hardware revision and record it above.
   - MAC throughput for int8 and int4 assembly kernels with data in RAM vs
     VRAM.
   - Free RAM and VRAM regions.
   - Answer: does CEmu emulate USB well enough to develop against? If not,
     design a CEmu-side shim. The CEmu CLI has no USB flags.
   - Write down the per-token time estimate before going further.
1. **Link.** Echo, then a framed protocol with CRC and a stress test (hours of
   transfers, unplug and replug).
2. **VM core.**
   - `vptr<T>`, page table, faults, eviction and write-back.
   - Tested with a random-access workload checked against the PC copy.
   - Prints a fault and eviction report.
3. **Integer transformer on the PC**, bit-exact with what the calculator will
   do. Check that its output quality is acceptable compared with float.
4. **Inference on the calculator through the VM.**
   - Start with a tiny model (~1M parameters) for end-to-end parity.
   - Then scale up to ~100M.
5. **Overlap and polish.**
   - Prefetch and double-buffering.
   - Progress display on the calculator.
   - A run log and timeline chart.

## Carried over from ~/code/ti84-retrieval (read its README and runtime/)

**Toolchain**
- `PATH=$HOME/CEdev-nightly/bin:$PATH make` (clang-based ez80; makefile
  includes `$(shell cedev-config --makefile)`).
- `int` is 24-bit. 32-bit math (`long`) and 16-bit math cost library calls or
  extra code, so prefer native `int`.
- Large stack frames cost code, so make big arrays static.
- In a unity build that includes several .cpp files, anonymous-namespace names
  collide. Use named detail namespaces.
- `clock()` ticks at 32768 Hz.

**Assembly kernels**
- See runtime/kernels/ez80/dot64.s, dotq128.s and nibsum.s for the calling
  convention:
  - Arguments are on the stack, 3 bytes each.
  - The result is in HL.
  - IX must be preserved; IY may be clobbered.
- The program runs from RAM, so self-modifying code works: dotq128.s patches
  the query into its own immediates.

**Profiling**
- runtime/profile.hpp: `TR_MARK` phase marks that compile to nothing in
  release builds.
- A separate `make bench` program (MQBENCH) that prints a timing table on
  screen.
- Do the same here from day one.

**Running programs in CEmu**
- Use `QT_QPA_PLATFORM=xcb`. The binary is /home/ethan/.local/bin/CEmu.
- Launch: `CEmu -c NAME --no-settings -r /home/ethan/ti84rom/rom.rom &`
- Send a file: `CEmu -c NAME --no-reset -a file.8xp`
- Start a program: `--launch PROG`. Wait a few seconds before typing, or the
  keystrokes interleave with the launch.
- Screenshot: `--screenshot f.png`
- Transfers are refused while a program is running.
- Keyboard input: ~/code/ti84-retrieval/targets/ti84ce/cemu_type.py
  (`--clicks`). Click the Keypad dock tab at (832,461) first.
- Stop CEmu only by the PID you started.

## Environment and working rules

**Platform**
- Linux on WSL2.
- Real USB devices are not visible in WSL by default. There are two options:
  - Attach the calculator to WSL with usbipd-win (`usbipd attach --wsl`). Then
    libusb works as on Linux, but usbip adds latency; measure it.
  - Run the daemon natively on Windows. Vendor bulk endpoints then need the
    WinUSB driver (installed with Zadig); CDC shows up as a COM port.

  Decide in milestone 0, and ask the user before installing anything on
  Windows.
- The WSL wall clock can jump (about −1.4 s every 32 s). Use monotonic clocks
  for host-side timing.
- The GPU is shared with the user's games. Check `nvidia-smi` before any GPU
  job. Model conversion and quantization can run on the CPU.

**Rules**
- Commit and push only when the user asks.
- Don't pattern-kill processes (`pkill -f`); stop your own by PID.
- Keep the user's personal details out of anything sent to external services.
- Never write to calculator OS or boot flash.
- Archive writes only through the normal TI-OS/CE library APIs.
- Prefer measured numbers to estimates in anything shown to the user. Report
  failures as they are.

## Open questions

- Hardware revision: D (recorded 2026-12-12). The OS and boot versions come from the VMBENCH run on hardware.
- Whether a USB OTG adapter and a flash drive are on hand for the flash drive
  backend. Ask the user when milestone 0 reaches it.
- If the measured budget says GPT-2 small gives far fewer than ~20 tokens in a
  couple of hours, bring the numbers to the user before shrinking anything.
  The model choice is theirs.
