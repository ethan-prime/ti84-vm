# ti84-vm

GPT-2 small (124M parameters) running on a TI-84 Plus CE graphing calculator.

The calculator has about 150 KB of RAM and a 48 MHz eZ80 CPU with no MMU and
no floating-point unit. The int8 model image is 131 MB. To fit it, this
project gives the calculator demand-paged virtual memory, and the backing
store is a PC's RAM reached over USB. All model work happens on the
calculator:

- tokenizing the prompt (BPE)
- every layer
- choosing the next token
- detokenizing and drawing the text

The PC daemon only serves 4 KB pages. It never sees tokens or text.

## The 8-hour benchmark

On a real TI-84 Plus CE (hardware revision D), the prompt was "The meaning
of life is to". The run had an 8-hour limit (2026-12-14, `docs/m5/gpt2-bench1/`):

> The meaning of life is to **live in a state of constant change. It is not a
> matter of whether you live in a state of perpetual change or not. It is a
> matter of whether you live in a**

| | |
|---|---|
| Tokens generated | 36, in 28 forward passes |
| Wall time | 27,714 s (7 h 42 min) |
| Time per pass | 740–840 s |
| Correctness | every token, and a hash of all 50,257 logits at every step, matched the PC reference |
| Paging | 169,351 page faults; 64.5 MB in, 8.2 MB written back; 0 link errors |
| Prompt | calculator token ids `464 3616 286 1204 318 284` match tiktoken |

Most of the time goes to waiting for pages, not to compute. The calculator
spent about 19,900 s waiting on USB replies.

## How it works

**Virtual memory in software (`calc/vm/`).**
- The eZ80 has no MMU, and reading an unmapped address doesn't trap. So code
  reaches virtual memory through `vptr<T>`: a TLB check inline, and on a miss
  an assembly translate routine (`xlate.s`).
- A miss walks the page table and faults the page in from the backing store.
  When frames run out, it evicts a page with CLOCK and writes it back if
  dirty.
- Page frames come from leftover RAM and the half of VRAM the screen doesn't
  use.
- Prefetch: while the CPU computes on page N, an asynchronous USB read
  fetches page N+1.

**USB link (`calc/vm/link.cpp`, `host/pagerd.py`).**
- The calculator is a USB device with vendor bulk endpoints (`usbdrvce`).
- Every frame carries a sequence number and a CRC-16. It survives timeouts,
  daemon restarts and unplugging (the stress test is in `docs/m1.md`).
- The PC daemon runs in WSL through usbipd. It loads the image into RAM and
  serves page reads and writes.

**Integer GPT-2 (`calc/infer/`).**
- Weights are int8 in groups of 64, with an 8-bit mantissa and an exponent
  per group, so all per-block math fits in 32 bits.
- LayerNorm, softmax and GELU use fixed-point math and lookup tables.
- The inner loops are eZ80 assembly (`calc/kernels/ez80/`).
- Quality: perplexity 39.29, against 38.26 for the float model
  (`docs/m3.md`).

**Speedups (`docs/m4.md`, M5 code).**

| Change | What it does |
|---|---|
| Prompt batching | Runs 3 tokens per pass over the weights. |
| Speculative decoding | Proposes up to 2 tokens by matching earlier text, then checks them in one pass. Output is identical to greedy. |
| Prefetch | Overlaps a page transfer with compute. |
| Archived program | Frees about 28 KB of RAM. |

Over the project, a GPT-2 small step went from about 16 minutes (M4) to
about 12.5 minutes.

**Correctness.** `model/intref.py` is a bit-exact numpy reference.
- `tests/test_parity.py` compares the portable C++ against it on the PC.
- `tests/test_calc_gpt.py` compares the real calculator against it, step by
  step.
- `tests/test_bpe.py` checks the calculator's BPE tokenizer against tiktoken
  (319 of 319 strings match).

## Layout

| Path | Contents |
|---|---|
| `calc/vm/` | VM kernel, page table, USB link protocol, store backends |
| `calc/infer/` | integer GPT-2 and BPE (portable C++, also built natively for tests) |
| `calc/kernels/ez80/` | assembly matrix-vector kernels |
| `calc/gpt/` | the GPT2 calculator program |
| `calc/usbbench`, `vmbench`, `vmtest`, `lnkstres`, `infbench` | measurement and test programs, one per milestone |
| `host/` | `pagerd.py` (page server), deploy and key-press helpers, udev rules |
| `model/` | weight loading, quantization, integer reference, image builder |
| `tests/` | PC parity, BPE, and on-calculator test harnesses |
| `docs/` | milestone write-ups (`m0.md`–`m4.md`) and raw logs for every hardware run |

## Running it

What you need:
- A TI-84 Plus CE.
- The [CE C/C++ toolchain](https://github.com/CE-Programming/toolchain)
  (nightly) on `PATH`.
- Python with numpy and pyusb (and tiktoken and transformers for the tests).
- GPT-2 weights in `models/gpt2/`, from huggingface.co/openai-community/gpt2.
- On WSL, the calculator attached with `usbipd attach --wsl`, and
  `host/99-ti84-vm.rules` installed.

```sh
# build the calculator program
PATH=$HOME/CEdev-nightly/bin:$PATH make -C calc/gpt

# PC-side parity (C++ vs. the numpy reference)
.venv/bin/python tests/test_parity.py

# end-to-end on the calculator: build the image, deploy GPT2, serve pages,
# check every step
.venv/bin/python tests/test_calc_gpt.py --text --prompt "The meaning of life is to" \
    --gen 250 --limit-s 28800 --keep-screen --timeout-min 560 --out docs/m5/my-run
```

When the run finishes, the text stays on the calculator screen until you
press [clear].

## Safety

Nothing here writes to the calculator's OS or boot flash. While GPT2 runs, it
takes over the machine (interrupts, USB, LCD, all RAM), then hands the
machine back to TI-OS cleanly.
