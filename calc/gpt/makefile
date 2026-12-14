# GPT2: integer GPT-2 inference through the VM (milestone 4).
# Runs the image's test.prompt and reports (next token, logit hash) per step
# to the host (tests/test_calc_gpt.py checks them against model/intref.py).

NAME = GPT2
DESCRIPTION = "ti84-vm GPT-2"
COMPRESSED = NO
ARCHIVED = YES

CFLAGS = -Wall -Wextra -Oz
CXXFLAGS = -Wall -Wextra -Oz -std=c++23 -fno-exceptions -fno-rtti -fno-threadsafe-statics -Wno-c23-extensions

EXTRA_ASM_SOURCES = ../vm/xlate.s ../vm/crc16.s ../kernels/ez80/dot_u8.s ../kernels/ez80/row_u8.s

include $(shell cedev-config --makefile)

# CEmu check of the text panel: bin/GPT2DEMO.8xp
demo:
	$(MAKE) NAME=GPT2DEMO CXXFLAGS="$(CXXFLAGS) -DVIEW_DEMO" OBJDIR=obj/demo BINDIR=bin
