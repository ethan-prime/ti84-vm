# VMTEST: milestone-2 VM kernel test over the USB link (host/pagerd.py).
# make SIM=1 builds VMTSIM, the same test on an in-calculator SimStore (CEmu).

NAME = VMTEST
DESCRIPTION = "ti84-vm M2 VM test"
COMPRESSED = NO
ARCHIVED = NO

CFLAGS = -Wall -Wextra -Oz
CXXFLAGS = -Wall -Wextra -Oz -std=c++23 -fno-exceptions -fno-rtti -fno-threadsafe-statics -Wno-c23-extensions

ifeq ($(SIM),1)
NAME = VMTSIM
DESCRIPTION = "ti84-vm M2 VM test (sim)"
CXXFLAGS += -DVM_SIM
OBJDIR = obj/sim
BINDIR = bin/sim
endif

EXTRA_ASM_SOURCES = ../vm/xlate.s ../vm/crc16.s

include $(shell cedev-config --makefile)
