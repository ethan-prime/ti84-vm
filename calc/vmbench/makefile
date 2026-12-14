# VMBENCH: milestone-0 compute and memory measurements (no USB).

NAME = VMBENCH
DESCRIPTION = "ti84-vm M0 bench"
COMPRESSED = NO
ARCHIVED = NO

CFLAGS = -Wall -Wextra -Oz
CXXFLAGS = -Wall -Wextra -Oz -std=c++23 -fno-exceptions -fno-rtti -fno-threadsafe-statics -Wno-c23-extensions

EXTRA_ASM_SOURCES = ../kernels/ez80/dot_u8.s ../kernels/ez80/dotq_u8.s ../kernels/ez80/dotq_u4.s

include $(shell cedev-config --makefile)
