# INFBENCH: cycle costs of the operations in calc/infer's per-row path (CEmu).
NAME = INFBENCH
DESCRIPTION = "ti84-vm infer op costs"
COMPRESSED = NO
ARCHIVED = NO
CFLAGS = -Wall -Wextra -Oz
CXXFLAGS = -Wall -Wextra -Oz -std=c++23 -fno-exceptions -fno-rtti -fno-threadsafe-statics -Wno-c23-extensions
EXTRA_ASM_SOURCES = ../kernels/ez80/dot_u8.s ../kernels/ez80/row_u8.s
include $(shell cedev-config --makefile)
