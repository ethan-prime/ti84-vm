# LNKSTRES: milestone-1 link stress test (host/stress.py runs it with pagerd).

NAME = LNKSTRES
DESCRIPTION = "ti84-vm M1 link stress"
COMPRESSED = NO
ARCHIVED = NO

CFLAGS = -Wall -Wextra -Oz
CXXFLAGS = -Wall -Wextra -Oz -std=c++23 -fno-exceptions -fno-rtti -fno-threadsafe-statics -Wno-c23-extensions

EXTRA_ASM_SOURCES = ../vm/crc16.s

include $(shell cedev-config --makefile)
