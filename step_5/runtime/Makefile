# SAJA edge runtime (Step 5). Raspberry Pi 4 (Cortex-A72, AArch64):  make
# The scalar baseline is compiled with auto-vectorization off, so "scalar" really is scalar code.
CC      ?= gcc
CPU     ?= cortex-a72
CFLAGS  ?= -O3 -mcpu=$(CPU) -std=gnu11 -Wall -Wextra -Wno-unused-parameter -fno-fast-math
LDLIBS  = -lm

saja: main.o saja.o kernels_neon.o kernels_scalar.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

kernels_scalar.o: kernels_scalar.c kernels.h
	$(CC) $(CFLAGS) -fno-tree-vectorize -fno-tree-slp-vectorize -c $< -o $@

%.o: %.c saja.h kernels.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f *.o saja
