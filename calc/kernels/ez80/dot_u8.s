; unsigned vm_dot_u8(const uint8_t *a, const uint8_t *b, unsigned blocks)
;
; Unsigned dot product of two vectors in memory, both read through index
; registers (the "both operands in RAM" baseline). Length is 64 * blocks,
; blocks in 1..4, so the sum is at most 256 * 255 * 255 = 16,646,400 < 2^24 and
; the 24-bit HL accumulator cannot overflow.
;
; Signed int8 math is done unsigned with a bias of 128 on both operands and an
; O(1) correction (sum of the weights is stored offline, sum of x computed once
; per vector):  sum (w+128)(x+128) = sum wx + 128 sum w + 128 sum x + 16384 n.
;
; BCU is zeroed once; ld b / ld c / mlt bc never write it.
; Calling convention (CE toolchain): args on the stack, 3 bytes each, result in
; HL; IX preserved, IY clobbered.

	.assume	adl=1
	.section	.text
	.global	_vm_dot_u8
	.type	_vm_dot_u8, @function

_vm_dot_u8:
	ld	iy, 0
	add	iy, sp
	push	ix
	ld	ix, (iy + 3)		; a
	ld	a, (iy + 9)		; blocks
	ld	iy, (iy + 6)		; b
	or	a, a
	sbc	hl, hl
	ld	bc, 0
.Lblock:
	.set	i, 0
	.rept	64
	ld	b, (ix + i)
	ld	c, (iy + i)
	mlt	bc
	add	hl, bc
	.set	i, i + 1
	.endr
	lea	ix, ix + 64
	lea	iy, iy + 64
	dec	a
	jp	nz, .Lblock
	pop	ix
	ret
