; unsigned vm_dotq_u4_256(const uint8_t *w, const uint8_t *hi_table)
;
; Unsigned dot product of 256 4-bit weights (128 bytes, element 2k in the low
; nibble of byte k, element 2k+1 in the high nibble) with an activation vector
; patched into the code. hi_table is a 256-byte, 256-aligned table with
; hi_table[b] = b >> 4; DE holds it, and loading the weight byte into E indexes
; it. Byte k (0..127) is the 19-byte block
;
;     ld e, (iy + k - 64)   ; FD 5E dd
;     ld a, e               ; 7B
;     and a, 15             ; E6 0F
;     ld c, a               ; 4F
;     ld b, x_2k            ; 06 nn      patched at block offset 8
;     mlt bc                ; ED 4C
;     add hl, bc            ; 09
;     ld a, (de)            ; 1A         high nibble
;     ld c, a               ; 4F
;     ld b, x_2k+1          ; 06 nn      patched at block offset 15
;     mlt bc                ; ED 4C
;     add hl, bc            ; 09
;
; Bound: 256 * 15 * 255 < 2^24. IY clobbered, IX untouched.

	.assume	adl=1
	.section	.text
	.global	_vm_dotq_u4_256
	.global	_vm_dotq_u4_256_code
	.type	_vm_dotq_u4_256, @function

_vm_dotq_u4_256:
	ld	iy, 0
	add	iy, sp
	ld	de, (iy + 6)		; hi_table (low byte overwritten per element)
	ld	iy, (iy + 3)		; w
	lea	iy, iy + 64
	or	a, a
	sbc	hl, hl
	ld	bc, 0
_vm_dotq_u4_256_code:
	.set	k, -64
	.rept	128
	ld	e, (iy + k)
	ld	a, e
	and	a, 15
	ld	c, a
	ld	b, 0
	mlt	bc
	add	hl, bc
	ld	a, (de)
	ld	c, a
	ld	b, 0
	mlt	bc
	add	hl, bc
	.set	k, k + 1
	.endr
	ret
