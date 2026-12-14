; unsigned vm_dotq_u8_256(const uint8_t *w)
;
; Unsigned dot product of 256 weight bytes with an activation vector that is
; part of the code. Element d (0..255) is the 8-byte block
;
;     ld c, (iy + d - 128)  ; FD 4E dd   weight byte
;     ld b, x_d             ; 06 nn      activation, patched at block offset 4
;     mlt bc                ; ED 4C
;     add hl, bc            ; 09
;
; at vm_dotq_u8_256_code + 8 * d. IY points at w + 128 so one IY covers all 256
; bytes with signed displacements. A matrix-vector product patches x once and
; then calls this per row, so each MAC costs one data read.
;
; Bound: 256 * 255 * 255 < 2^24. IY clobbered, IX untouched.

	.assume	adl=1
	.section	.text
	.global	_vm_dotq_u8_256
	.global	_vm_dotq_u8_256_code
	.type	_vm_dotq_u8_256, @function

_vm_dotq_u8_256:
	ld	iy, 0
	add	iy, sp
	ld	iy, (iy + 3)		; w
	lea	iy, iy + 127
	inc	iy			; iy = w + 128
	or	a, a
	sbc	hl, hl
	ld	bc, 0
_vm_dotq_u8_256_code:
	.set	i, -128
	.rept	256
	ld	c, (iy + i)
	ld	b, 0
	mlt	bc
	add	hl, bc
	.set	i, i + 1
	.endr
	ret
