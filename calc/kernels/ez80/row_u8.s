; void vm_row_u8(const uint8_t *w, const uint8_t *xu, const RowBlk *bk,
;                const uint8_t *mk, const uint8_t *s, unsigned n, int32_t *acc)
;
; The int8 linear inner loop (docs/m3.md "linear") for n contiguous 64-element
; blocks of one weight row, w8g64 only (block = weight group = 64):
;
;   d    = sum_j (w[j]+128)(xu[j]) - 128*s[b] - bk[b].c        exact, |d| < 2^20
;   t    = shr_round(d * m[b], bk[b].sh + k[b])                floor((p + 2^(sh-1)) / 2^sh)
;   *acc += t                                                  32-bit
;
; w     packed weights (q+128), 64*n bytes; must not cross a VM page
; xu    activations q+128, the same blocks
; bk    per block (4 bytes): c = 128*sum(qx) + 16384*64 (int24), sh = shift (3..15)
; mk    the row's (mantissa, exponent offset 0..15) byte pairs for these blocks
; s     the row's int16 weight sums for these blocks (little-endian)
;
; Rounding on the magnitude P = |p|, shift s = sh + k (3..30):
;   p >= 0: (P >> s) + bit s-1 of P
;   p <  0: -(((P-1) >> s) + bit s-1 of P-1)
; (both equal floor((p + 2^(s-1)) / 2^s)); the bit is the carry after the
; last single-bit shift.
; Everything runs from RAM: no library calls (those run from flash, ~2000
; cycles for one 32-bit shift).
;
; Calling convention (CE toolchain): args on the stack, 3 bytes each; IX
; preserved, IY clobbered.

	.assume	adl=1
	.section	.text
	.global	_vm_row_u8
	.type	_vm_row_u8, @function

_vm_row_u8:
	ld	iy, 0
	add	iy, sp
	push	ix
	ld	hl, (iy + 9)
	ld	(bkp), hl
	ld	hl, (iy + 12)
	ld	(mp), hl
	ld	hl, (iy + 15)
	ld	(spp), hl
	ld	a, (iy + 18)
	ld	(cnt), a
	ld	hl, (iy + 21)
	ld	(accp), hl
	ld	de, accv
	ld	bc, 4
	ldir				; accv = *acc
	ld	ix, (iy + 3)		; w
	ld	iy, (iy + 6)		; xu

.Lblock:
	or	a, a
	sbc	hl, hl
	ld	bc, 0			; BCU = 0 for the MLTs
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

	; hl = unsigned dot. Subtract c, fetch sh.
	ex	de, hl
	ld	hl, (bkp)
	ld	bc, (hl)		; c
	inc	hl
	inc	hl
	inc	hl
	ld	a, (hl)			; sh
	ld	(shv), a
	inc	hl
	ld	(bkp), hl
	ex	de, hl
	or	a, a
	sbc	hl, bc			; dot - c
	push	hl

	; 128 * s[b], s sign-extended to 24 bits
	ld	hl, (spp)
	ld	e, (hl)
	inc	hl
	ld	d, (hl)
	inc	hl
	ld	(spp), hl
	ld	(tmp), de
	ld	a, d
	rla
	sbc	a, a
	ld	(tmp + 2), a
	ld	hl, (tmp)
	.rept	7
	add	hl, hl
	.endr
	ex	de, hl
	pop	hl
	or	a, a
	sbc	hl, de			; hl = d, signed

	; sign and magnitude
	ld	(tmp), hl
	ld	a, (tmp + 2)
	rla
	jr	nc, .Lpos
	ex	de, hl
	or	a, a
	sbc	hl, hl
	sbc	hl, de			; hl = -d
	ld	a, 1
	jr	.Lmag
.Lpos:
	xor	a, a
.Lmag:
	ld	(neg), a
	ld	(tmp), hl		; |d|: bytes d0 d1 d2

	ld	hl, (mp)
	ld	a, (hl)			; m
	ld	(mv), a
	inc	hl
	ld	b, (hl)			; k
	inc	hl
	ld	(mp), hl
	ld	a, (shv)
	add	a, b
	ld	(shv), a		; s = sh + k

	; p = |d| * m = t0 + (t1 << 8) + (t2 << 16), t_k = d_k * m
	ld	bc, 0
	ld	a, (tmp + 2)
	ld	b, a
	ld	a, (mv)
	ld	c, a
	mlt	bc			; t2
	ld	(tmp2 + 1), bc		; tmp2 = t2 << 8 (bytes 0, t2lo, t2hi, 0)
	xor	a, a
	ld	(tmp2), a
	ld	hl, (tmp2)
	ld	bc, 0
	ld	a, (tmp + 1)
	ld	b, a
	ld	a, (mv)
	ld	c, a
	mlt	bc			; t1
	add	hl, bc			; q = t1 + (t2 << 8)
	ld	bc, 0
	ld	a, (tmp)
	ld	b, a
	ld	a, (mv)
	ld	c, a
	mlt	bc			; t0
	ld	a, c
	ld	(tmp), a		; p0
	ld	c, b
	ld	b, 0
	add	hl, bc			; P' = q + (t0 >> 8); p = P' << 8 | p0
	ld	(tmp + 1), hl		; tmp = p (4 bytes)

	; P - 1 when negative (P >= 1 then: d != 0 and m >= 1)
	ld	a, (neg)
	or	a, a
	jr	z, .Lk
	ld	hl, (tmp)
	ld	de, 1
	or	a, a
	sbc	hl, de
	ld	(tmp), hl
	ld	a, (tmp + 3)
	sbc	a, 0
	ld	(tmp + 3), a
.Lk:
	; >> s in D:E:H:L: whole bytes while more than 8 bits remain, then
	; 1..8 single bits; the carry is the last bit out
	ld	hl, (tmp)
	ld	de, (tmp + 2)
	ld	a, (shv)
.Lbytes:
	cp	a, 9
	jr	c, .Lbits
	ld	l, h
	ld	h, e
	ld	e, d
	ld	d, 0
	sub	a, 8
	jr	.Lbytes
.Lbits:
	ld	b, a
.Lshift:
	srl	d
	rr	e
	rr	h
	rr	l
	djnz	.Lshift
	; + carry (loads leave the flags alone)
	ld	(tmp), hl
	ld	a, e
	ld	(tmp + 2), a
	ld	hl, (tmp)
	ld	bc, 0
	adc	hl, bc
	ld	(tmp), hl
	ld	a, d
	adc	a, 0
	ld	d, a
	ld	(tmp + 3), a

	; accv += neg ? -r : r
	ld	hl, (accv)
	ld	bc, (tmp)
	ld	a, (neg)
	or	a, a
	jr	nz, .Lsub
	add	hl, bc
	ld	(accv), hl
	ld	a, (accv + 3)
	adc	a, d
	ld	(accv + 3), a
	jr	.Lnext
.Lsub:
	or	a, a
	sbc	hl, bc
	ld	(accv), hl
	ld	a, (accv + 3)
	sbc	a, d
	ld	(accv + 3), a
.Lnext:
	ld	a, (cnt)
	dec	a
	ld	(cnt), a
	jp	nz, .Lblock

	ld	hl, accv
	ld	de, (accp)
	ld	bc, 4
	ldir
	pop	ix
	ret

	.section	.data
bkp:	.d24	0
mp:	.d24	0
spp:	.d24	0
accp:	.d24	0
cnt:	.db	0
shv:	.db	0
neg:	.db	0
mv:	.db	0
accv:	.db	0, 0, 0, 0
tmp:	.db	0, 0, 0, 0, 0, 0
tmp2:	.db	0, 0, 0, 0, 0, 0
