; uint8_t *vm_translate(uint32_t va, bool write)
;
; The TLB-hit fast path of vm::translate (vm.hpp). On a miss it tail-jumps to
; vm_translate_slow with the same arguments still on the stack.
;
; Why assembly: clang turns every way of writing "va >> 12" in C++ into calls
; to __lshru / __ishru (bit-serial shifts), about 3000 cycles per access.
; Here the tag is bytes 1..3 of va loaded as one 24-bit word, masked.
;
;   vm_tlb[16]: { tag (u24) = vpn << 4, base (u24), dirty (u8) } = 7 bytes
;   index = vpn % 16 = high nibble of va byte 1
;
; Stack on entry: +0 return, +3 va bytes 0..2, +6 va byte 3, +9 write.
; Calling convention: result in HL; IX preserved; IY, AF, BC, DE clobbered.

	.assume	adl=1
	.section	.text
	.global	_vm_translate
	.type	_vm_translate, @function
	.extern	_vm_tlb
	.extern	_vm_translate_slow

_vm_translate:
	ld	iy, 0
	add	iy, sp
	ld	hl, (iy + 4)		; va >> 8 (bytes 1..3)
	ld	a, l
	and	a, 0xF0
	ld	l, a			; hl = tag = vpn << 4
	ex	de, hl			; de = tag
	ld	bc, 0			; BCU = 0 for the index arithmetic
	rrca
	rrca
	rrca
	rrca				; a = vpn % 16 (low nibble was cleared)
	ld	c, a
	ld	b, 7
	mlt	bc			; bc = index * 7
	ld	hl, _vm_tlb
	add	hl, bc			; hl = &entry
	ld	bc, (hl)		; entry.tag
	push	hl
	ex	de, hl			; hl = tag, de = &entry
	or	a, a
	sbc	hl, bc
	pop	hl			; hl = &entry
	jr	nz, .Lslow
	bit	0, (iy + 9)		; write?
	jr	z, .Lhit
	ld	bc, 6
	add	hl, bc
	bit	0, (hl)			; entry.dirty
	jr	z, .Lslow
	ld	bc, -6
	add	hl, bc
.Lhit:
	inc	hl
	inc	hl
	inc	hl
	ld	hl, (hl)		; entry.base
	ld	bc, 0
	ld	c, (iy + 3)		; offset = va & 0xFFF
	ld	a, (iy + 4)
	and	a, 0x0F
	ld	b, a
	add	hl, bc
	ret
.Lslow:
	jp	_vm_translate_slow
