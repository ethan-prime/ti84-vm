// Link protocol between the calculator (USB device) and host/pagerd.py.
//
// Every message starts with a 16-byte header (little-endian):
//
//   0  'V' 'M'      magic
//   2  op           request: 'H' hello, 'R' read page, 'W' write page,
//                   'S' stats (payload: text), 'B' bye; reply: same letter
//                   lowercased
//   3  status       reply: 0 ok, 1 bad request, 2 out of range, 3 bad crc
//   4  seq (u16)    the reply echoes the request's seq
//   6  vpn (u24)    'H' reply: number of pages in the image
//   9  reserved
//  10  len (u16)    payload bytes after the header
//  12  pcrc (u16)   CRC-16/CCITT-FALSE of the payload (0xFFFF if none)
//  14  hcrc (u16)   CRC-16/CCITT-FALSE of bytes 0..13
//
// The calculator sends requests on EP3 IN (0x83); the host replies on EP1 OUT
// (0x01); each has 2 FIFO blocks. A read is: 16-byte request, then header +
// 4096-byte page; a write is: header + page, then a 16-byte reply. Each is
// one bulk transfer. The calculator retransmits a request (same seq) when no
// valid reply arrives in time; reads and writes are idempotent.
#pragma once

#include <cstdint>

namespace proto {

constexpr unsigned hdr_size = 16;
constexpr std::uint8_t ep_in = 0x83, ep_out = 0x01;

enum Op : std::uint8_t { hello = 'H', read = 'R', write = 'W', stats = 'S', bye = 'B' };
enum Status : std::uint8_t { ok = 0, bad_request = 1, out_of_range = 2, bad_crc = 3 };

std::uint16_t crc16(const std::uint8_t* p, unsigned n, std::uint16_t crc = 0xFFFF);

// Fill header h (16 bytes) for op/seq/vpn with a payload of len bytes at
// payload (CRCs computed here).
void make_header(std::uint8_t* h, std::uint8_t op, std::uint16_t seq, unsigned vpn,
                 const std::uint8_t* payload, unsigned len);

struct Header {
    std::uint8_t op, status;
    std::uint16_t seq;
    unsigned vpn;
    unsigned len;
    std::uint16_t pcrc;
};
// Parse and check magic and header CRC.
bool parse_header(const std::uint8_t* h, Header& out);

}  // namespace proto
