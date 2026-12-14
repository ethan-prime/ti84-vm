#!/usr/bin/env python3
"""Press keys on a TI-84 Plus CE over the TI-OS USB link (libticalcs remote key).

Used to start calculator programs from the PC, e.g. USBBENCH:
    host/calckeys.py run USBBENCH
and to delete programs: host/calckeys.py del VMBENCH USBBENCH
Keys are TI-OS key codes (ti84pce.inc): kEnter 05, kClear 09, kPrgm 2D,
kCapA 9A ... kCapZ B3. The PRGM menu jumps to the first program starting with
a typed letter, so `run NAME` presses clear, prgm, the first letter, then moves
down until the cursor is on NAME (it can't read the screen, so --down gives the
extra moves when several programs share the first letter).

Needs the calculator attached as 0451:e008 (TI-OS, not running a program).
Uses ctypes because libticalcs-dev headers are not installed.
"""
import argparse
import ctypes
import sys
import time

K_ENTER, K_CLEAR, K_PRGM, K_DOWN, K_CAP_A = 0x05, 0x09, 0x2D, 0x04, 0x9A


class Link:
    def __init__(self):
        self.cables = ctypes.CDLL("libticables2.so.7")
        self.calcs = ctypes.CDLL("libticalcs2.so.12")
        self.cables.ticables_library_init()
        self.calcs.ticalcs_library_init()
        for lib, fn in ((self.cables, "ticables_string_to_model"), (self.cables, "ticables_string_to_port"),
                        (self.calcs, "ticalcs_string_to_model")):
            getattr(lib, fn).argtypes = [ctypes.c_char_p]
            getattr(lib, fn).restype = ctypes.c_int
        self.cables.ticables_handle_new.restype = ctypes.c_void_p
        self.cables.ticables_handle_new.argtypes = [ctypes.c_int, ctypes.c_int]
        self.calcs.ticalcs_handle_new.restype = ctypes.c_void_p
        self.calcs.ticalcs_handle_new.argtypes = [ctypes.c_int]
        self.calcs.ticalcs_cable_attach.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.calcs.ticalcs_cable_detach.argtypes = [ctypes.c_void_p]
        self.calcs.ticalcs_calc_send_key.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self.calcs.ticalcs_calc_send_key.restype = ctypes.c_int

        cm = self.cables.ticables_string_to_model(b"DirectLink")
        port = self.cables.ticables_string_to_port(b"#1")
        model = self.calcs.ticalcs_string_to_model(b"TI84+CE")
        if cm <= 0 or model <= 0:
            sys.exit(f"libticalcs model lookup failed: cable {cm} calc {model}")
        self.cable = self.cables.ticables_handle_new(cm, port)
        self.calc = self.calcs.ticalcs_handle_new(model)
        if not self.cable or not self.calc:
            sys.exit("libticalcs handle creation failed")
        err = self.calcs.ticalcs_cable_attach(self.calc, self.cable)
        if err:
            sys.exit(f"cable attach failed: error {err}")

    def key(self, code: int, pause: float = 0.25):
        err = self.calcs.ticalcs_calc_send_key(self.calc, code)
        if err:
            raise RuntimeError(f"send_key {code:#x} failed: error {err}")
        time.sleep(pause)

    def screenshot(self, path: str):
        """Save the calculator's screen (TI-OS mode only) as a PNG."""
        class Coord(ctypes.Structure):  # CalcScreenCoord
            _fields_ = [("format", ctypes.c_int), ("width", ctypes.c_uint), ("height", ctypes.c_uint),
                        ("clipped_width", ctypes.c_uint), ("clipped_height", ctypes.c_uint),
                        ("pixel_format", ctypes.c_int), ("pad", ctypes.c_int * 8)]
        sc = Coord()
        bmp = ctypes.POINTER(ctypes.c_uint8)()
        f = self.calcs.ticalcs_calc_recv_screen_rgb888
        f.argtypes = [ctypes.c_void_p, ctypes.POINTER(Coord), ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8))]
        err = f(self.calc, ctypes.byref(sc), ctypes.byref(bmp))
        if err:
            raise RuntimeError(f"recv_screen error {err}")
        w, h = sc.width, sc.height
        data = bytes(bmp[:w * h * 3])
        import struct, zlib
        raw = b"".join(b"\0" + data[y * w * 3:(y + 1) * w * 3] for y in range(h))
        chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
        open(path, "wb").write(png)

    def archive(self, name: str, vtype: int) -> bool:
        """Move a variable to archive (flash) through TI-OS's own attribute
        change, which is what the calculator's Archive command does."""
        class VarEntry(ctypes.Structure):  # libtifiles2 VarEntry
            _fields_ = [("folder", ctypes.c_char * 1024), ("name", ctypes.c_char * 1024),
                        ("type", ctypes.c_uint8), ("attr", ctypes.c_uint8), ("version", ctypes.c_uint16),
                        ("size", ctypes.c_uint32), ("data", ctypes.c_void_p), ("action", ctypes.c_int)]
        f = self.calcs.ticalcs_calc_change_attr
        f.argtypes = [ctypes.c_void_p, ctypes.POINTER(VarEntry), ctypes.c_int]
        f.restype = ctypes.c_int
        v = VarEntry()
        v.name = name.encode()
        v.type = vtype
        ATTRB_ARCHIVED = 3
        return f(self.calc, ctypes.byref(v), ATTRB_ARCHIVED) == 0

    def delete(self, name: str) -> bool:
        """Delete a program from the calculator (RAM or archive) through
        TI-OS's own variable delete. Tries protected (0x06), then plain (0x05)."""
        class VarEntry(ctypes.Structure):  # libtifiles2 VarEntry
            _fields_ = [("folder", ctypes.c_char * 1024), ("name", ctypes.c_char * 1024),
                        ("type", ctypes.c_uint8), ("attr", ctypes.c_uint8), ("version", ctypes.c_uint16),
                        ("size", ctypes.c_uint32), ("data", ctypes.c_void_p), ("action", ctypes.c_int)]
        f = self.calcs.ticalcs_calc_del_var
        f.argtypes = [ctypes.c_void_p, ctypes.POINTER(VarEntry)]
        f.restype = ctypes.c_int
        for vtype in (0x06, 0x05):
            v = VarEntry()
            v.name = name.encode()
            v.type = vtype
            if f(self.calc, ctypes.byref(v)) == 0:
                return True
        return False

    def close(self):
        self.calcs.ticalcs_cable_detach(self.calc)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keys", help="press raw key codes (hex)")
    k.add_argument("codes", nargs="+")
    r = sub.add_parser("run", help="start a program from the PRGM menu")
    r.add_argument("name")
    r.add_argument("--down", type=int, default=0, help="extra down presses after the letter jump")
    sh = sub.add_parser("shot", help="save the screen as a PNG")
    sh.add_argument("png")
    d = sub.add_parser("del", help="delete programs (RAM or archive)")
    d.add_argument("names", nargs="+")
    ar = sub.add_parser("archive", help="move variables to archive")
    ar.add_argument("names", nargs="+")
    ar.add_argument("--type", default="15", help="variable type, hex (15 = AppVar, the CE libraries)")
    a = ap.parse_args()

    link = Link()
    try:
        if a.cmd == "shot":
            link.screenshot(a.png)
        elif a.cmd == "archive":
            for nm in a.names:
                print(nm, "archived" if link.archive(nm, int(a.type, 16)) else "FAILED", flush=True)
        elif a.cmd == "del":
            from pathlib import Path
            known = Path(__file__).with_name(".calc_programs")  # calcrun's menu list
            names = set(known.read_text().split()) if known.exists() else set()
            for nm in a.names:
                print(nm, "deleted" if link.delete(nm) else "not deleted (absent?)", flush=True)
                names.discard(nm.upper())
            if known.exists():
                known.write_text("".join(n + "\n" for n in sorted(names)))
        elif a.cmd == "keys":
            for c in a.codes:
                link.key(int(c, 16))
        else:
            first = a.name[0].upper()
            link.key(K_CLEAR)
            link.key(K_CLEAR)
            link.key(K_PRGM, 0.5)
            link.key(K_CAP_A + ord(first) - ord("A"), 0.3)
            for _ in range(a.down):
                link.key(K_DOWN)
            link.key(K_ENTER, 0.5)  # pastes prgmNAME on the home screen
            link.key(K_ENTER)       # runs it
    finally:
        link.close()


if __name__ == "__main__":
    main()
