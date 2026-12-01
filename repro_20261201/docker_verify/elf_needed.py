"""List DT_NEEDED shared-library dependencies of an ELF64 little-endian .so file.

Used to check whether the manylinux OpenCV/numpy wheels need system libraries
that python:3.12-slim does not ship. Read-only, no external tools required.
"""
import struct
import sys
from pathlib import Path

DT_NEEDED = 1


def needed(path):
    data = Path(path).read_bytes()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError(f"not ELF64 little-endian: {path}")
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    sections = []
    for index in range(shnum):
        base = shoff + index * shentsize
        name, kind, _, _, offset, size, link, _, _, _ = struct.unpack_from(
            "<IIQQQQIIQQ", data, base)
        sections.append({"name": name, "type": kind, "offset": offset,
                         "size": size, "link": link})
    strtab = sections[shstrndx]
    names = data[strtab["offset"]:strtab["offset"] + strtab["size"]]

    def cstr(table, offset):
        end = table.index(b"\0", offset)
        return table[offset:end].decode()

    result = []
    for section in sections:
        if section["type"] != 6:  # SHT_DYNAMIC
            continue
        dynstr = sections[section["link"]]
        table = data[dynstr["offset"]:dynstr["offset"] + dynstr["size"]]
        for offset in range(section["offset"],
                            section["offset"] + section["size"], 16):
            tag, value = struct.unpack_from("<qQ", data, offset)
            if tag == 0:
                break
            if tag == DT_NEEDED:
                result.append(cstr(table, value))
    return sorted(set(result))


if __name__ == "__main__":
    for target in sys.argv[1:]:
        print(f"{target}:")
        for library in needed(target):
            print(f"  {library}")
