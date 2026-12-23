#!/usr/bin/env python3
"""src/unicode_classes.inc: code points that are letters and numbers, as ranges."""
import sys, unicodedata

for name, kind in (("LETTERS", "L"), ("NUMBERS", "N")):
    ranges, start = [], None
    for c in range(sys.maxunicode + 2):
        inside = c <= sys.maxunicode and unicodedata.category(chr(c))[0] == kind
        if inside and start is None:
            start = c
        if not inside and start is not None:
            ranges.append((start, c - 1))
            start = None
    print(f"static const uint32_t {name}[][2] = {{")
    for i in range(0, len(ranges), 8):
        print("    " + " ".join(f"{{{a:#x},{b:#x}}}," for a, b in ranges[i:i + 8]))
    print("};")
