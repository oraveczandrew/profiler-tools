#!/usr/bin/env python3
"""What the Strings in an ART `.hprof` dump actually contain.

A histogram says `java.lang.String` plus `byte[]` is often half of a Java heap,
but not *which* strings. This script decodes every `java.lang.String` instance
(ART keeps the payload in a `byte[]` referenced by `String.value`, Latin-1/UTF-8
or UTF-16) and reports the total, a prefix histogram and the longest strings.

Typical use: find that 70 k repeated `com.example.component` keys of a cache, or
that a few hundred KB of vector path data are held by one drawable.

usage:
    python3 scripts/hprof_strings.py --db capture.hprof [--top 20] \\
        [--prefix-len 8] [--min-len 0] [--longest 15]
"""
#     Copyright 2026 András Oravecz <info@oandras.hu>
#
#     Licensed under the Apache License, Version 2.0 (the "License");
#     you may not use this file except in compliance with the License.
#     You may obtain a copy of the License at
#
#         https://www.apache.org/licenses/LICENSE-2.0
#
#     Unless required by applicable law or agreed to in writing, software
#     distributed under the License is distributed on an "AS IS" BASIS,
#     WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#     See the License for the specific language governing permissions and
#     limitations under the License.

import argparse
import os
import struct
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hprof_hist import (CLASS_DUMP, INSTANCE_DUMP, OBJECT_ARRAY_DUMP,
                        PRIM_SIZES, field_size, scan_top_level, skip_root, u32_at)
from hprof_referrers import collect_layouts, full_layouts, read_id

PRIMITIVE_ARRAY_DUMP = 0x23


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', required=True, help='path to the .hprof file')
    parser.add_argument('--top', type=int, default=20,
                        help='prefix rows printed (default: 20)')
    parser.add_argument('--longest', type=int, default=10,
                        help='longest strings printed (default: 10)')
    parser.add_argument('--prefix-len', type=int, default=8,
                        help='characters used for the prefix histogram (default: 8)')
    parser.add_argument('--min-len', type=int, default=0,
                        help='ignore strings shorter than this many characters')
    return parser.parse_args(argv)




def main(argv=None):
    args = parse_args(argv)
    with open(args.db, 'rb') as f:
        data = f.read()
    if data[:18] != b'JAVA PROFILE 1.0.3' or data[18] != 0:
        sys.exit('not an HPROF file')
    id_size = u32_at(data, 19)
    if id_size not in (4, 8):
        sys.exit(f'unsupported id size: {id_size}')
    print(f'file size: {len(data)}, id size: {id_size}', flush=True)

    strings, load_classes, spans, _n = scan_top_level(data, id_size)
    string_cids = {cid for cid, nid in load_classes.items()
                   if strings.get(nid) in ('java/lang/String', 'java.lang.String')}
    if not string_cids:
        sys.exit('no java.lang.String class in this dump')

    raw, _skipped = collect_layouts(data, spans, id_size, strings)
    layouts = full_layouts(raw, id_size)
    value_offset = None
    for cid in string_cids:
        layout = layouts.get(cid)
        if not layout:
            continue
        named = [off for off, nid in layout[0] if strings.get(nid) == 'value']
        # String has `value` (byte[]) plus the synthetic klass/monitor words;
        # fall back to the lowest offset (value is the first own field).
        value_offset = named[0] if named else min(off for off, _n in layout[0])
        break
    if value_offset is None:
        sys.exit('cannot locate String.value')

    # Pass 1: String instance -> value array id; collect byte[] locations.
    string_values = {}
    byte_arrays = {}
    for body, bend in spans:
        p = body
        while p < bend:
            sub = data[p]
            if sub == INSTANCE_DUMP:
                q = p + 1
                oid = read_id(data, q, id_size)
                q += id_size + 4
                cid = read_id(data, q, id_size)
                q += id_size
                size = u32_at(data, q)
                q += 4
                if cid in string_cids and value_offset + id_size <= size:
                    string_values[oid] = read_id(data, q + value_offset, id_size)
                p = q + size
            elif sub == PRIMITIVE_ARRAY_DUMP:
                q = p + 1
                oid = read_id(data, q, id_size)
                q += id_size + 4
                cnt = u32_at(data, q)
                q += 4
                etype = data[q]
                q += 1
                if etype == 8:
                    byte_arrays[oid] = (q, cnt)
                p = q + cnt * PRIM_SIZES.get(etype, 1)
            elif sub == OBJECT_ARRAY_DUMP:
                q = p + 1 + id_size + 4
                cnt = u32_at(data, q)
                q += 4 + id_size
                p = q + cnt * id_size
            elif sub == CLASS_DUMP:
                q = p + 1 + id_size + 4 + id_size * 4 + id_size * 2 + 4
                ncp = struct.unpack_from('>H', data, q)[0]
                q += 2
                for _ in range(ncp):
                    q += 2
                    t = data[q]
                    q += 1
                    q += field_size(t, id_size)
                nsf = struct.unpack_from('>H', data, q)[0]
                q += 2
                for _ in range(nsf):
                    q += id_size
                    t = data[q]
                    q += 1
                    q += field_size(t, id_size)
                nif = struct.unpack_from('>H', data, q)[0]
                p = q + 2 + nif * (id_size + 1)
            else:
                nxt = skip_root(data, p, bend, id_size)
                if nxt < 0:
                    break
                p = nxt

    prefixes = Counter()
    prefix_bytes = Counter()
    total_bytes = 0
    counted = 0
    missing = 0
    longest = []
    for _oid, value_oid in string_values.items():
        location = byte_arrays.get(value_oid)
        if location is None:
            missing += 1
            continue
        start, cnt = location
        raw_bytes = data[start:start + cnt]
        utf16 = cnt > 4 and raw_bytes[1::2].count(0) > len(raw_bytes[1::2]) * 0.8
        try:
            text = raw_bytes.decode('utf-16-le', 'replace') if utf16 \
                else raw_bytes.decode('utf-8', 'replace')
        except Exception:
            text = '?'
        if len(text) < args.min_len:
            continue
        payload = cnt * (2 if utf16 else 1)
        total_bytes += payload
        counted += 1
        key = text[:args.prefix_len]
        prefixes[key] += 1
        prefix_bytes[key] += payload
        longest.append((payload, text))

    print(f'strings: {counted} (payload {total_bytes} bytes), '
          f'{missing} without a byte[] payload', flush=True)
    print(f'\n{"count":>8} {"payload":>10}  first {args.prefix_len} chars')
    for key, payload in prefix_bytes.most_common(args.top):
        print(f'{prefixes[key]:8d} {payload:10d}  {key!r}', flush=True)

    print('\nlongest strings:', flush=True)
    for payload, text in sorted(longest, reverse=True)[:args.longest]:
        preview = text[:100].replace('\n', '\\n')
        print(f'{payload:8d}  {preview!r}', flush=True)


if __name__ == '__main__':
    main()
