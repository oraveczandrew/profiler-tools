#!/usr/bin/env python3
"""Inspect one object of an ART `.hprof` dump: fields, array, referrers, path.

`hprof_hist.py` works per class and `hprof_referrers.py` aggregates the
referrers of a whole class; this script answers the next question after both:
"what is *this* object" - its class, shallow size, every field with its value
(and, for reference fields, the target class plus the String text when the
target is a `java.lang.String`), the elements of an array, who points at it
(aggregated by class + field) and, optionally, the shortest retention path
from a GC root.

usage:
    python3 scripts/hprof_object.py --db capture.hprof --id obj@1a2b3c \\
        [--limit 40] [--referrers] [--path] [--mapping mapping.txt]

`--referrers` and `--path` each need another full pass over the heap file.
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
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hprof_mapping
from hprof_graph import (INSTANCE, OBJ_ARRAY, PRIM_ARRAY, HeapGraph,
                         build_field_layouts, field_bytes)
from hprof_hist import (CLASS_DUMP, INSTANCE_DUMP, OBJECT_ARRAY_DUMP,
                        PRIM_SIZES, field_size, scan_top_level, skip_root, u32_at)
from hprof_referrers import collect_layouts, read_id

PRIMITIVE_ARRAY_DUMP = 0x23
PRIM_NAMES = {4: 'boolean', 5: 'char', 6: 'float', 7: 'double',
              8: 'byte', 9: 'short', 10: 'int', 11: 'long'}
MAX_STRING_PREVIEW = 120


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', required=True, help='path to the .hprof file')
    parser.add_argument('--id', required=True,
                        help='object id, e.g. obj@1a2b3c or 0x1a2b3c')
    parser.add_argument('--limit', type=int, default=40,
                        help='array elements / referrer rows printed (default: 40)')
    parser.add_argument('--referrers', action='store_true',
                        help='also aggregate incoming references (extra pass)')
    parser.add_argument('--path', action='store_true',
                        help='also print the shortest path from a GC root (builds the object graph)')
    parser.add_argument('--mapping', default=None,
                        help='R8/ProGuard mapping.txt to deobfuscate class names')
    return parser.parse_args(argv)


def parse_oid(text):
    value = text.strip()
    for prefix in ('obj@', '0x'):
        if value.startswith(prefix):
            value = value[len(prefix):]
    return int(value, 16)


def format_primitive(t, raw):
    if t == 4 and raw:
        return str(bool(raw[0]))
    if t == 5 and len(raw) >= 2:
        return repr(chr(struct.unpack('>H', raw[:2])[0]))
    if t == 6 and len(raw) >= 4:
        return str(struct.unpack('>f', raw[:4])[0])
    if t == 7 and len(raw) >= 8:
        return str(struct.unpack('>d', raw[:8])[0])
    if t == 8 and raw:
        return str(struct.unpack('>b', raw[:1])[0])
    if t == 9 and len(raw) >= 2:
        return str(struct.unpack('>h', raw[:2])[0])
    if t == 10 and len(raw) >= 4:
        return str(struct.unpack('>i', raw[:4])[0])
    if t == 11 and len(raw) >= 8:
        return str(struct.unpack('>q', raw[:8])[0])
    return raw.hex()


class Dump:
    def __init__(self, path):
        with open(path, 'rb') as f:
            self.data = f.read()
        if self.data[:18] != b'JAVA PROFILE 1.0.3' or self.data[18] != 0:
            sys.exit('not an HPROF file')
        self.id_size = u32_at(self.data, 19)
        if self.id_size not in (4, 8):
            sys.exit(f'unsupported id size: {self.id_size}')
        self.strings, self.load_classes, self.spans, _n = scan_top_level(
            self.data, self.id_size)
        raw, _skipped = collect_layouts(self.data, self.spans, self.id_size, self.strings)
        self.layouts = build_field_layouts(raw, self.id_size)
        self._string_cid = self._find_string_class()
        self._value_off = self._find_value_offset()

    # --- names ----------------------------------------------------------
    def raw_class_name(self, cid):
        nid = self.load_classes.get(cid)
        name = self.strings.get(nid, f'?id={cid}') if nid is not None else f'?class={cid}'
        return name.replace('/', '.')

    def class_name(self, cid, mapping=None):
        name = self.raw_class_name(cid)
        return mapping.label(name) if mapping is not None else name

    def record_name(self, record, mapping=None):
        kind, cid, _base, _count = record
        if kind == PRIM_ARRAY:
            return f'{PRIM_NAMES.get(cid, cid)}[]'
        return self.class_name(cid, mapping)

    def field_name(self, cid, nid, mapping=None):
        field = self.strings.get(nid, '?')
        if mapping is None:
            return field
        return mapping.field_name(mapping.class_name(self.raw_class_name(cid)), field)

    # --- java.lang.String ----------------------------------------------
    def _find_string_class(self):
        for cid, nid in self.load_classes.items():
            if self.strings.get(nid) in ('java/lang/String', 'java.lang.String'):
                return cid
        return None

    def _find_value_offset(self):
        layout = self.layouts.get(self._string_cid) if self._string_cid is not None else None
        for off, nid, t in (layout or []):
            if t == 2 and self.strings.get(nid) == 'value':
                return off
        return None

    def string_text(self, oid, record):
        """Text of a java.lang.String instance, or None."""
        if self._value_off is None or record is None or record[0] != INSTANCE:
            return None
        _kind, cid, base, _count = record
        if cid != self._string_cid:
            return None
        data, ids = self.data, self.id_size
        array_oid = read_id(data, base + self._value_off, ids)
        arr = self.resolve({array_oid}).get(array_oid)
        if arr is None:
            return None
        _k, _c, start, cnt = arr
        raw = data[start:start + cnt]
        # ART stores Latin-1/UTF-8 as bytes and UTF-16 with zero high bytes.
        if cnt > 4 and raw[1::2].count(0) > len(raw[1::2]) * 0.8:
            return raw.decode('utf-16-le', 'replace')
        return raw.decode('utf-8', 'replace')

    # --- record walking -------------------------------------------------
    def _iter_records(self):
        data, ids = self.data, self.id_size
        for body, bend in self.spans:
            p = body
            while p < bend:
                sub = data[p]
                if sub == INSTANCE_DUMP:
                    q = p + 1
                    oid = read_id(data, q, ids)
                    q += ids + 4
                    cid = read_id(data, q, ids)
                    q += ids
                    size = u32_at(data, q)
                    yield INSTANCE, oid, cid, q + 4, size
                    p = q + 4 + size
                elif sub == OBJECT_ARRAY_DUMP:
                    q = p + 1
                    oid = read_id(data, q, ids)
                    q += ids + 4
                    cnt = u32_at(data, q)
                    q += 4
                    cid = read_id(data, q, ids)
                    q += ids
                    yield OBJ_ARRAY, oid, cid, q, cnt
                    p = q + cnt * ids
                elif sub == PRIMITIVE_ARRAY_DUMP:
                    q = p + 1
                    oid = read_id(data, q, ids)
                    q += ids + 4
                    cnt = u32_at(data, q)
                    q += 4
                    t = data[q]
                    q += 1
                    yield PRIM_ARRAY, oid, t, q, cnt
                    p = q + cnt * PRIM_SIZES.get(t, 1)
                elif sub == CLASS_DUMP:
                    q = p + 1 + ids + 4 + ids * 4 + ids * 2 + 4
                    ncp = struct.unpack_from('>H', data, q)[0]
                    q += 2
                    for _ in range(ncp):
                        q += 2
                        t = data[q]
                        q += 1
                        q += field_size(t, ids)
                    nsf = struct.unpack_from('>H', data, q)[0]
                    q += 2
                    for _ in range(nsf):
                        q += ids
                        t = data[q]
                        q += 1
                        q += field_size(t, ids)
                    nif = struct.unpack_from('>H', data, q)[0]
                    p = q + 2 + nif * (ids + 1)
                else:
                    nxt = skip_root(data, p, bend, ids)
                    if nxt < 0:
                        break
                    p = nxt

    def resolve(self, wanted):
        """(kind, class id, field base, size/count) for each wanted object id."""
        found = {}
        remaining = set(wanted)
        if not remaining:
            return found
        for kind, oid, cid, base, count in self._iter_records():
            if oid in remaining:
                found[oid] = (kind, cid, base, count)
                remaining.discard(oid)
                if not remaining:
                    break
        return found


def main(argv=None):
    args = parse_args(argv)
    mapping = hprof_mapping.load(args.mapping)
    dump = Dump(args.db)
    data, ids = dump.data, dump.id_size
    oid = parse_oid(args.id)

    record = dump.resolve({oid}).get(oid)
    if record is None:
        sys.exit(f'object obj@{oid:x} not found in {args.db}')
    kind, cid, base, count = record

    def describe(target, resolved):
        """`obj@id Class String='...'` for a reference target."""
        rec = resolved.get(target)
        if rec is None:
            return f'obj@{target:x} (not in dump)'
        text = dump.string_text(target, rec)
        detail = f' String={text[:MAX_STRING_PREVIEW]!r}' if text is not None else ''
        return f'obj@{target:x} {dump.record_name(rec, mapping)}{detail}'

    if kind == PRIM_ARRAY:
        print(f'obj@{oid:x} {PRIM_NAMES.get(cid, cid)}[] length={count}')
        esize = PRIM_SIZES.get(cid, 1)
        values = [format_primitive(cid, data[base + i * esize:base + (i + 1) * esize])
                  for i in range(min(count, args.limit))]
        print('  ' + ', '.join(values) + (' ...' if count > args.limit else ''))

    elif kind == OBJ_ARRAY:
        print(f'obj@{oid:x} {dump.class_name(cid, mapping)} array length={count}')
        shown = min(count, args.limit)
        targets = [read_id(data, base + i * ids, ids) for i in range(shown)]
        resolved = dump.resolve({t for t in targets if t})
        for i, target in enumerate(targets):
            if not target:
                print(f'  [{i}] null')
            else:
                print(f'  [{i}] {describe(target, resolved)}')
        if count > shown:
            print(f'  ... {count - shown} more')

    else:
        print(f'obj@{oid:x} {dump.class_name(cid, mapping)} shallow={count}')
        layout = dump.layouts.get(cid) or []
        ref_targets = {}
        for off, _nid, t in layout:
            if t == 2 and off + ids <= count:
                target = read_id(data, base + off, ids)
                if target:
                    ref_targets[off] = target
        resolved = dump.resolve(set(ref_targets.values()))
        for off, nid, t in layout:
            field = dump.field_name(cid, nid, mapping)
            if t == 2:
                target = ref_targets.get(off)
                if not target:
                    print(f'  +{off:4d} {field} ref = null')
                else:
                    print(f'  +{off:4d} {field} ref -> {describe(target, resolved)}')
            else:
                value = format_primitive(t, data[base + off:base + off + field_bytes(t, ids)])
                print(f'  +{off:4d} {field} {PRIM_NAMES.get(t, t)} = {value}')

    if args.referrers:
        counts = defaultdict(int)
        examples = {}
        for kind2, o, cid2, base2, count2 in dump._iter_records():
            if kind2 == INSTANCE:
                for off, nid, t in dump.layouts.get(cid2) or []:
                    if t != 2 or off + ids > count2:
                        continue
                    if read_id(data, base2 + off, ids) != oid:
                        continue
                    key = ('field', cid2, nid)
                    counts[key] += 1
                    examples.setdefault(key, o)
            elif kind2 == OBJ_ARRAY:
                for i in range(count2):
                    if read_id(data, base2 + i * ids, ids) == oid:
                        key = ('array', cid2, i)
                        counts[key] += 1
                        examples.setdefault(key, o)
        print(f'\n{sum(counts.values())} incoming references:')
        for key, n in sorted(counts.items(), key=lambda kv: -kv[1]):
            where, referrer_cid, detail = key
            referrer = examples[key]
            if where == 'array':
                label = f'[{detail}]'
            else:
                label = '.' + dump.field_name(referrer_cid, detail, mapping)
            print(f'  {n:5d}  {dump.class_name(referrer_cid, mapping)} (obj@{referrer:x}){label}')

    if args.path:
        graph = HeapGraph(data, ids, dump.strings, dump.load_classes, dump.spans)
        graph.build(dump.layouts)
        graph.reach(dump.layouts)
        chain = graph.path(oid)
        if chain is None:
            print(f'\nobj@{oid:x}: not found')
        elif not chain:
            print(f'\nobj@{oid:x}: UNREACHABLE (garbage, no GC root)')
        else:
            print(f'\nobj@{oid:x}: reachable, {len(chain) - 1} hops from a GC root')
            for idx, label in chain:
                print(f'  -> {graph.class_name(graph.cid[idx], mapping)}{label}')


if __name__ == '__main__':
    main()
