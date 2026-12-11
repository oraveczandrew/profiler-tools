#!/usr/bin/env python3
"""Live vs. garbage report and retention paths for an ART `.hprof` dump.

`hprof_hist.py` answers "what is on the heap" and `hprof_referrers.py`
answers "who points at this class"; neither can tell whether an object would
actually survive a GC, and the referrer walk stops at "no referrer found"
because class statics are not followed. This script reproduces ART's
reachability: it indexes every object, builds the reference graph (instance
fields, object arrays, class statics), seeds a BFS from every GC root record
and reports

  - live vs. unreachable (garbage) bytes, per class,
  - the shortest retention path from a GC root to any object id.

`--strong-only` additionally skips the `referent` (and the GC bookkeeping) of
weak, soft and phantom references and of `sun.misc.Cleaner`. Those edges exist
in the dump but the collector clears them, so without the flag a big graph can
look retained just because a dead `WeakReference` still carries its referent.
`java.lang.ref.FinalizerReference` stays strong: a pending finalization really
keeps the object alive.

Practically: a dump taken right after `Debug.dumpHprofData()` still contains
garbage, and "island" object graphs that look leaked but are only waiting for
the collector. Anything this script reports as unreachable is *not* a leak.

usage:
    python3 scripts/hprof_reach.py --db capture.hprof [--top 30] \\
        [--path obj@1a2b3c] [--mapping mapping.txt]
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
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hprof_mapping
from hprof_graph import PRIM_ARRAY, HeapGraph, build_field_layouts
from hprof_hist import scan_top_level, u32_at
from hprof_referrers import collect_layouts


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', required=True, help='path to the .hprof file')
    parser.add_argument('--top', type=int, default=30,
                        help='rows per table (default: 30)')
    parser.add_argument('--path', action='append', default=[],
                        help='object id (obj@1a2b3c or hex) to trace to a GC root; repeatable')
    parser.add_argument('--mapping', default=None,
                        help='R8/ProGuard mapping.txt to deobfuscate class names')
    parser.add_argument('--strong-only', action='store_true',
                        help='ignore weak/soft/phantom referents and Cleaner '
                             'bookkeeping, i.e. report only strong retention')
    return parser.parse_args(argv)


def parse_oid(text):
    value = text.strip()
    for prefix in ('obj@', '0x'):
        if value.startswith(prefix):
            value = value[len(prefix):]
    return int(value, 16)


def main(argv=None):
    args = parse_args(argv)
    with open(args.db, 'rb') as f:
        data = f.read()
    if data[:18] != b'JAVA PROFILE 1.0.3' or data[18] != 0:
        sys.exit('not an HPROF file')
    id_size = u32_at(data, 19)
    if id_size not in (4, 8):
        sys.exit(f'unsupported id size: {id_size}')
    mapping = hprof_mapping.load(args.mapping)
    print(f'file size: {len(data)}', flush=True)
    print(f'id size: {id_size}', flush=True)

    strings, load_classes, spans, _n_heap = scan_top_level(data, id_size)
    print(f'heap spans: {len(spans)}', flush=True)

    print('indexing objects...', flush=True)
    raw, _skipped = collect_layouts(data, spans, id_size, strings)
    layouts = build_field_layouts(raw, id_size)

    graph = HeapGraph(data, id_size, strings, load_classes, spans)
    graph.build(layouts)
    n = len(graph.kind)
    print(f'classes: {len(layouts)}, objects: {n}', flush=True)

    print('building graph + BFS from GC roots%s...'
          % (' (strong references only)' if args.strong_only else ''), flush=True)
    graph.reach(layouts, strong_only=args.strong_only)

    live_bytes = dead_bytes = 0
    live_objects = 0
    for i in range(n):
        if graph.seen[i]:
            live_bytes += graph.size[i]
            live_objects += 1
        else:
            dead_bytes += graph.size[i]
    print(f'gc roots: {len(graph.roots)}', flush=True)
    print(f'reachable: {live_objects} objects, {live_bytes} bytes', flush=True)
    print(f'garbage:   {n - live_objects} objects, {dead_bytes} bytes', flush=True)

    # per-class live / garbage aggregation
    agg = defaultdict(lambda: [0, 0, 0, 0])
    for i in range(n):
        cid = graph.cid[i]
        key = ('prim', cid) if graph.kind[i] == PRIM_ARRAY else ('class', cid)
        row = agg[key]
        if graph.seen[i]:
            row[0] += 1
            row[1] += graph.size[i]
        else:
            row[2] += 1
            row[3] += graph.size[i]

    def name_of(key):
        if key[0] == 'prim':
            return f'primitive-array[{key[1]}]'
        return graph.class_name(key[1], mapping)

    dead_rows = sorted(agg.items(), key=lambda kv: -kv[1][3])[:args.top]
    if dead_bytes:
        print(f'\n{"garbage":>10} {"inst":>8}  class', flush=True)
        for key, row in dead_rows:
            if row[3] or row[2]:
                print(f'{row[3]:10d} {row[2]:8d}  {name_of(key)}', flush=True)
    else:
        print('\nno unreachable objects (dump is post-GC)', flush=True)

    live_rows = sorted(agg.items(), key=lambda kv: -kv[1][1])[:args.top]
    print(f'\n{"live":>10} {"inst":>8}  class', flush=True)
    for key, row in live_rows:
        print(f'{row[1]:10d} {row[0]:8d}  {name_of(key)}', flush=True)

    for text in args.path:
        oid = parse_oid(text)
        chain = graph.path(oid)
        if chain is None:
            print(f'\nobj@{oid:x}: not found in the dump', flush=True)
            continue
        if not chain:
            print(f'\nobj@{oid:x}: UNREACHABLE (garbage, no GC root)', flush=True)
            continue
        print(f'\nobj@{oid:x}: reachable, {len(chain) - 1} hops from a GC root', flush=True)
        for idx, label in chain:
            kind = graph.kind[idx]
            if kind == PRIM_ARRAY:
                name = f'primitive-array[{graph.cid[idx]}]'
            else:
                name = graph.class_name(graph.cid[idx], mapping)
            print(f'  -> {name}{label} (obj@{graph.oid[idx]:x}, size {graph.size[idx]})',
                  flush=True)


if __name__ == '__main__':
    main()
