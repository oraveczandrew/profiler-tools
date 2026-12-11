#!/usr/bin/env python3
"""Object graph + GC-root reachability for ART `.hprof` dumps.

Shared by `hprof_reach.py` and `hprof_object.py`. Builds the same graph ART's
collector sees - instance fields, object array elements and class statics -
seeds a BFS from every GC root record (plus class statics, which live on class
objects that are always reachable), and keeps the BFS parent of every object so
a shortest retention path can be printed.

The graph costs ~40 bytes per object (index dict + five int arrays), so a 100 MB
dump with 1.4 M objects needs a few hundred MB of RAM and ~10 s to build.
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

import struct
from array import array
from collections import deque

from hprof_hist import (CLASS_DUMP, INSTANCE_DUMP, OBJECT_ARRAY_DUMP,
                        PRIM_SIZES, field_size, skip_root, u32_at)
from hprof_referrers import read_id

PRIMITIVE_ARRAY_DUMP = 0x23

# GC root sub-records as understood by skip_root(); every one of them starts
# with the rooted object id except HEAP_DUMP_INFO (0xFE), which carries a heap
# name string instead.
ROOT_TAGS = {0xFF, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
             0x89, 0x8B, 0x8D, 0x8E}

INSTANCE = 0
OBJ_ARRAY = 1
PRIM_ARRAY = 2

# Reference classes are detected by walking CLASS_DUMP's super chain up to
# `java.lang.ref.Reference`, so `java.util.WeakHashMap$Entry` and similar
# subclasses are covered too. Their `referent` (and the internal GC bookkeeping
# fields) must
# not be followed when only *strong* retention is interesting: the collector
# clears them, so an object reachable only through them is collectable.
# Objects pending finalization are treated the same way: their reference is
# dropped after the next collection cycle, so a `FinalizerReference` must not be
# the explanation for a leak.
WEAK_REFERENCE_NAMES = frozenset({
    'sun.misc.Cleaner',
    'java.lang.ref.CleanerImpl$PhantomCleanableRef',
})
WEAK_FIELD_NAMES = frozenset({
    'referent', 'discovered', 'queue', 'queueNext',  # java.lang.ref.Reference
    'prev', 'next', 'zombie',                        # FinalizerReference list
    'cleaner', 'list', 'thunk',                      # sun.misc.Cleaner
})


def field_bytes(t, id_size):
    return id_size if t == 2 else PRIM_SIZES.get(t, 4)


def build_field_layouts(raw, id_size):
    """Full field list per class as (offset, name id, type tag), own fields first.

    Same order as `hprof_referrers.full_layouts` (subclass fields first, then
    the superclass block), but primitives are kept so an object can be dumped
    field by field.
    """
    memo = {}

    def build(cid, seen):
        if cid in memo:
            return memo[cid]
        entry = raw.get(cid)
        if entry is None or cid in seen:
            memo[cid] = []
            return memo[cid]
        seen = seen | {cid}
        super_id, own, _statics = entry
        fields = []
        off = 0
        for nid, t in own:
            fields.append((off, nid, t))
            off += field_bytes(t, id_size)
        if super_id in raw:
            super_fields = build(super_id, seen)
            for s_off, s_nid, s_t in super_fields:
                fields.append((off + s_off, s_nid, s_t))
            off += sum(field_bytes(t, id_size) for _o, _n, t in super_fields)
        memo[cid] = fields
        return memo[cid]

    return {cid: build(cid, frozenset()) for cid in raw}


class HeapGraph:
    """Indexed object graph with BFS reachability from GC roots."""

    def __init__(self, data, id_size, strings, load_classes, spans):
        self.data = data
        self.id_size = id_size
        self.strings = strings
        self.load_classes = load_classes
        self.spans = spans
        self.index = {}
        self.oid = array('I')
        self.kind = array('b')
        self.cid = array('i')
        self.base = array('Q')
        self.count = array('Q')
        self.size = array('Q')
        self.roots = set()
        self._weak_classes = None
        self.super_of = {}
        self._built = False
        self.parent = None
        self.parent_field = None
        self.seen = None

    # --- indexing -------------------------------------------------------
    def class_name(self, cid, mapping=None):
        nid = self.load_classes.get(cid)
        name = self.strings.get(nid, f'?id={cid}') if nid is not None else f'?class={cid}'
        name = name.replace('/', '.')
        return mapping.label(name) if mapping is not None else name

    def _add(self, oid, kind, cid, base, count):
        idx = len(self.kind)
        self.index[oid] = idx
        self.oid.append(oid)
        self.kind.append(kind)
        self.cid.append(cid if cid < 2 ** 31 else -1)
        self.base.append(base)
        self.count.append(count)
        if kind == INSTANCE:
            self.size.append(count)
        elif kind == OBJ_ARRAY:
            self.size.append(count * self.id_size)
        else:
            self.size.append(count * PRIM_SIZES.get(cid, 1))

    def build(self, layouts):
        """Index every object and collect the GC root ids."""
        data, ids = self.data, self.id_size
        roots = self.roots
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
                    self._add(oid, INSTANCE, cid, q + 4, size)
                    p = q + 4 + size
                elif sub == OBJECT_ARRAY_DUMP:
                    q = p + 1
                    oid = read_id(data, q, ids)
                    q += ids + 4
                    cnt = u32_at(data, q)
                    q += 4
                    cid = read_id(data, q, ids)
                    q += ids
                    self._add(oid, OBJ_ARRAY, cid, q, cnt)
                    p = q + cnt * ids
                elif sub == PRIMITIVE_ARRAY_DUMP:
                    q = p + 1
                    oid = read_id(data, q, ids)
                    q += ids + 4
                    cnt = u32_at(data, q)
                    q += 4
                    t = data[q]
                    q += 1
                    self._add(oid, PRIM_ARRAY, t, q, cnt)
                    p = q + cnt * PRIM_SIZES.get(t, 1)
                elif sub == CLASS_DUMP:
                    q = p + 1
                    cid = read_id(data, q, ids)
                    roots.add(cid)
                    self.super_of[cid] = read_id(data, p + 1 + ids + 4, ids)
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
                        nid = read_id(data, q, ids)
                        q += ids
                        t = data[q]
                        q += 1
                        if t == 2:
                            v = read_id(data, q, ids)
                            if v and not self.strings.get(nid, '').startswith('$class$'):
                                roots.add(v)
                        q += field_size(t, ids)
                    nif = struct.unpack_from('>H', data, q)[0]
                    p = q + 2 + nif * (ids + 1)
                else:
                    if sub in ROOT_TAGS:
                        roots.add(read_id(data, p + 1, ids))
                    nxt = skip_root(data, p, bend, ids)
                    if nxt < 0:
                        break
                    p = nxt
        self._built = True
        return self

    def _class_raw_name(self, cid):
        nid = self.load_classes.get(cid)
        return self.strings.get(nid, '').replace('/', '.') if nid is not None else ''

    def is_weak_reference_class(self, cid):
        """True for `java.lang.ref.Reference` subclasses (weak/soft/phantom)."""
        if self._weak_classes is None:
            self._weak_classes = {}
        known = self._weak_classes.get(cid)
        if known is None:
            seen = set()
            known = False
            walk = cid
            while walk and walk != 0 and walk not in seen:
                seen.add(walk)
                name = self._class_raw_name(walk)
                if name == 'java.lang.ref.Reference' or name in WEAK_REFERENCE_NAMES:
                    known = True
                    break
                walk = self.super_of.get(walk, 0)
            self._weak_classes[cid] = known
        return known

    def _edges(self, layouts, strong_only=False):
        """Two-pass CSR build: (start, adjacency) over object indexes."""
        data, ids = self.data, self.id_size
        index = self.index

        def emit(on_edge):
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
                        q += 4
                        me = index.get(oid)
                        lay = layouts.get(cid)
                        if me is not None and lay:
                            weak_class = strong_only and self.is_weak_reference_class(cid)
                            for off, _nid, t in lay:
                                if t != 2 or off + ids > size:
                                    continue
                                if weak_class \
                                        and self.strings.get(_nid, '') in WEAK_FIELD_NAMES:
                                    continue
                                v = read_id(data, q + off, ids)
                                target = index.get(v) if v else None
                                if target is not None:
                                    on_edge(me, target)
                        p = q + size
                    elif sub == OBJECT_ARRAY_DUMP:
                        q = p + 1
                        oid = read_id(data, q, ids)
                        q += ids + 4
                        cnt = u32_at(data, q)
                        q += 4 + ids
                        me = index.get(oid)
                        if me is not None:
                            for i in range(cnt):
                                v = read_id(data, q + i * ids, ids)
                                target = index.get(v) if v else None
                                if target is not None:
                                    on_edge(me, target)
                        p = q + cnt * ids
                    elif sub == PRIMITIVE_ARRAY_DUMP:
                        q = p + 1 + ids + 4
                        cnt = u32_at(data, q)
                        q += 4
                        p = q + 1 + cnt * PRIM_SIZES.get(data[q], 1)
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
                        cid = read_id(data, p + 1, ids)
                        me = index.get(cid)
                        for _ in range(nsf):
                            nid = read_id(data, q, ids)
                            q += ids
                            t = data[q]
                            q += 1
                            if t == 2:
                                v = read_id(data, q, ids)
                                if v and not self.strings.get(nid, '').startswith('$class$'):
                                    target = index.get(v)
                                    if target is not None and me is not None:
                                        on_edge(me, target)
                            q += field_size(t, ids)
                        nif = struct.unpack_from('>H', data, q)[0]
                        p = q + 2 + nif * (ids + 1)
                    else:
                        nxt = skip_root(data, p, bend, ids)
                        if nxt < 0:
                            break
                        p = nxt

        n = len(self.kind)
        degree = array('i', bytes(4 * (n + 1)))
        emit(lambda s, t: degree.__setitem__(s + 1, degree[s + 1] + 1))
        for i in range(n):
            degree[i + 1] += degree[i]
        fill = array('i', degree[:n])
        adj = array('i', bytes(4 * degree[n]))
        emit(lambda s, t: (adj.__setitem__(fill[s], t),
                           fill.__setitem__(s, fill[s] + 1)))
        return degree, adj

    def reach(self, layouts, strong_only=False):
        """BFS from every GC root; fills `seen` and the parent arrays.

        With `strong_only` the `referent`/`prev`/`next` bookkeeping fields of
        weak, soft and phantom references and of `sun.misc.Cleaner` are not
        followed, so the result matches what a real GC could not reclaim.
        """
        if not self._built:
            self.build(layouts)
        degree, adj = self._edges(layouts, strong_only=strong_only)
        n = len(self.kind)
        seen = bytearray(n)
        parent = array('i', bytes(4 * n))
        for i in range(n):
            parent[i] = -1
        queue = deque()
        for root in self.roots:
            i = self.index.get(root)
            if i is not None and not seen[i]:
                seen[i] = 1
                queue.append(i)
        while queue:
            i = queue.popleft()
            for j in range(degree[i], degree[i + 1]):
                t = adj[j]
                if not seen[t]:
                    seen[t] = 1
                    parent[t] = i
                    queue.append(t)
        self.seen = seen
        self.parent = parent
        self._layouts = layouts
        return seen

    # --- reporting ------------------------------------------------------
    def shallow(self, i):
        return self.size[i]

    def live_bytes(self):
        return sum(s for i, s in enumerate(self.size) if self.seen[i])

    def edge_label(self, parent, child):
        """Field / array slot of `parent` that references `child`, or ''."""
        data, ids = self.data, self.id_size
        child_oid = self.oid[child] if child < len(self.oid) else None
        if child_oid is None:
            return ''
        if self.kind[parent] == OBJ_ARRAY:
            base, cnt = self.base[parent], self.count[parent]
            for i in range(cnt):
                if read_id(data, base + i * ids, ids) == child_oid:
                    return f'[{i}]'
            return ''
        if self.kind[parent] != INSTANCE:
            return ''
        layout = self._layouts.get(self.cid[parent]) if self._layouts else None
        if not layout:
            return ''
        base, size = self.base[parent], self.count[parent]
        for off, nid, t in layout:
            if t != 2 or off + ids > size:
                continue
            if read_id(data, base + off, ids) == child_oid:
                return '.' + self.strings.get(nid, '?')
        return ''

    def path(self, oid, mapping=None):
        """Shortest retention path from a GC root to `oid`.

        Returns a list of (object index, label-from-previous-node); the first
        element is a GC root and has an empty label. Empty list = unreachable,
        None = object id not in the dump.
        """
        i = self.index.get(oid)
        if i is None or self.seen is None:
            return None
        if not self.seen[i]:
            return []
        chain = []
        while i != -1:
            chain.append(i)
            i = self.parent[i]
        chain.reverse()
        out = [(chain[0], '')]
        for prev, cur in zip(chain, chain[1:]):
            out.append((cur, self.edge_label(prev, cur)))
        return out

    def format_node(self, i, mapping=None):
        cid = self.cid[i]
        if self.kind[i] == PRIM_ARRAY:
            return f'primitive-array[{cid}]'
        return self.class_name(cid, mapping)
