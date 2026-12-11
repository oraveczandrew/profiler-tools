"""Self-tests for the object-level hprof helpers.

Covers the R8 mapping parser and the three object-level scripts
(`hprof_reach.py`, `hprof_object.py`, `hprof_strings.py`) against a tiny
hand-crafted HPROF fixture: a root -> Node -> Leaf chain, plus an orphan Leaf
and a String with a byte[] payload. No capture needed.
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

import importlib.util
import os
import struct
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
SCRIPTS_DIR = os.path.join(REPO, 'scripts')
_TMP = tempfile.TemporaryDirectory(prefix='hprof-tools-test-')
HPROF_PATH = os.path.join(_TMP.name, 'hprof-tools-test.hprof')
WEAK_HPROF_PATH = os.path.join(_TMP.name, 'hprof-tools-weak.hprof')
MAPPING_PATH = os.path.join(_TMP.name, 'mapping.txt')
MAPPING_OBF_PATH = os.path.join(_TMP.name, 'mapping-obf.txt')


def rec(tag, body):
    return struct.pack('>BII', tag, 0, len(body)) + body


def sid(v):
    return struct.pack('>I', v)


def class_dump(cid, isize, fields=(), statics=(), super_id=0):
    """fields = [(name id, type tag)], statics = [(name id, type tag, value)]."""
    body = sid(cid) + struct.pack('>I', 0) + sid(super_id) + sid(0) * 3 + sid(0) * 2
    body += struct.pack('>I', isize)
    body += struct.pack('>H', 0)  # constant pool
    body += struct.pack('>H', len(statics))
    for nid, t, value in statics:
        body += sid(nid) + bytes([t]) + sid(value)
    body += struct.pack('>H', len(fields))
    for nid, t in fields:
        body += sid(nid) + bytes([t])
    return b'\x20' + body


def inst(obj, cid, payload):
    return (b'\x21' + sid(obj) + struct.pack('>I', 0) + sid(cid)
            + struct.pack('>I', len(payload)) + payload)


def prim(obj, etype, elements):
    return (b'\x23' + sid(obj) + struct.pack('>I', 0)
            + struct.pack('>I', len(elements)) + bytes([etype]) + bytes(elements))


def root_jni_global(obj):
    return b'\x01' + sid(obj) + sid(0)


def build_hprof():
    blob = bytearray()
    blob += b'JAVA PROFILE 1.0.3\x00'
    blob += struct.pack('>I', 4)
    blob += struct.pack('>Q', 0)
    names = {
        1: b'com/ex/Node', 2: b'com/ex/Leaf', 3: b'java/lang/String',
        4: b'next', 5: b'size', 6: b'value', 7: b'root',
    }
    for nid, text in names.items():
        blob += rec(0x01, sid(nid) + text)
    blob += rec(0x02, struct.pack('>I', 1) + sid(100) + struct.pack('>I', 0) + sid(1))
    blob += rec(0x02, struct.pack('>I', 2) + sid(200) + struct.pack('>I', 0) + sid(2))
    blob += rec(0x02, struct.pack('>I', 3) + sid(300) + struct.pack('>I', 0) + sid(3))

    segment = b''
    segment += root_jni_global(1001)  # only Node 1001 is rooted
    segment += class_dump(100, 4, fields=[(4, 2)], statics=[(7, 2, 3001)])
    segment += class_dump(200, 4, fields=[(5, 10)])
    segment += class_dump(300, 4, fields=[(6, 2)])
    segment += inst(1001, 100, sid(2001))            # Node.next = Leaf
    segment += inst(2001, 200, struct.pack('>i', 42))
    segment += inst(2002, 200, struct.pack('>i', 7))  # orphan
    segment += inst(3001, 300, sid(4001))            # String.value = byte[]
    segment += prim(4001, 8, b'hello')
    blob += rec(0x0C, segment)
    return bytes(blob)


def build_weak_hprof():
    """Root -> WeakRef -> (referent) Target, i.e. retention through a weak ref."""
    blob = bytearray()
    blob += b'JAVA PROFILE 1.0.3\x00'
    blob += struct.pack('>I', 4)
    blob += struct.pack('>Q', 0)
    names = {
        11: b'java/lang/ref/Reference', 12: b'com/ex/WeakRef',
        13: b'com/ex/Target', 14: b'referent',
    }
    for nid, text in names.items():
        blob += rec(0x01, sid(nid) + text)
    for serial, (cid, nid) in enumerate(((410, 11), (420, 12), (430, 13)), start=1):
        blob += rec(0x02, struct.pack('>I', serial) + sid(cid) + struct.pack('>I', 0) + sid(nid))

    segment = b''
    segment += root_jni_global(5001)
    segment += class_dump(410, 4, fields=[(14, 2)])
    segment += class_dump(420, 4, super_id=410)
    segment += class_dump(430, 4)
    segment += inst(5001, 420, sid(6001))   # WeakRef.referent = Target
    segment += inst(6001, 430, b'')
    blob += rec(0x0C, segment)
    return bytes(blob)


def build_mapping():
    return (
        '# comment\n'
        'com.ex.Node -> a:\n'
        '    int size -> b\n'
        '    12:34:void run(int) -> c\n'
        'com.ex.Leaf -> d:\n'
    )


def build_obf_mapping():
    """Mapping whose obfuscated side is the fixture's (already original) name."""
    return (
        'my.real.Node -> com.ex.Node:\n'
        '    int successor -> next\n'
        'my.real.Leaf -> com.ex.Leaf:\n'
    )


def run(script, *args, db=HPROF_PATH):
    return subprocess.run(
        [sys.executable, os.path.join(SCRIPTS_DIR, script), '--db', db, *args],
        cwd=REPO, capture_output=True, text=True, timeout=600)


def load_mapping_module():
    spec = importlib.util.spec_from_file_location(
        'hprof_mapping', os.path.join(SCRIPTS_DIR, 'hprof_mapping.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class MappingTest(unittest.TestCase):
    def test_parse(self):
        mod = load_mapping_module()
        with open(MAPPING_PATH, 'w', encoding='utf-8') as f:
            f.write(build_mapping())
        with open(MAPPING_OBF_PATH, 'w', encoding='utf-8') as f:
            f.write(build_obf_mapping())
        mapping = mod.Mapping.load(MAPPING_PATH)
        self.assertEqual(mapping.class_name('a'), 'com.ex.Node')
        self.assertEqual(mapping.class_name('d'), 'com.ex.Leaf')
        self.assertEqual(mapping.class_name('untouched.Class'), 'untouched.Class')
        self.assertEqual(mapping.field_name('com.ex.Node', 'b'), 'size')
        self.assertEqual(mapping.field_name('com.ex.Node', 'zz'), 'zz')
        self.assertEqual(mapping.obfuscated('com.ex.Node'), 'a')
        self.assertEqual(mapping.label('a'), 'com.ex.Node [a]')
        self.assertEqual(mapping.label('d'), 'com.ex.Leaf [d]')

    def test_merged_owners(self):
        mod = load_mapping_module()
        with open(MAPPING_PATH, 'w', encoding='utf-8') as f:
            f.write(
                'com.ex.Host -> h:\n'
                '    byte com.ex.Host.$r8$classId -> a\n'
                '    int com.ex.Merged.count -> b\n'
                '    1:2:void com.ex.Host.run():1:2 -> c\n'
                '    3:4:void com.ex.Other.method(int):3:4 -> d\n')
        mapping = mod.Mapping.load(MAPPING_PATH)
        # The host's own members use a simple name, merged-in ones are
        # qualified; only the latter are reported.
        self.assertEqual(mapping.merged_owners('com.ex.Host'),
                         {'com.ex.Merged', 'com.ex.Other'})
        self.assertEqual(mapping.merged_owners('com.ex.Unknown'), set())
        # `com.ex.Other` only left a method behind, so it is not a field owner.
        self.assertEqual(mapping.merged_field_owners('com.ex.Host'),
                         {'com.ex.Merged'})


class ReachTest(unittest.TestCase):
    def test_live_and_garbage(self):
        proc = run('hprof_reach.py', '--path', 'obj@7d1')  # 2001 = 0x7d1
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = proc.stdout
        # 5 objects: Node 1001, Leaves 2001/2002, String 3001, byte[] 4001.
        self.assertIn('objects: 5', out)
        self.assertIn('reachable: 4 objects, 17 bytes', out)
        self.assertIn('garbage:   1 objects, 4 bytes', out)
        self.assertIn('reachable, 1 hops from a GC root', out)

    def test_strong_only_skips_weak_referents(self):
        default = run('hprof_reach.py', db=WEAK_HPROF_PATH)
        self.assertEqual(default.returncode, 0, default.stderr)
        self.assertIn('reachable: 2 objects', default.stdout)
        self.assertIn('garbage:   0 objects', default.stdout)

        strong = run('hprof_reach.py', '--strong-only', db=WEAK_HPROF_PATH)
        self.assertEqual(strong.returncode, 0, strong.stderr)
        self.assertIn('reachable: 1 objects', strong.stdout)
        self.assertIn('garbage:   1 objects', strong.stdout)

        path = run('hprof_reach.py', '--strong-only', '--path', 'obj@1771',
                   db=WEAK_HPROF_PATH)  # 6001 = 0x1771
        self.assertIn('obj@1771: UNREACHABLE', path.stdout)

    def test_unreachable_object(self):
        proc = run('hprof_reach.py', '--path', 'obj@7d2')  # 2002
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('obj@7d2: UNREACHABLE', proc.stdout)


class ObjectTest(unittest.TestCase):
    def test_instance_fields(self):
        proc = run('hprof_object.py', '--id', 'obj@7d1')
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = proc.stdout
        self.assertIn('com.ex.Leaf', out)
        self.assertIn('size int = 42', out)

    def test_reference_and_string(self):
        proc = run('hprof_object.py', '--id', 'obj@3e9')  # 1001
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = proc.stdout
        self.assertIn('next ref -> obj@7d1', out)

    def test_path_flag(self):
        proc = run('hprof_object.py', '--id', 'obj@7d2', '--path')
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('UNREACHABLE', proc.stdout)

    def test_mapping(self):
        proc = run('hprof_object.py', '--id', 'obj@3e9', '--mapping', MAPPING_OBF_PATH)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('my.real.Node [com.ex.Node]', proc.stdout)
        self.assertIn('successor ref -> obj@7d1 my.real.Leaf', proc.stdout)


class StringsTest(unittest.TestCase):
    def test_payload(self):
        proc = run('hprof_strings.py', '--prefix-len', '5')
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = proc.stdout
        self.assertIn('strings: 1 (payload 5 bytes)', out)
        self.assertIn("'hello'", out)


class HprofToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(HPROF_PATH, 'wb') as f:
            f.write(build_hprof())
        with open(WEAK_HPROF_PATH, 'wb') as f:
            f.write(build_weak_hprof())
        with open(MAPPING_PATH, 'w', encoding='utf-8') as f:
            f.write(build_mapping())
        with open(MAPPING_OBF_PATH, 'w', encoding='utf-8') as f:
            f.write(build_obf_mapping())

    def test_hist_runs(self):
        proc = run('hprof_hist.py')
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('com.ex.Node', proc.stdout)


if __name__ == '__main__':
    unittest.main()
