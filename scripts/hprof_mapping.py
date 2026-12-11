#!/usr/bin/env python3
"""R8 / ProGuard `mapping.txt` support for the hprof analyzers.

Minified (release/beta/benchmark) builds rename every shrunk class, so an
obfuscated heap dump shows `zl`, `i7` or `a31` instead of the app's classes.
Feeding `--mapping mapping.txt` to the hprof scripts prints the original names
and lets `--target` / `--filter` match them.

The file format is line based:

    com.example.Foo -> a:
        int count -> b
        java.lang.String name -> c
        12:34:void run(int) -> d

Only class and field entries are kept (methods are irrelevant for heap
analysis). Class names are stored with dots; the hprof scripts pass names with
slashes or dots and both are accepted.

Note: ART writes 32-bit string ids even for 64-bit id sizes, so string ids can
collide and a class/field name may resolve to an unrelated string. Mapping is
purely textual, so a collision simply stays unmapped.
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

import re

_CLASS_LINE = re.compile(r'^(\S+) -> (\S+):$')
_FIELD_LINE = re.compile(r'^(?:[\w.$\[\]]+)\s+(\S+)\s+->\s+(\S+)$')
# Method entry (`12:34:void com.example.Foo.run(int):12:34 -> a`), whose owner
# is only recoverable from the qualified name in front of the argument list.
_METHOD_NAME = re.compile(r'([\w.$]+)\.[\w$<>]+\(')


def dotted(name):
    """Normalize a class name from either hprof (`a/b/C`) or mapping (`a.b.C`)."""
    return name.replace('/', '.')


def simple_name(name):
    """Class name without its package (nested classes keep their `$` suffix)."""
    return dotted(name).rsplit('.', 1)[-1]


class Mapping:
    """Bidirectional class map plus per-class field names."""

    def __init__(self, classes, fields, members=None):
        self.classes = classes            # obfuscated -> original
        self.fields = fields              # (original class, obf field) -> original field
        # original class -> owners of fields/methods kept in its block; R8
        # horizontal class merging leaves merged-in members fully qualified here
        self.members = members or {}
        self._original = {v: k for k, v in classes.items()}

    @classmethod
    def load(cls, path):
        classes = {}
        fields = {}
        members = {}
        original_class = None
        with open(path, encoding='utf-8', errors='replace') as f:
            for line in f:
                if not line.strip() or line.startswith('#'):
                    continue
                if line[0] not in ' \t':
                    m = _CLASS_LINE.match(line.rstrip('\n'))
                    if m:
                        original_class = m.group(1)
                        classes[m.group(2)] = original_class
                    else:
                        original_class = None
                    continue
                if original_class is None:
                    continue
                m = _FIELD_LINE.match(line.strip())
                if not m:  # method entry (`12:34:void run(int) -> d`)
                    owner = _METHOD_NAME.search(line)
                    if owner:
                        members.setdefault(original_class, set()).add(owner.group(1))
                    continue
                name, obf = m.group(1), m.group(2)
                fields[(original_class, obf)] = name
                if '.' in name:
                    members.setdefault(original_class, set()).add(name.rsplit('.', 1)[0])
        return cls(classes, fields, members)

    def class_name(self, name):
        """Original name for an obfuscated class name (either separator)."""
        return self.classes.get(dotted(name), dotted(name))

    def field_name(self, original_class, field):
        """Original field name, or the field as-is when it is not mapped."""
        if original_class is None:
            return field
        return self.fields.get((original_class, field), field)

    def obfuscated(self, original_class):
        """Obfuscated name for an original class name (None when not shrunk)."""
        return self._original.get(original_class)

    def merged_owners(self, original_class):
        """Classes R8 merged into `original_class`, from qualified members.

        Horizontal class merging keeps one class as the runtime host and merges
        the others into it. Their fields and methods stay in the host's mapping
        block with the original owner as a name prefix
        (`Owner.field -> a`, `Owner.run() -> b`), which is the only place the
        mapping preserves the information.
        """
        host = simple_name(original_class)
        # The host's own members carry a simple-name prefix, merged-in classes a
        # fully qualified one, so compare simple names.
        return {owner for owner in self.members.get(original_class, ())
                if simple_name(owner) != host}

    def merged_field_owners(self, original_class):
        """Subset of `merged_owners` that contributed at least one field.

        A merged-in class with fields is almost certainly a real data class,
        while a class that only left method entries may just have been a
        superclass of the host, so these are the more informative names.
        """
        host = simple_name(original_class)
        return {owner for (cls, _obf), name in self.fields.items()
                if cls == original_class and '.' in name
                for owner in (name.rsplit('.', 1)[0],)
                if simple_name(owner) != host}

    def class_id_field(self, original_class):
        """Original name of the `$r8$classId` field of a merged class."""
        for (cls, _obf), name in self.fields.items():
            if cls == original_class and name.endswith('$r8$classId'):
                return name
        return None

    def label(self, name):
        """`original (obf)` for shrunk classes, plain name otherwise."""
        original = self.class_name(name)
        raw = dotted(name)
        return original if original == raw else f'{original} [{raw}]'


def load(path):
    """Return a Mapping for `path`, or None when no path was given."""
    return Mapping.load(path) if path else None
