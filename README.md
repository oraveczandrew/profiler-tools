# profiler-tools

Offline analysis toolkit for **Android Studio memory captures (`.asdb`)** —
the allocation-tracking files behind *Profiler → Memory → Record allocations*.

An `.asdb` file is a SQLite database whose `UnifiedEventsTable` holds serialized
`Common.Event` protobufs. This toolkit decodes the two allocation event kinds
without Android Studio:

| Kind | Meaning | Payload |
|------|---------|---------|
| 408 | `MEMORY_ALLOC_CONTEXTS` | classes, methods, encoded stacks, threads |
| 409 | `MEMORY_ALLOC_EVENTS` | per-allocation records (class, size, thread, stack) |

(The event payload lives in the `Common.Event` oneof field numbered like the
kind itself — e.g. field 408 carries the 408 payload.)

## Layout

```
profiler-tools/
  asdbtools/      importable package (proto walker, db access, contexts, runner)
  scripts/        CLI entry points (thin wrappers around asdbtools)
  trace/          ART CPU-trace helpers (numpy; unrelated to .asdb)
  tests/          self-tests (no capture needed)
```

## Requirements

- Python 3.10+ (developed and measured on 3.14; Unix only — the parallel
  runner uses `fork`)
- standard library only for the `.asdb` tools; `numpy` for `trace/`

```bash
pip install -r requirements.txt  # only needed for trace/
```

No installation is needed for the `.asdb` tools: the scripts add their parent
directory to `sys.path`, so run them from anywhere:

```bash
python3 scripts/asdb_top.py --db capture.asdb
```

## Scripts

| Script | Purpose |
|--------|---------|
| `asdb_top.py` | top allocating classes, String-family totals, call sites, threads |
| `asdb_owned.py` | attribute every allocation to its nearest app-owned frame (`--app` markers) |
| `asdb_site.py` | break down everything under one call site (`--target` + `--app` markers) |
| `asdb_chain.py` | show full stacks containing all given frame substrings |
| `asdb_timeline.py` | time-bucketed view: allocations, distinct stacks, concentration, top sites per bucket, repetitive-phase detection |
| `asdb_rollup.py` | group allocations by class, package prefix, thread, or nearest app-owned frame |
| `asdb_compare.py` | exact per-class counts across captures (first = baseline; `--watch` list) |
| `hprof_hist.py` | shallow per-class heap histogram from an ART `.hprof` dump (`--db`, `--top`, `--filter`, `--workers`); with `--mapping` it splits R8-merged classes by `$r8$classId` |
| `hprof_referrers.py` | who holds one class alive: per-class referrer aggregation with example chains toward a GC root (`--db`, `--target`, `--chain`, `--workers`) |
| `hprof_reach.py` | live vs. garbage: GC-root reachability, per-class garbage bytes, shortest path from a root to any object id (`--path obj@1a2b3c`) |
| `hprof_object.py` | one object: fields with values (String text for reference targets), array elements, incoming references, path to root (`--id`, `--referrers`, `--path`) |
| `hprof_strings.py` | decoded `java.lang.String` contents: totals, prefix histogram, longest strings |
| `find_no_jvmfield.py` | static source check: class-level properties without `@JvmField` (`--src <kotlin-src-root>`, `--show-private`) |

Common flags: `--db` (required, repeatable for compare), `--workers N`
(default: CPU count or `$WORKERS`; `1` = serial path through the same code),
`--output`. `--app` (owned, site) and `--watch` (compare) take space-separated values.
The `hprof_*` scripts accept `--mapping mapping.txt` (R8/ProGuard): minified
builds then print original class/field names and match `--filter`/`--target`
against them. With R8 `-classmerging` one runtime class can host several merged
classes, so a histogram row of a few dozen instances may really be thousands of
unrelated objects of another class. `hprof_hist.py` therefore reads the synthetic
`$r8$classId` byte (found through the mapping when R8 renamed it) and prints an
"R8 merged classes" section that splits each such row by its real class, plus
the class names the mapping block shows as merged in. That split needs
`--mapping`; without it the discriminator field is obfuscated and stays hidden.

`hprof_reach.py` and `hprof_object.py --path` rebuild the whole
object graph (a few hundred MB of RAM on a 100 MB dump, ~15 s) because only a
full BFS from the GC roots can separate live objects from pending garbage.

`hprof_reach.py --strong-only` also skips the `referent` (and the internal
list/bookkeeping) fields of every `java.lang.ref.Reference` subclass, i.e.
`WeakReference`, `SoftReference`, `PhantomReference` and `sun.misc.Cleaner`.
Without it a big view/window graph looks retained just because some dead
`WeakReference` - or a `Cleaner` still sitting in libcore's global cleaner
list - carries its referent, and the BFS happily reports that chain as the
shortest retention path. Keep in mind the opposite trap: if a graph survives a
real GC but `--strong-only` calls it unreachable, the holder is on the native
side (a `RenderNode`, a JNI global, a display list) and hprof cannot express
that edge - the Java-visible remainder is the `Cleaner.referent`.

```bash
# single capture, 8 workers
python3 scripts/asdb_owned.py --db before.asdb --app com/example/app MainActivity --workers 8 --output before.txt

# before/after comparison of an optimization
python3 scripts/asdb_compare.py --db before.asdb after.asdb --watch Ljava/lang/String; '[B' --workers 8
```

### Time-resolved analysis

Static top/site reports hide *when* a cost happens. `asdb_timeline.py` buckets
allocations by the row timestamp and prints, per bucket, allocation count,
distinct stacks, main-thread share, concentration (allocations per distinct
stack) and top classes/sites. High concentration means the same small set of
stacks is being hit repeatedly (a hot loop / long init), which is easy to miss in
a flat top-10.

```bash
python3 scripts/asdb_timeline.py --db capture.asdb --bucket-ms 1000 \
  --needle Conscrypt --needle androidx/startup --workers 8
```

Use `--needle` to track specific frame substrings per bucket; it renders full
stacks for every allocation, so it is slower than the default path.

```bash
# group by package prefix / thread / nearest app-owned frame
python3 scripts/asdb_rollup.py --db capture.asdb --by package --depth 3
python3 scripts/asdb_rollup.py --db capture.asdb --by thread
python3 scripts/asdb_rollup.py --db capture.asdb --by owner --app com/example/app
```

**Workload caveat:** two captures are only comparable per unit of work
(e.g. per created screen, per parsed document). Absolute counts scale with
session length; normalize before concluding anything.

## CPU traces (ART streaming)

`trace/` handles Android Studio CPU captures (`cpu-art-*.trace`) — the
binary ART streaming method traces behind *Profiler → CPU → Record*.
Pipeline: parse once, then analyze the parsed arrays:

```bash
python3 trace/trace_parse.py <capture>.trace --workers 8  # -> <capture>.parsed.npz (next to the trace)
python3 trace/trace_analyze.py <capture>.trace --workers 8 # inclusive/exclusive stack walk (+ <capture>.stats.npz)
python3 trace/trace_deep.py <capture>.trace --ns com.example .app. --group .parser. --group .render. --workers 8
python3 trace/trace_parents.py <capture>.trace <frame-substring> [...] --workers 8
```

| Script | Purpose |
|--------|---------|
| `trace_parse.py` | decode the binary trace into `tid`/`dex`/`act`/`ts_us` numpy arrays (`.parsed.npz`) |
| `trace_analyze.py` | stack-walk analysis: inclusive/exclusive/call counts per method (`.stats.npz`) |
| `trace_deep.py` | thread breakdown, main-thread frames, caller lists, namespace rollup (`--ns`, `--group`) |
| `trace_parents.py` | parent/child attribution for the given frame substrings |
| `stackwalk.py` | shared library (not a CLI): parallel per-thread stack walker used by the above |

All take the `.trace` path as a required argument (usage error otherwise). Requires `numpy`. The binary layout is reverse-engineered
(see the `trace_parse.py` docstring: `SLOW` header, thread/method/data
records, `0=enter, 1/2=exit` actions with wall-microsecond timestamps).
Every `trace/` script (and the `hprof_*.py` scripts) accepts `--workers N`
(default: CPU count or `$WORKERS`; `1` = serial path through the same
code); merged tables are identical for any worker count. Unix only
(`fork`, like the `.asdb` runner below).

`trace_parse.py` precomputes the method-name table, the thread table and
the data-gap boundaries into the `.parsed.npz` (additive keys alongside
`tid`/`dex`/`act`/`ts`/`valid`); `trace_analyze.py`, `trace_deep.py` and
`trace_parents.py` read only the `.npz` and never re-open the multi-GB
`.trace`. An `.npz` written by an older parser must be regenerated
(re-run `trace_parse.py`).

## Parallelism

Decoding millions of events is CPU-bound single-threaded Python (GIL), so the
409 table is sharded by `rowid` and scanned by one forked worker per shard.
Each worker opens its own read-only SQLite connection and inherits the decoded
408 contexts through the fork — only `(lo, hi)` tuples cross the process
boundary. Measured ~2.4x at 8 workers on a 106 MB capture (serial 43s →
parallel 18s); beyond that shared-file reads and result merging dominate.

The `trace/` walkers shard per thread (`trace_analyze.py`,
`trace_deep.py`, `trace_parents.py`) or per file-span range
(`trace_parse.py` gap-decode + validation), and `hprof_hist.py` shards per
top-level heap-dump span (strings/`LOAD_CLASS` tables are built once,
single-threaded, and inherited). Same `--workers` contract as above.
`hprof_referrers.py` reuses the same per-span sharding for its two
streaming passes (layouts+targets, then edges); each `--chain` hop is one
extra pass.

## App attribution

`asdb_owned.py` (and the `--app` filter in `asdb_site.py`) charges each
allocation to the nearest stack frame whose class or file contains one of
the `--app` markers, e.g. `--app com/example/app MainActivity`. Vendor/ROM
frames (e.g. OEM font or canvas hooks) then show up as costs *triggered
by* your call sites — which is usually where the fix belongs.

## Tests

```bash
python3 -m unittest discover -s tests
```
