# Map versions and optional legacy repairs

The Bench2Drive v0.0.3 annotation documentation points to
`rethinklab/Bench2Drive-Map`. The local download records identify revision
`363c8426be8267f24deefe82fb277b7ec4021e6e`. The new maps are distributed separately as
`rethinklab/Bench2Drive-Map-V0.0.4`.

Official v0.0.4 release notes explicitly state that duplicated lane points in map
GT were fixed. This does not prove that all geometry or topology problems were
fixed, or that all of our additional preprocessing becomes unnecessary.

- v0.0.3 notes: https://github.com/Thinklab-SJTU/Bench2Drive/blob/0.0.3/docs/anno.md
- v0.0.4 changes: https://github.com/Thinklab-SJTU/Bench2Drive/blob/0.0.4/docs/v004_update.md

## Legacy geometry correction

`MapStore(..., legacy_repairs=True)` enables the original approximate subset
removal before merging lane centerline and boundary segments. The code comment
explains the v0.0.3 problem and v0.0.4 correction. This flag is explicit and part
of the new cache key. It is disabled by default; enable it when reproducing the
old experiments. Lane merging, left/right classification, boundary alignment,
map flattening, and STRtree construction are normal map construction steps and
remain active regardless of the duplicate repair flag.

The original subset routine uses a tolerance proportional to the segment's
sampling spacing; it is not merely exact-array deduplication. It is preserved
for compatibility rather than presented as a universal map-cleaning algorithm.

## Town15 local correction

Our current Town15 is a locally corrected derivative of the v0.0.3 map. Compared
with `Town15_old_HD_map.npz`, changes are concentrated in road 144: part of lane
1 was separated into lane 3, and lane 2's successor was redirected to lane 3.
Four duplicate point sequences were removed; no new point sequence was added.
This topology edit is **not** automatically applied by `legacy_repairs`.

The old file is 84,836,734 bytes and uses ZIP Deflate; the corrected file is
270,197,363 bytes and is uncompressed. Their uncompressed payload sizes are
270,453,381 and 270,197,231 bytes. File size alone cannot identify the map version.

Release the corrected Town15 artifact or an independently verified patch before
claiming full raw-data reproduction for Town15. Existing corrected AAmap_cache
files can be selected explicitly in the meantime; they are not bundled here.

## Caches

New map caches include the source path, file size/mtime, repair flag, and speed
limit source identity in the cache key. Replacing an NPZ does not silently reuse
a cache generated from a different source/setting. Legacy AAmap_cache loading
is explicit because old files do not contain reliable source-version metadata.
