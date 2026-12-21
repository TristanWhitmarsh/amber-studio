# Data format

What Amber Studio reads, what the test dataset looks like, and how a store is
mapped to a 3D volume in micrometres.

Test dataset (read only):
`20250207_MPR_BalbC_4T1_Zsg_lung_C_A_123_200x20um` (STPT, mouse lung)

Facts below come from its metadata and from sampled chunks.

## 1. STPT layout (imaxt-mosaic)

### Folder tree

```
<dataset>/
  mos/                 Zarr v2 group, consolidated (.zmetadata, 2460 keys)
    .zattrs            root attributes; "multiscale" pyramid description
    S001 … S200        full-resolution section arrays (level 1)
    channel            coordinate array, int64 [4] = 1, 2, 3, 4
    l.2/ l.4/ l.8/ l.16/ l.32/
      S001 … S200      the same sections, downsampled in x and y
  raw/                 raw tiles per section (not read)
  bead/                per-section bead tables (*.parquet) and masks (not read)
  cals/                darks / flats / x / y calibration (not read)
  registration/        per-section parquet tables (tile stitching, see §4)
  preview/             PNG preview per section (not read)
```

Amber Studio accepts either `<dataset>` or `<dataset>/mos`.

### Array metadata (`mos/S001/.zarray`)

```jsonc
{
  "zarr_format": 2,
  "shape":  [4, 1, 24576, 20480],      // channel, z (optical slice), y, x
  "chunks": [4, 1, 4096, 4096],        // all 4 channels in one chunk
  "dtype": "<u2",                      // uint16
  "compressor": {"id": "blosc", "cname": "lz4", "clevel": 5,
                 "shuffle": 1, "blocksize": 0},
  "fill_value": null,                  // missing chunks are read as 0
  "order": "C", "filters": null
  // no dimension_separator: "." (default)
}
```

Section attributes (`mos/S001/.zattrs`, shortened):

```jsonc
{
  "_ARRAY_DIMENSIONS": ["channel", "z", "y", "x"],
  "scale": "{\"x\": 0.56, \"y\": 0.56, \"z\": 0.5}",  // a JSON *string*
  "thickness": 20.0,                                   // physical section, µm
  "bscale": 1, "bzero": 0, "norm_val": 1,
  "trimsec": [126, 30, 1952, 2050],
  "raw_meta": "{ … }"            // JSON string with the acquisition settings
}
```

Useful `raw_meta` keys: `sections` 200, `sectionres` 20.0, `layers` 1 (optical
slices per section), `zres` 0.5, `channels` 4, `channel_1_name`
"Autofluorescence", `xres` 1.4423, `yres` 0.9615 (raw tile pixel size), `rows`/
`columns` 2080, `mrows`/`mcolumns` 14/11 tiles at `mrowres`/`mcolumnres` 950 µm,
`bitDepth` 16, `acqDate` "2/7/2025 2:47:59 AM", laser 900 nm.

Root attributes (`mos/.zattrs`): `multiscale` (a JSON string):

```json
{"datasets": [{"path": "", "level": 1}, {"path": "l.2", "level": 2},
              {"path": "l.4", "level": 4}, {"path": "l.8", "level": 8},
              {"path": "l.16", "level": 16}, {"path": "l.32", "level": 32}],
 "metadata": {"method": "cv2.pyrDown", "version": "4.6.0"}}
```

plus `software` (imaxt-mosaic 1.15.0, zarr 2.11.3 …), `timestamp`, `version`.

### Axis order

Each section array is `[channel, z, y, x]`. `z` is the optical slice inside a
physical section (1 here). Sections are separate arrays `S001…S200`, in
numerical order from the top of the block.

### Spacing

| Axis | Value at level 1 | Source |
|---|---|---|
| x, y | 0.56 µm | section attribute `scale.x`, `scale.y` |
| z (sections) | 20 µm | section attribute `thickness` (= `raw_meta.sectionres`) |
| z (optical slices) | thickness / layers | `raw_meta.layers` (1 here, so 20 µm) |

At pyramid level *f* (`l.f`) the xy spacing is 0.56 × *f* µm: the `scale`
attribute is not updated per level (see §4). The factor is taken from the
`multiscale` list and checked against the ratio of array shapes.

### Pyramid

| Level | Path | Shape x × y × sections | xy µm | Chunk (y × x) | Chunks / section |
|---|---|---|---|---|---|
| 0 | (root) | 20480 × 24576 × 200 | 0.56 | 4096 × 4096 | 5 × 6 |
| 1 | l.2 | 10240 × 12288 × 200 | 1.12 | 2048 × 2048 | 5 × 6 |
| 2 | l.4 | 5120 × 6144 × 200 | 2.24 | 1024 × 1024 | 5 × 6 |
| 3 | l.8 | 2560 × 3072 × 200 | 4.48 | 512 × 512 | 5 × 6 |
| 4 | l.16 | 1280 × 1536 × 200 | 8.96 | 256 × 256 | 5 × 6 |
| 5 | l.32 | 640 × 768 × 200 | 17.92 | 128 × 128 | 5 × 6 |
| 6 | derived | 320 × 384 × 200 | 35.84 × 35.84 × 20 | – | – |
| 7 | derived | 160 × 192 × 100 | 71.68 × 71.68 × 40 | – | – |

Only x and y are downsampled in the store. Levels 6 and 7 are computed by
Amber Studio (2× box average in xy, and in z once z is the finer axis) so that
the level kept permanently in GPU memory is small (≤ 8 M voxels).

Volume: 20480 × 24576 × 200 voxels = **11 469 × 13 763 × 4 000 µm**. The full
resolution voxel is 36× longer in z than in xy.

### Channels

| # | Name in Amber Studio | Metadata | Default colour | Sampled range (level 6) p50 / p99.9 / max |
|---|---|---|---|---|
| 1 | Autofluorescence (1) | `raw_meta.channel_1_name` | light blue | 10 / 113 / 1 668 |
| 2 | Channel 2 | none | green | 68 / 749 / 3 184 |
| 3 | Channel 3 | none | red | 30 / 4 711 / 12 691 |
| 4 | Channel 4 | none | magenta | 25 / 6 130 / 14 542 |

The `channel` coordinate array gives the 1-based numbers. No colours, windows or
wavelengths are stored. Values are uint16 and are normalised by 65535 when
uploaded. The default display window is the median to the 99.99th percentile,
measured on the finest level with ≤ 32 M voxels (level 6 here).

### Registration

`registration/` holds per-section tables of tile positions (mosaic stitching).
No translations between sections are stored, and the mosaics are already
stitched and placed on a common canvas, so Amber Studio stacks the sections
without shifting them. cyto-studio does the same for this layout; its bead-based
alignment applies to optical slices, and there is one per section here.

## 2. OME-Zarr (NGFF)

* v0.4: `multiscales` in the group's `.zattrs` (Zarr v2) or `zarr.json`
  attributes. v0.5: the same under `attributes.ome` in `zarr.json` (Zarr v3).
* Axes from `multiscales[0].axes` (names and units; µm, nm, mm and m are converted).
  Without axes, the last three dimensions are taken as z, y, x and a 4- or
  5-dimensional array has the channel before them (time index 0).
* Spacing: per dataset `coordinateTransformations` `scale`, multiplied by a
  global `scale` if present. `translation` is ignored.
* Channels: `omero.channels[].label`, `.color` (hex RRGGBB), `.window.start/end`
  and `.active` are used when present.
* Codecs: whatever zarrs supports (blosc, zstd, gzip, bytes, sharding, …).
  dtypes uint8, uint16 and float32 are supported (also int8/int16/uint32/
  int32/float64). Float data is normalised by the range measured on load.

## 3. How a store becomes a volume

For each level the app sees `shape = [nx, ny, nz]` voxels and `voxel = [sx, sy,
sz]` µm. Voxel *(i, j, k)* covers `[i·sx, (i+1)·sx) × [j·sy, (j+1)·sy) × [k·sz,
(k+1)·sz)`, so all levels share one physical box. For STPT, *k* = section
index × layers + optical slice. Section *n* (`Snnn`, sorted by number) is
plane *n − 1*. A missing section array is read as zeros and reported in the log.

Reads go through `VolumeSource::read_box_multi(channels, level, box)`, which
returns f32 values for a voxel box (clamped at the edges, which gives the
1-voxel brick border). The renderer converts to f16 and packs 4 channels per
RGBA texel.

## 4. Discrepancies with the prompt and with the metadata

1. **`scale` is the same at every level.** `l.32/S001` also says
   `{"x": 0.56, "y": 0.56, "z": 0.5}`. Amber Studio multiplies by the level
   factor (as cyto-studio does).
2. **`scale.z` (0.5) is not the slice spacing.** It equals `raw_meta.zres`
   (the z-scan step of the microscope). The spacing between sections is
   `thickness` = 20 µm (`raw_meta.sectionres`), which matches the folder name
   `_200x20um`.
3. **`raw_meta.xres` / `yres` (1.442 / 0.962 µm) are not the mosaic pixel
   size.** They describe the raw tiles before resampling. The mosaic uses
   `scale` (0.56 µm).
4. **Only channel 1 has a name.** Channels 2–4 are called "Channel N".
5. **`multiscale` is a JSON string**, not an object, and not NGFF
   `multiscales`. The full-resolution level is the group itself (path `""`).
6. **Registration** contains tile stitching only (see §1): no section offsets
   to apply.
7. **Chunks are very large.** A full-resolution chunk is 4 channels ×
   4096 × 4096 × 2 B = 134 MB decoded (68–89 MB on disk), while a brick needs
   66 × 66 × 18 voxels. Decoding a whole chunk took ~38 s per brick when
   neighbouring bricks crossed chunk boundaries. Amber Studio now reads only the
   needed blosc blocks (32 image rows of 256 KiB each) with byte-range reads:
   a level-0 brick takes ~0.2 s cold and ~4 ms for its neighbour. This only works
   because the chunks are blosc-compressed without filters; set
   `AMBER_NO_PARTIAL=1` to turn it off.

   **Rechunking would help a lot**: chunks of `[1, 1, 512, 512]` per channel
   (or a Zarr v3 sharded store with 256×256 inner chunks) would make a brick
   read touch ~0.5 MB instead of a 134 MB chunk, and allow loading one channel
   without decoding the other three. This matters most at levels 0–2.
