# amber-studio
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A native 3D volume viewer for multiplexed serial-section (STPT) and OME-Zarr data.

Amber Studio opens large multi-channel Zarr datasets and renders them on the
GPU. Every channel has its own colour and all channels are shown together in
one volume, at correct physical proportions. Only the part of the volume you
look at is loaded, at the resolution the screen needs, so a dataset of
hundreds of gigabytes opens in about a second.

<!-- Screenshot placeholder: add docs/screenshot.png and show it here. -->

## Installation Windows

Download `amber-studio-Windows` from the latest
[CI run](https://github.com/TristanWhitmarsh/amber-studio/actions) (or the
installer, when released) and run `amber-studio.exe`.

## Installation macOS

Download `amber-studio-macOS` from the latest CI run, or build from source
(below). Apple Silicon and Intel are both supported.

## Installation Linux

Type:

    >git clone https://github.com/TristanWhitmarsh/amber-studio
    >cd amber-studio
    >scripts/install-linux.sh

This builds Amber Studio, installs it to `~/.local/bin` and creates the
launcher (applications menu entry and desktop icon).

## University Server / Darkroom Setup

Install once into a shared folder:

    >scripts/install-linux.sh /storage/scratch.space/envs/amber-studio

Every user then creates their own launch button with:

    >/storage/scratch.space/envs/amber-studio/bin/amber-studio --create-launcher

Amber Studio renders through **Vulkan**, which works over a remote desktop
(VNC) without `vglrun`. If the NVIDIA Vulkan driver manifest on the server
points at a missing library (as on the darkroom machines), Amber Studio repairs
it for itself at start-up and logs a warning. Check which GPUs it can see with:

    >amber-studio --list-gpus

The OpenGL path through VirtualGL is not used: the wgpu version used here
cannot render the volume on OpenGL 3.3 contexts like VirtualGL's.

## Building from source

Install Rust (https://rustup.rs), then:

    >cargo build --release
    >target/release/amber-studio

On Linux you need the X11/Wayland and Vulkan development packages (see
`.github/workflows/ci.yml` for the list). Installers are built with
[cargo-packager](https://github.com/crabnebula-dev/cargo-packager):

    >cargo install cargo-packager --locked
    >cargo packager --release

## How to run

    >amber-studio [DATASET_FOLDER]

or use **File → Open…** (Ctrl+O) and choose the dataset folder, or drag the
folder onto the window. Dropping a file or folder inside a dataset (such as
`zarr.json`, a level folder or an STPT section) opens the whole dataset. For
STPT data, either the dataset folder or its `mos` folder works. **File → Open Recent**
lists the last 10 datasets.

### Channels

The left panel has one row per channel:

* **Checkbox**: show or hide the channel. A channel that is switched on loads
  in the background. The checkbox above the list shows or hides all channels.
* **Colour swatch**: click to choose the channel colour.
* **Row**: click to select the channel. The section above the list then
  adjusts it: **Window**, a slider with two handles for the lowest and
  highest value shown (hover to see the values), and **Gain** (hover to see
  the value). The window slider covers the channel's range from the OME
  metadata, or the data type's range (e.g. 0–65535 for 16-bit data).

All channels are shown if there are 4 or fewer, otherwise the first 4. Up to 16
channels can be shown at the same time. Colours and windows are remembered per
dataset.

### Camera

* Left drag: rotate
* Right or middle drag, or Shift + left drag: pan
* Scroll: zoom towards the point under the mouse
* Double click, or **Reset view** (circular arrow, top of the left panel): reset the view

### Cropping

Click **Adjust box** (the square with dots, top of the left panel). Dots appear in the middle of each face
of the box (red = x, green = y, blue = z): drag a dot to move that face and
crop the volume. Only the part inside the box is rendered and loaded, so a
thin slab shows finer detail. **Reset box** (the corner brackets) shows the whole volume again.

### Rendering

Channels are blended front to back (composite) on a black background, with
interpolation between serial sections. **Density** sets how opaque the
volume is. **Perspective** or **Orthographic** projection is chosen in the
same section above the channel list, with **Step** and **LOD**.

### Quality vs speed

* **LOD (px/voxel)**: how many screen pixels a voxel may cover before a finer
  level is loaded. 1 is full detail; 2–4 is faster and loads less.
* **Step (voxels)**: sampling distance along the ray. Larger is faster.
* Bricks whose maximum is below every channel's window start are skipped
  (not refined).

The status bar shows the dataset size in voxels and µm, the levels in use,
bricks loaded / queued, GPU cache use and FPS. **Show statistics overlay**, at
the bottom of the left panel, shows more, including the automatic settings
below.

## Supported data

* **OME-Zarr / NGFF** v0.4 (Zarr v2) and v0.5 (Zarr v3), with `omero` channel
  names, colours and windows when present.
* **STPT mosaics** written by imaxt-mosaic: sections `S001…` as separate arrays,
  pyramid levels `l.2 … l.32`, spacing from the `scale` and `thickness`
  attributes. See [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md).
* Data types uint8, uint16 and float32 (also int8/16/32, uint32, float64).

## Performance tips

Memory, threads and brick size are chosen automatically when a dataset opens:

* **GPU memory**: half of the GPU's memory as reported by Vulkan (a quarter
  of the RAM for integrated GPUs and Macs), between 256 MiB and 2 GiB. A
  larger cache makes every frame slower, so 2 GiB is the most it picks. When
  the GPU reports nothing (e.g. no Vulkan driver), 1 GiB. Set `AMBER_GPU_MB`
  to choose it yourself.
* **Chunk cache**: decoded chunks are kept in RAM, a quarter of the RAM
  (between 512 MiB and 16 GiB). Set `AMBER_CACHE_MB` to choose it yourself.
* **Loader threads**: one per CPU core, between 2 and 16.
* **Brick size**: square in x and y and lined up with the Zarr chunks
  (64, else 128 or 32 voxels); 16 deep in z, or the chunk depth.
* **Chunking**: small chunks load much faster. Chunks of 512×512 per channel
  (or a sharded Zarr v3 store) are ideal; very large chunks (e.g. 4096×4096×4
  channels) work, but the first view of the full resolution is slower.

## Troubleshooting

* **Nothing is drawn or the GPU is not used**: run `amber-studio --list-gpus`.
  Choose a backend with `WGPU_BACKEND=vulkan` (or `metal`, `dx12`, `gl`).
* **Logs**: one file per session. **Help → Open log folder** opens them;
  **Help → Copy report** copies a short excerpt for support. Set
  `AMBER_LOG=debug` for more detail.
* `AMBER_NO_ICD_FIX=1` turns off the Vulkan driver manifest repair, and
  `AMBER_NO_PARTIAL=1` turns off partial reads of large blosc chunks.

## About

Amber Studio is written in Rust with egui, wgpu and zarrs.

## License

Amber Studio is licensed under the MIT + NO CLAUDE License
([MITNC-1.0](LICENSE), `LicenseRef-MITNC-1.0`). Third-party dependencies keep
their own licences.
