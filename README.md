# amber-studio
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A native 3D volume viewer for multiplexed serial-section (STPT) and OME-Zarr data.
Part of the Opal Studio / Cyto Studio family.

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

or use **File → Open…** (Ctrl+O) and choose the dataset folder. For STPT data,
either the dataset folder or its `mos` folder works. **File → Open Recent**
lists the last 10 datasets.

### Channels

The left panel has one row per channel:

* **Checkbox**: show or hide the channel. A channel that is switched on loads
  in the background.
* **Colour swatch**: click to choose the channel colour.
* **Name**: click to show the details: the display window (min / max over an
  intensity histogram), **Gain** and **Auto** contrast.

All channels are shown if there are 4 or fewer, otherwise the first 4. Up to 16
channels can be shown at the same time. Colours and windows are remembered per
dataset.

### Camera

* Left drag: rotate
* Right or middle drag, or Shift + left drag: pan
* Scroll: zoom towards the point under the mouse
* Double click, or **View → Reset camera**: reset the view

### Cropping

Click **Bounding box** at the top left of the view. Dots appear in the middle
of each face of the box (red = x, green = y, blue = z): drag a dot to move
that face and crop the volume. Only the part inside the box is rendered and
loaded, so a thin slab shows finer detail. **Reset crop** shows the whole
volume again.

### Render modes

* **MIP** (default): maximum intensity per channel along each ray, colours added.
* **Composite**: front-to-back blending; **Density** sets how opaque it is.
* **Nearest in z**: no blending between serial sections (xy stays smooth).
* **Orthographic** projection, background colour and bounding box are in the
  side panel and the **View** menu.

### Quality vs speed

* **LOD (px/voxel)**: how many screen pixels a voxel may cover before a finer
  level is loaded. 1 is full detail; 2–4 is faster and loads less.
* **Step (voxels)**: sampling distance along the ray. Larger is faster.
* **Skip empty space**: bricks whose maximum is below every channel's window
  start are not refined.

The status bar shows the dataset size in voxels and µm, the levels in use,
bricks loaded / queued, GPU cache use and FPS. **View → Show statistics
overlay** shows more.

## Supported data

* **OME-Zarr / NGFF** v0.4 (Zarr v2) and v0.5 (Zarr v3), with `omero` channel
  names, colours and windows when present.
* **STPT mosaics** written by imaxt-mosaic: sections `S001…` as separate arrays,
  pyramid levels `l.2 … l.32`, spacing from the `scale` and `thickness`
  attributes. See [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md).
* Data types uint8, uint16 and float32 (also int8/16/32, uint32, float64).

## Performance tips

* **GPU memory**: the brick cache defaults to 1 GiB (Performance → GPU MiB).
  More memory keeps more detail when you move around.
* **Chunk cache**: decoded chunks are kept in RAM (default 2 GiB).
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
