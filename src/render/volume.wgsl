// Amber Studio volume ray marcher.
//
// Full-screen triangle; each fragment marches a ray through the volume's
// bounding box (µm). Per sample: choose the wanted level from the distance (same
// formula as the CPU traversal), look the brick up in the page table, fall back
// to coarser levels until a resident brick is found, sample the RGBA16F atlas
// textures (4 channel lanes each) and composite.

struct Level {
    voxel: vec4<f32>,      // xyz voxel size (µm), w = xy size used for LOD
    inv_voxel: vec4<f32>,
    grid: vec4<u32>,       // bricks per axis, w = page-table offset
    shape: vec4<f32>,      // voxels per axis
};

struct Channel {
    color: vec4<f32>,      // rgb, a = opacity / gain
    win: vec4<f32>,        // x = window start (normalised), y = 1/(end-start), z = enabled
};

struct Uniforms {
    inv_view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    viewport: vec4<f32>,   // x, y, w, h in physical pixels
    box_min: vec4<f32>,
    box_max: vec4<f32>,
    bg: vec4<f32>,
    p0: vec4<f32>,         // step factor, density, quality (px), lod k
    p1: vec4<u32>,         // mode (0 MIP, 1 composite), nearest z, level count, required lane mask
    p2: vec4<u32>,         // page-table width, groups in use, max steps, ortho
    atlas_slots: vec4<u32>,
    inv_atlas: vec4<f32>,
    brick: vec4<f32>,      // brick size (voxels), w = border
    page_inv: vec4<f32>,   // 1 / page-table texture size
    levels: array<Level, 16>,
    channels: array<Channel, 16>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var samp: sampler;
// Page table: r = slot + 1 (0 = not resident), g = loaded lane mask. Stored as
// floats and read with a nearest sampler: an integer texture read with
// textureLoad has no sampler pairing, which breaks texture-unit assignment on
// some OpenGL drivers (NVIDIA through VirtualGL).
@group(0) @binding(2) var page_tex: texture_2d<f32>;
@group(0) @binding(7) var page_samp: sampler;
@group(0) @binding(3) var atlas0: texture_3d<f32>;
@group(0) @binding(4) var atlas1: texture_3d<f32>;
@group(0) @binding(5) var atlas2: texture_3d<f32>;
@group(0) @binding(6) var atlas3: texture_3d<f32>;

struct VOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VOut {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var o: VOut;
    o.pos = vec4<f32>(p[i], 0.0, 1.0);
    return o;
}

fn hash(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(12.9898, 78.233))) * 43758.5453);
}

// Texture coordinate of page-table entry `idx`.
fn page_uv(idx: u32) -> vec2<f32> {
    let w = u.p2.x;
    return (vec2<f32>(f32(idx % w), f32(idx / w)) + vec2<f32>(0.5)) * u.page_inv.xy;
}

fn decode_entry(e: vec2<f32>) -> u32 {
    return u32(e.x + 0.5) | (u32(e.y + 0.5) << 16u);
}

// Coarsest level whose projected voxel size is <= quality pixels.
fn wanted_level(d: f32) -> u32 {
    var px_per_um = u.p0.w;
    if (u.p2.w == 0u) {
        px_per_um = u.p0.w / max(d, 1e-6);
    }
    let n = u.p1.z;
    var lv = 0u;
    for (var l = 0u; l < n; l = l + 1u) {
        if (u.levels[l].voxel.w * px_per_um <= u.p0.z) {
            lv = l;
        } else {
            break;
        }
    }
    return lv;
}

fn safe_inv(x: f32) -> f32 {
    if (abs(x) < 1e-12) {
        return select(-1e30, 1e30, x >= 0.0);
    }
    return 1.0 / x;
}

@fragment
fn fs_main(input: VOut) -> @location(0) vec4<f32> {
    let bg = u.bg.rgb;
    let uv = (input.pos.xy - u.viewport.xy) / u.viewport.zw;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let pn = u.inv_view_proj * vec4<f32>(ndc, 0.0, 1.0);
    let pf = u.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let ro = pn.xyz / pn.w;
    let rd = normalize(pf.xyz / pf.w - ro);

    let inv = vec3<f32>(safe_inv(rd.x), safe_inv(rd.y), safe_inv(rd.z));
    let ta = (u.box_min.xyz - ro) * inv;
    let tb = (u.box_max.xyz - ro) * inv;
    let tlo = min(ta, tb);
    let thi = max(ta, tb);
    let t_enter = max(max(max(tlo.x, tlo.y), tlo.z), 0.0);
    let t_exit = min(min(thi.x, thi.y), thi.z);
    if (t_exit <= t_enter) {
        return vec4<f32>(bg, 1.0);
    }

    let step_factor = u.p0.x;
    let density = u.p0.y;
    let mode = u.p1.x;
    let max_steps = u.p2.z;
    let n_levels = u.p1.z;
    let req = u.p1.w;
    let groups = u.p2.y;

    var mx = array<f32, 16>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    var acc = vec4<f32>(0.0);
    let jitter = hash(input.pos.xy);
    var t = t_enter;
    var first = true;

    for (var i = 0u; i < max_steps; i = i + 1u) {
        let p = ro + rd * t;
        let d = length(p - u.eye.xyz);
        let want = wanted_level(d);

        // Find the finest resident brick at or above the wanted level. All
        // texture reads stay in the entry point: OpenGL drivers through naga's
        // GLSL output mis-assign texture units for textures read in helpers.
        var s_ok = false;
        var s_level = want;
        var uvw = vec3<f32>(0.0);
        for (var l = want; l < n_levels; l = l + 1u) {
            let lv = u.levels[l];
            var v = clamp(p * lv.inv_voxel.xyz, vec3<f32>(0.0), lv.shape.xyz - vec3<f32>(1e-3));
            if (u.p1.y != 0u) {
                v.z = floor(v.z) + 0.5;
            }
            let b = min(vec3<u32>(floor(v / u.brick.xyz)), lv.grid.xyz - vec3<u32>(1u));
            let idx = lv.grid.w + (b.z * lv.grid.y + b.y) * lv.grid.x + b.x;
            let e = decode_entry(textureSampleLevel(page_tex, page_samp, page_uv(idx), 0.0).rg);
            let slot1 = e & 0xFFFFu;
            let lanes = e >> 16u;
            if (slot1 == 0u) {
                continue;
            }
            // Missing channels in this brick: prefer a coarser brick that has them.
            if ((lanes & req) != req && l + 1u < n_levels) {
                continue;
            }
            let slot = slot1 - 1u;
            let ns = u.atlas_slots;
            let so = vec3<f32>(f32(slot % ns.x), f32((slot / ns.x) % ns.y), f32(slot / (ns.x * ns.y)))
                * (u.brick.xyz + vec3<f32>(2.0 * u.brick.w));
            let local = v - vec3<f32>(b) * u.brick.xyz;
            uvw = (so + vec3<f32>(u.brick.w) + local) * u.inv_atlas.xyz;
            s_level = l;
            s_ok = true;
            break;
        }
        var v0 = vec4<f32>(0.0);
        var v1 = vec4<f32>(0.0);
        var v2 = vec4<f32>(0.0);
        var v3 = vec4<f32>(0.0);
        if (s_ok) {
            v0 = textureSampleLevel(atlas0, samp, uvw, 0.0);
            if (groups > 1u) {
                v1 = textureSampleLevel(atlas1, samp, uvw, 0.0);
            }
            if (groups > 2u) {
                v2 = textureSampleLevel(atlas2, samp, uvw, 0.0);
            }
            if (groups > 3u) {
                v3 = textureSampleLevel(atlas3, samp, uvw, 0.0);
            }
        }
        let lv = u.levels[s_level];
        let step = step_factor / max(length(rd * lv.inv_voxel.xyz), 1e-9);
        if (first) {
            // Jitter the start to hide wood-grain artefacts.
            first = false;
            t = t + step * jitter;
            continue;
        }
        if (s_ok) {
            var vals = array<vec4<f32>, 4>(v0, v1, v2, v3);
            var col = vec3<f32>(0.0);
            var a = 0.0;
            for (var c = 0u; c < 16u; c = c + 1u) {
                let ch = u.channels[c];
                if (ch.win.z > 0.5) {
                    let raw = vals[c / 4u][c % 4u];
                    let w = clamp((raw - ch.win.x) * ch.win.y, 0.0, 1.0) * ch.color.a;
                    if (mode == 0u) {
                        mx[c] = max(mx[c], w);
                    } else {
                        col = col + w * ch.color.rgb;
                        a = a + w;
                    }
                }
            }
            if (mode != 0u && a > 1e-4) {
                let a_s = clamp(a, 0.0, 1.0) * 0.999;
                let alpha = 1.0 - pow(1.0 - a_s, step_factor * density);
                let c_s = col / a;
                acc = vec4<f32>(acc.rgb + (1.0 - acc.a) * alpha * c_s, acc.a + (1.0 - acc.a) * alpha);
                if (acc.a > 0.99) {
                    break;
                }
            }
        }
        t = t + step;
        if (t > t_exit) {
            break;
        }
    }

    if (mode == 0u) {
        var col = vec3<f32>(0.0);
        for (var c = 0u; c < 16u; c = c + 1u) {
            if (u.channels[c].win.z > 0.5) {
                col = col + mx[c] * u.channels[c].color.rgb;
            }
        }
        return vec4<f32>(min(bg + col, vec3<f32>(1.0)), 1.0);
    }
    return vec4<f32>(acc.rgb + (1.0 - acc.a) * bg, 1.0);
}
