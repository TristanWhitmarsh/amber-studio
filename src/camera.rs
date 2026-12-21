//! Orbit camera: left-drag rotates (arcball), right/middle-drag pans, scroll
//! zooms. World units are µm.

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};

/// Right-handed view matrix.
pub fn look_at_rh(eye: Vec3, center: Vec3, up: Vec3) -> Mat4 {
    let f = (center - eye).normalize();
    let s = f.cross(up).normalize();
    let u = s.cross(f);
    Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    )
}

/// Right-handed perspective projection with depth range 0..1.
pub fn perspective_rh(fov_y: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let h = 1.0 / (fov_y * 0.5).tan();
    let w = h / aspect;
    let r = far / (near - far);
    Mat4::from_cols(
        Vec4::new(w, 0.0, 0.0, 0.0),
        Vec4::new(0.0, h, 0.0, 0.0),
        Vec4::new(0.0, 0.0, r, -1.0),
        Vec4::new(0.0, 0.0, r * near, 0.0),
    )
}

/// Right-handed orthographic projection with depth range 0..1.
pub fn orthographic_rh(l: f32, r: f32, b: f32, t: f32, near: f32, far: f32) -> Mat4 {
    let rw = 1.0 / (r - l);
    let rh = 1.0 / (t - b);
    let rd = 1.0 / (near - far);
    Mat4::from_cols(
        Vec4::new(2.0 * rw, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 * rh, 0.0, 0.0),
        Vec4::new(0.0, 0.0, rd, 0.0),
        Vec4::new(-(l + r) * rw, -(t + b) * rh, rd * near, 1.0),
    )
}

#[derive(Clone, Debug, PartialEq)]
pub struct Camera {
    pub target: Vec3,
    pub distance: f32,
    /// Rotation from camera space to world space.
    pub rotation: Quat,
    pub fov_y: f32,
    pub ortho: bool,
    /// Size of the scene, used for near/far planes and zoom limits.
    pub scene_radius: f32,
}

impl Camera {
    /// Default view of a volume with extent `ext` (µm): looking along +z at the
    /// first section, x to the right and y down (image convention), slightly tilted.
    pub fn for_volume(ext: Vec3) -> Self {
        let mut c = Camera {
            target: ext * 0.5,
            distance: 1.0,
            rotation: Quat::IDENTITY,
            fov_y: 35f32.to_radians(),
            ortho: false,
            scene_radius: ext.length() * 0.5,
        };
        c.reset(ext);
        c
    }

    pub fn reset(&mut self, ext: Vec3) {
        self.target = ext * 0.5;
        self.scene_radius = ext.length().max(1e-3) * 0.5;
        // Camera looks down its -Z; we want to look along world +z with world -y up.
        // Camera space (x right, y up, z back) -> world: x -> x, y -> -y, z -> -z.
        let base = Quat::from_rotation_x(std::f32::consts::PI);
        let tilt =
            Quat::from_rotation_x(-20f32.to_radians()) * Quat::from_rotation_y(25f32.to_radians());
        self.rotation = (base * tilt).normalize();
        let fit = ext.x.max(ext.y).max(ext.z * 0.8);
        self.distance = fit * 0.5 / (self.fov_y * 0.5).tan() * 1.25;
    }

    pub fn forward(&self) -> Vec3 {
        self.rotation * Vec3::NEG_Z
    }

    pub fn up(&self) -> Vec3 {
        self.rotation * Vec3::Y
    }

    pub fn right(&self) -> Vec3 {
        self.rotation * Vec3::X
    }

    pub fn eye(&self) -> Vec3 {
        self.target - self.forward() * self.distance
    }

    pub fn view(&self) -> Mat4 {
        look_at_rh(self.eye(), self.target, self.up())
    }

    /// Visible height (µm) at the target, used for the orthographic projection.
    pub fn ortho_height(&self) -> f32 {
        2.0 * self.distance * (self.fov_y * 0.5).tan()
    }

    pub fn near_far(&self) -> (f32, f32) {
        let far = self.distance + self.scene_radius * 2.0;
        let near = (self.distance - self.scene_radius * 2.0).max(far * 1e-4);
        (near, far)
    }

    /// Projection with wgpu depth range 0..1.
    pub fn proj(&self, aspect: f32) -> Mat4 {
        let (near, far) = self.near_far();
        if self.ortho {
            let h = self.ortho_height() * 0.5;
            let w = h * aspect;
            // In ortho mode the eye can sit inside the volume, so start far behind.
            let back = self.scene_radius * 2.0;
            orthographic_rh(-w, w, -h, h, -back, self.distance + back)
        } else {
            perspective_rh(self.fov_y, aspect, near, far)
        }
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.proj(aspect) * self.view()
    }

    /// Arcball rotation from a mouse drag. `delta` in pixels, `size` = viewport size.
    pub fn rotate(&mut self, prev: Vec2, cur: Vec2, size: Vec2) {
        let map = |p: Vec2| -> Vec3 {
            let r = size.x.min(size.y) * 0.5;
            let c = size * 0.5;
            let x = (p.x - c.x) / r;
            let y = -(p.y - c.y) / r;
            let d2 = x * x + y * y;
            if d2 <= 0.5 {
                Vec3::new(x, y, (1.0 - d2).sqrt())
            } else {
                // hyperbolic sheet outside the sphere (Holroyd's trackball)
                Vec3::new(x, y, 0.5 / d2.sqrt()).normalize()
            }
        };
        let a = map(prev).normalize();
        let b = map(cur).normalize();
        let axis = a.cross(b);
        if axis.length_squared() < 1e-12 {
            return;
        }
        let angle = a.dot(b).clamp(-1.0, 1.0).acos() * 1.5;
        // Axis is in camera space; rotate the camera the opposite way.
        let q = Quat::from_axis_angle(axis.normalize(), -angle);
        self.rotation = (self.rotation * q).normalize();
    }

    /// Pan by a pixel delta in a viewport of height `height_px`.
    pub fn pan(&mut self, delta: Vec2, height_px: f32) {
        let per_px = self.ortho_height() / height_px.max(1.0);
        self.target += (-self.right() * delta.x + self.up() * delta.y) * per_px;
    }

    /// Zoom by scroll amount (positive = closer), about the orbit centre.
    pub fn zoom(&mut self, scroll: f32) {
        self.zoom_by((-scroll * 0.0015).exp(), None);
    }

    /// Multiply the distance by `f` (< 1 = closer). With an `anchor`, the
    /// camera is scaled about that point, so it stays at the same place on
    /// screen (zoom to the mouse); both the eye and the orbit centre move.
    pub fn zoom_by(&mut self, f: f32, anchor: Option<Vec3>) {
        let d = (self.distance * f).clamp(self.scene_radius * 1e-5, self.scene_radius * 20.0);
        let f = d / self.distance;
        if let Some(a) = anchor {
            self.target = a + (self.target - a) * f;
        }
        self.distance = d;
    }

    /// World-space ray (origin, unit direction) through a viewport point given
    /// in normalised device coordinates (x right, y up, -1..1).
    pub fn ray(&self, ndc: Vec2, aspect: f32) -> (Vec3, Vec3) {
        let inv = self.view_proj(aspect).inverse();
        let a = inv.project_point3(Vec3::new(ndc.x, ndc.y, 0.0));
        let b = inv.project_point3(Vec3::new(ndc.x, ndc.y, 1.0));
        (a, (b - a).normalize_or_zero())
    }

    /// The point to zoom towards for the mouse at `ndc`: where the mouse ray
    /// meets the plane through the orbit centre facing the camera, moved along
    /// the ray into `bounds` (the visible box) when the ray passes through it.
    pub fn zoom_anchor(&self, ndc: Vec2, aspect: f32, bounds: (Vec3, Vec3)) -> Option<Vec3> {
        let (o, d) = self.ray(ndc, aspect);
        let fwd = self.forward();
        let denom = d.dot(fwd);
        if denom.abs() < 1e-6 {
            return None;
        }
        let mut t = (self.target - o).dot(fwd) / denom;
        let inv = Vec3::ONE / d;
        let t0 = (bounds.0 - o) * inv;
        let t1 = (bounds.1 - o) * inv;
        let enter = t0.min(t1).max_element().max(0.0);
        let exit = t0.max(t1).min_element();
        if enter < exit {
            t = t.clamp(enter, exit);
        }
        (t > 0.0).then(|| o + d * t)
    }

    /// Pixels per µm at distance `d` along the view direction (perspective), or
    /// everywhere (orthographic), for a viewport of `height_px` physical pixels.
    pub fn lod_k(&self, height_px: f32) -> f32 {
        if self.ortho {
            height_px / self.ortho_height()
        } else {
            height_px / (2.0 * (self.fov_y * 0.5).tan())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_view_maps_x_right_y_down() {
        let mut c = Camera::for_volume(Vec3::new(100.0, 100.0, 100.0));
        c.rotation = Quat::from_rotation_x(std::f32::consts::PI);
        let vp = c.view_proj(1.0);
        let centre = vp.project_point3(c.target);
        let px = vp.project_point3(c.target + Vec3::X * 10.0);
        let py = vp.project_point3(c.target + Vec3::Y * 10.0);
        assert!(px.x > centre.x, "x to the right");
        assert!(py.y < centre.y, "y down (NDC y up)");
        assert!(c.forward().z > 0.99, "looking along +z");
    }

    #[test]
    fn projection_depth_range() {
        let p = perspective_rh(1.0, 1.5, 2.0, 100.0);
        let near = p.project_point3(Vec3::new(0.0, 0.0, -2.0));
        let far = p.project_point3(Vec3::new(0.0, 0.0, -100.0));
        assert!(near.z.abs() < 1e-5 && (far.z - 1.0).abs() < 1e-5);
        let o = orthographic_rh(-1.0, 1.0, -1.0, 1.0, 1.0, 10.0);
        assert!(
            (o.project_point3(Vec3::new(1.0, 0.0, -1.0)) - Vec3::new(1.0, 0.0, 0.0)).length()
                < 1e-5
        );
        assert!(
            (o.project_point3(Vec3::new(0.0, -1.0, -10.0)) - Vec3::new(0.0, -1.0, 1.0)).length()
                < 1e-5
        );
        let v = look_at_rh(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
        assert!((v.transform_point3(Vec3::ZERO) - Vec3::new(0.0, 0.0, -5.0)).length() < 1e-5);
    }

    #[test]
    fn zoom_and_pan() {
        let mut c = Camera::for_volume(Vec3::splat(100.0));
        let d = c.distance;
        c.zoom(100.0);
        assert!(c.distance < d);
        let t = c.target;
        c.pan(Vec2::new(10.0, 0.0), 500.0);
        assert!((c.target - t).length() > 0.0);
    }

    #[test]
    fn zoom_keeps_anchor_on_screen() {
        for ortho in [false, true] {
            let mut c = Camera::for_volume(Vec3::new(200.0, 100.0, 50.0));
            c.ortho = ortho;
            let aspect = 1.5;
            let ndc = Vec2::new(0.6, -0.3);
            let bounds = (Vec3::ZERO, Vec3::new(200.0, 100.0, 50.0));
            let a = c.zoom_anchor(ndc, aspect, bounds).expect("anchor");
            let before = c.view_proj(aspect).project_point3(a);
            c.zoom_by(0.5, Some(a));
            let after = c.view_proj(aspect).project_point3(a);
            assert!(
                (before.truncate() - after.truncate()).length() < 1e-3,
                "ortho {ortho}: {before} -> {after}"
            );
            // The anchor really is under the mouse.
            assert!((before.truncate() - ndc).length() < 1e-3);
        }
    }

    #[test]
    fn lod_k_matches_projection() {
        let c = Camera::for_volume(Vec3::splat(100.0));
        let h = 800.0;
        let k = c.lod_k(h);
        // A 1 µm segment at the target, perpendicular to the view, spans k/d pixels.
        let vp = c.view_proj(1.0);
        let a = vp.project_point3(c.target);
        let b = vp.project_point3(c.target + c.up());
        let px = (b.y - a.y).abs() * 0.5 * h;
        assert!(
            (px - k / c.distance).abs() / px < 1e-3,
            "{px} vs {}",
            k / c.distance
        );
    }
}
