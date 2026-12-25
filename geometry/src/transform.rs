use glam::Vec4Swizzles;

use crate::shape::{Hull, Sphere};

pub trait Transform {
    fn apply_transform(&mut self, transform: glam::Mat4);
}

impl Transform for Sphere {
    fn apply_transform(&mut self, transform: glam::Mat4) {
        let new_center = transform * glam::Vec4::from((self.center, 1.0));
        self.center = new_center.xyz();
    }
}

impl Transform for Hull {
    fn apply_transform(&mut self, transform: glam::Mat4) {
        let new_verts: Vec<_> = self
            .vertices
            .iter()
            .map(|v| (transform * glam::Vec4::from((*v, 1.0))).xyz())
            .collect();
        self.vertices = new_verts;
    }
}
