use geometry::{
    bound_shape::AABB,
    gjk::{GjkPenetration, calculate_penetration_gjk},
    shape::{Hull, Sphere},
};

#[derive(Debug, Clone)]
pub struct Orientation {
    pub translation: glam::Vec3,
    pub rotation: glam::Mat4,
}

impl Orientation {
    pub fn to_transform(&self) -> glam::Mat4 {
        glam::Mat4::from_translation(self.translation) * self.rotation
    }
}

#[derive(Debug, Clone)]
pub struct CollisionShape {
    // Should be centered at center of mass
    shape: Hull,
    aabb: AABB,
    bsphere: Sphere,
}

fn do_bspheres_intersect(sp1: &Sphere, sp2: &Sphere) -> bool {
    let center_dist_sq = (sp1.center - sp2.center).length_squared();
    let radii_sq = (sp1.radius + sp2.radius) * (sp1.radius + sp2.radius);
    radii_sq >= center_dist_sq
}

pub fn find_penetration(r1: &CollisionShape, r2: &CollisionShape) -> Option<GjkPenetration> {
    if !do_bspheres_intersect(&r1.bsphere, &r2.bsphere) {
        return None;
    }
    if !r1.aabb.intersects_with(&r2.aabb) {
        return None;
    }
    calculate_penetration_gjk(&r1.shape, &r2.shape)
}
