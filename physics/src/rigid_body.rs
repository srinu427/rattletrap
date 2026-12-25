use crate::collision_shape::CollisionShape;

#[derive(Debug, Clone)]
pub struct RigidBody {
    pub cshape: CollisionShape,
    pub material_id: u32,
    pub total_mass: f32,
    pub velocity: glam::Vec3,
    pub acceleration: glam::Vec3,
}
