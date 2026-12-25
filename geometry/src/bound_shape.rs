use crate::shape::{Hull, Sphere};

fn ranges_intersect_unchecked(r1: (f32, f32), r2: (f32, f32)) -> bool {
    (r2.0 >= r1.0 && r2.0 <= r1.0)
        || (r2.1 >= r1.0 && r2.1 <= r1.0)
        || (r1.0 >= r2.0 && r1.0 <= r2.0)
        || (r1.1 >= r2.0 && r1.1 <= r2.0)
}

#[derive(Debug, Clone)]
pub struct AABB {
    pub min: glam::Vec3,
    pub max: glam::Vec3,
}

impl AABB {
    pub fn is_point_inside(&self, point: glam::Vec3) -> bool {
        return point.x >= self.min.x
            && point.x <= self.max.x
            && point.y >= self.min.y
            && point.y <= self.max.y
            && point.z >= self.min.z
            && point.z <= self.max.z;
    }

    pub fn intersects_with(&self, other: &Self) -> bool {
        ranges_intersect_unchecked((self.min.x, self.max.x), (other.min.x, other.max.x))
            && ranges_intersect_unchecked((self.min.y, self.max.y), (other.min.y, other.max.y))
            && ranges_intersect_unchecked((self.min.z, self.max.z), (other.min.z, other.max.z))
    }
}

pub trait BoundCalculatable {
    fn calculate_aabb(&self) -> AABB;
    fn calculate_bound_sphere(&self) -> Sphere;
}

impl BoundCalculatable for Hull {
    fn calculate_aabb(&self) -> AABB {
        let mut out = AABB {
            min: glam::vec3(f32::INFINITY, f32::INFINITY, f32::INFINITY),
            max: glam::vec3(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY),
        };
        for v in &self.vertices {
            // X
            if out.min.x > v.x {
                out.min.x = v.x;
            }
            if out.max.x < v.x {
                out.max.x = v.x;
            }
            // Y
            if out.min.y > v.y {
                out.min.y = v.y;
            }
            if out.max.y < v.y {
                out.max.y = v.y;
            }
            // Z
            if out.min.z > v.z {
                out.min.z = v.z;
            }
            if out.max.z < v.z {
                out.max.z = v.z;
            }
        }
        out
    }

    fn calculate_bound_sphere(&self) -> Sphere {
        let center = self.vertex_center();
        let mut max_dist_sq = 0.0;
        for v in &self.vertices {
            let dist_sq = (v - center).length_squared();
            if max_dist_sq < dist_sq {
                max_dist_sq = dist_sq;
            }
        }
        Sphere {
            center,
            radius: max_dist_sq.sqrt(),
        }
    }
}
