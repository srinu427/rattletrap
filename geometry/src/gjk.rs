use glam::Vec4Swizzles;

use crate::{
    bound_shape::AABB,
    shape::{Hull, Sphere, Triangle3d},
};

pub trait GjkTestable {
    fn center_hint(&self) -> glam::Vec3;
    fn farthest_point_along(&self, dir: glam::Vec3) -> glam::Vec3;
}

impl GjkTestable for Hull {
    fn center_hint(&self) -> glam::Vec3 {
        self.vertex_center()
    }

    fn farthest_point_along(&self, dir: glam::Vec3) -> glam::Vec3 {
        let mut max_d = self.vertices[0].dot(dir);
        let mut max_vert = self.vertices[0];
        for v in &self.vertices[1..] {
            let dist = dir.dot(*v);
            if max_d < dist {
                max_d = dist;
                max_vert = *v;
            }
        }
        max_vert
    }
}

impl GjkTestable for Sphere {
    fn center_hint(&self) -> glam::Vec3 {
        self.center
    }

    fn farthest_point_along(&self, dir: glam::Vec3) -> glam::Vec3 {
        self.center + (dir * self.radius)
    }
}

impl GjkTestable for AABB {
    fn center_hint(&self) -> glam::Vec3 {
        (self.min + self.max) / 2.0
    }

    fn farthest_point_along(&self, dir: glam::Vec3) -> glam::Vec3 {
        let mut out = glam::Vec3::ZERO;
        out.x = if dir.x > 0.0 { self.max.x } else { self.min.x };
        out.y = if dir.y > 0.0 { self.max.y } else { self.min.y };
        out.z = if dir.z > 0.0 { self.max.z } else { self.min.z };
        out
    }
}

pub struct GjkPenetration {
    pub dir: glam::Vec3,
    pub dist: f32,
}

const EPA_PROGRESS_EPSILON: f32 = 0.0001;
const MIN_EPA_CYCLES: usize = 4;

pub fn calculate_penetration_gjk(
    a: &dyn GjkTestable,
    b: &dyn GjkTestable,
) -> Option<GjkPenetration> {
    let mut supp_points: Vec<glam::Vec3> = vec![];
    loop {
        let check_dir = if supp_points.len() == 0 {
            (b.center_hint() - a.center_hint()).normalize()
        } else if supp_points.len() == 1 {
            -supp_points[0].normalize()
        } else if supp_points.len() == 2 {
            let ab = supp_points[1] - supp_points[0];
            let ao = -supp_points[0];
            let po = ao.reject_from(ab);
            if po.length_squared() == 0.0 {
                // Origin is on AB
                let sample = if ab.x >= 0.5 {
                    glam::Vec3::Y
                } else {
                    glam::Vec3::X
                };
                let p_dir = sample.reject_from(ab);
                p_dir.normalize()
            } else {
                po.normalize()
            }
        } else if supp_points.len() == 3 {
            let abc =
                Triangle3d::from_abc(supp_points[0], supp_points[1], supp_points[2]).plane_eq();
            if abc.w >= 0.0 { abc.xyz() } else { -abc.xyz() }
        } else {
            break;
        };
        let farth_point_a = a.farthest_point_along(check_dir);
        let farth_point_b = b.farthest_point_along(-check_dir);
        let supp_point = farth_point_a - farth_point_b;
        // Check if new point crossed origin
        let supp_pt_check_dist = check_dir.dot(supp_point);
        if supp_pt_check_dist < 0.0 {
            return None;
        }
        supp_points.push(supp_point);
        if supp_point == glam::Vec3::ZERO {
            // println!("touch found");
            return Some(GjkPenetration {
                dir: check_dir,
                dist: 0.0,
            });
        }
    }
    // Check if simplex is a tetrahedron
    // If it is, find the max penetration or separation
    if supp_points.len() == 4 {
        let mut points = supp_points.clone();
        let points_len = points.len();
        let mut face_pts: Vec<_> = (0..points_len)
            .map(|i| [i, (i + 1) % points_len, (i + 2) % points_len])
            .collect();
        let mut pen_dir;
        let mut max_face_dist = f32::NEG_INFINITY;
        let mut epa_cycles = 0;
        'epa: loop {
            epa_cycles += 1;
            // Calculate tetrahedron faces
            let mut faces = vec![];
            for idxs in &face_pts {
                let mut tri_plane =
                    Triangle3d::from_abc(points[idxs[0]], points[idxs[1]], points[idxs[2]])
                        .plane_eq();
                if tri_plane.w < 0.0 {
                    tri_plane = -tri_plane;
                }
                faces.push(tri_plane);
            }
            // Find closest face
            let mut c_min_dist_face_idx = 0;
            for (i, face) in faces.iter().enumerate() {
                if face.w < faces[c_min_dist_face_idx].w {
                    c_min_dist_face_idx = i;
                }
            }
            let new_dir = -faces[c_min_dist_face_idx].xyz();
            let farth_point_a = a.farthest_point_along(new_dir);
            let farth_point_b = b.farthest_point_along(-new_dir);
            let new_point = farth_point_a - farth_point_b;
            let face_dist = faces[c_min_dist_face_idx].w;
            if face_dist - EPA_PROGRESS_EPSILON <= max_face_dist && epa_cycles > MIN_EPA_CYCLES {
                pen_dir = new_dir;
                max_face_dist = face_dist;
                break 'epa;
            } else {
                pen_dir = new_dir;
                max_face_dist = face_dist;
                for p in &points {
                    if *p == new_point {
                        break 'epa;
                    }
                }
                points = vec![
                    points[face_pts[c_min_dist_face_idx][0]],
                    points[face_pts[c_min_dist_face_idx][1]],
                    points[face_pts[c_min_dist_face_idx][2]],
                    new_point,
                ];
                face_pts = vec![[0, 1, 3], [1, 2, 3], [0, 2, 3]];
            }
        }
        return Some(GjkPenetration {
            dir: pen_dir,
            dist: max_face_dist,
        });
    } else {
        return None;
    }
}
