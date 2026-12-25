#[derive(Debug, Clone, Copy)]
pub struct Line3d {
    pub points: [glam::Vec3; 2],
}

impl Line3d {
    pub fn dir(&self) -> glam::Vec3 {
        self.points[1] - self.points[0]
    }
}

#[derive(Debug, Clone)]
pub struct Triangle3d {
    pub points: [glam::Vec3; 3],
}

impl Triangle3d {
    pub fn from_abc(a: glam::Vec3, b: glam::Vec3, c: glam::Vec3) -> Self {
        Self { points: [a, b, c] }
    }

    pub fn normal(&self) -> glam::Vec3 {
        (self.points[2] - self.points[0]).cross(self.points[1] - self.points[0])
    }

    pub fn plane_eq(&self) -> glam::Vec4 {
        let normal = self.normal();
        glam::Vec4::from((normal, -normal.dot(self.points[0])))
    }

    pub fn circumcenter(&self) -> glam::Vec3 {
        (self.points[0] + self.points[1] + self.points[2]) / 3.0
    }
}

#[derive(Debug, Clone)]
pub struct Sphere {
    pub center: glam::Vec3,
    pub radius: f32,
}

#[derive(Debug, Clone)]
pub struct Hull {
    pub vertices: Vec<glam::Vec3>,
    pub triangles: Vec<[usize; 3]>,
}

impl Hull {
    pub fn vertex_center(&self) -> glam::Vec3 {
        let mut out = glam::Vec3::ZERO;
        for v in &self.vertices {
            out += v / self.vertices.len() as f32;
        }
        out
    }
}
