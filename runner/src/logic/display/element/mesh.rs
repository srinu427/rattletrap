use std::{fs, ops::Add};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[repr(C)]
pub struct Vertex {
    pub position: glam::Vec3,
    pub normal: glam::Vec3,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u16>,
}

impl Mesh {
    pub fn merge(meshes: Vec<Self>) -> Self {
        let mut out_mesh = Self {
            vertices: vec![],
            indices: vec![],
        };
        for mut mesh in meshes {
            let offset = out_mesh.vertices.len() as u16;
            for idx in &mut mesh.indices {
                *idx += offset;
            }
            out_mesh.vertices.extend(mesh.vertices);
            out_mesh.indices.extend(mesh.indices);
        }
        out_mesh
    }

    pub fn new_rectangle(c: glam::Vec3, x: glam::Vec3, y: glam::Vec3) -> Self {
        let normal = x.cross(y).normalize();
        let vertices = [c + x + y, c - x + y, c - x - y, c + x - y]
            .into_iter()
            .map(|position| Vertex { position, normal })
            .collect();
        let indices = vec![0, 1, 2, 2, 3, 0];
        Self { vertices, indices }
    }

    pub fn new_cube(c: glam::Vec3, x: glam::Vec3, y: glam::Vec3, z: f32) -> Self {
        let z = z * x.cross(y).normalize();
        let rects = vec![
            Self::new_rectangle(c + x, y, z),
            Self::new_rectangle(c - x, z, y),
            Self::new_rectangle(c + y, z, x),
            Self::new_rectangle(c - y, x, z),
            Self::new_rectangle(c + z, x, y),
            Self::new_rectangle(c - z, y, x),
        ];
        Self::merge(rects)
    }

    pub fn load_from_ron_file(path: &str) -> anyhow::Result<Self> {
        let file_bytes = fs::read(path)?;
        let mesh = ron::de::from_bytes(&file_bytes)?;
        Ok(mesh)
    }
}
