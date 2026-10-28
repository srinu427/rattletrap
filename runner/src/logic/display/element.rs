pub mod button;
pub mod light;
pub mod mesh;
pub mod pbr_material;

pub enum Element2D {
    TextLabel(String),
    Button(button::Button),
}

pub enum Element3D {
    Transform(glam::Mat4),
    MeshPbr {
        mesh: mesh::Mesh,
        base_material: pbr_material::PbrMaterial,
    },
    Light(light::Light),
}

#[derive(Debug, Clone)]
pub struct TreeNode {
    pub idx: usize,
    pub children: Vec<usize>,
}

pub struct ElementTree {
    pub elements: Vec<Element3D>,
    pub root_node: TreeNode,
}
