use std::sync::Arc;

use bitflags::bitflags;
use winit::window::Window;

pub trait Loader {
    fn is_supported(&self) -> bool;
}

pub trait Device: Sized {
    fn new(window: &Arc<Window>) -> Option<Self>;
}

bitflags! {
    pub struct BufferUsageFlags: u32 {
        const VBO = 1;
        const IBO = 1 << 1;
        const UNIFORM = 1 << 2;
        const STORAGE = 1 << 3;
    }
}

pub struct BufferInfo {
    pub size: u64,
    pub usage: BufferUsageFlags,
}

pub trait Buffer {
    fn size(&self) -> u64;
    fn usage(&self) -> BufferUsageFlags;
}

bitflags! {
    pub struct ImageUsageFlags: u32 {
        const SAMPLED = 1;
        const STORAGE = 1 << 1;
        const COPY_DST = 1 << 2;
    }
}

pub enum Imagetype {
    E2d,
}

pub enum ImageFormat {
    Rgba8,
    Bgra8,
    Rgba8Srgb,
    Bgra8Srgb,
    Rgba10,
    Bgra10,
    Rgba16,
}

pub struct ImageInfo {
    pub format: ImageFormat,
    pub type_: Imagetype,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    // pub layers: u32,
    // pub mip_levels: u32,
    pub usage: ImageUsageFlags,
}

pub trait Image {
    fn format(&self) -> ImageFormat;
    fn type_(&self) -> Imagetype;
    fn width(&self) -> u32;
    fn height(&self) -> u32;
    fn depth(&self) -> u32;
    // fn layers(&self) -> u32;
    // fn mip_levels(&self) -> u32;
    fn usage(&self) -> ImageUsageFlags;
}

pub enum ImageViewType {
    E2d,
    ECube,
}

pub struct ImageViewInfo {
    pub type_: ImageViewType,
    // pub layer_range: Range<u32>,
    // pub level_range: Range<u32>,
}

pub trait ImageView {}

pub enum ShaderType {
    Vertex,
    Fragment,
}

pub enum LoadOp {
    None,
    Load,
    Clear,
}

pub enum StoreOp {
    None,
    Store,
}

pub enum CompareOp {
    Less,
    LessOrEq,
    Eq,
    Greater,
    GreaterOrEq,
}

pub struct ColorAttachmentInfo {
    pub format: ImageFormat,
    pub load_op: LoadOp,
    pub store_op: StoreOp,
}

pub struct DepthAttachmentInfo {
    pub format: ImageFormat,
    pub load_op: LoadOp,
    pub store_op: StoreOp,
    pub compare_op: CompareOp,
}

pub struct GraphicsPipelineInfo {
    pub vs_path: String,
    pub fs_path: String,
    pub color_attachments: Vec<ColorAttachmentInfo>,
    pub depth_attachment: Option<DepthAttachmentInfo>,
}

pub trait GraphicsPipeline {}

pub enum RenderCommand {
    Draw,
}

pub trait CommandRecorder: Sized {
    type TF: TaskFuture;
    type B: Buffer;
    type I: Image;

    fn run(self) -> Self::TF;
    fn run_multiple(recorders: Vec<Self>) -> Self::TF;

    fn write_to_buffer(&mut self, buffer: &mut Self::B, offset: u64, data: &[u8]);
    fn write_to_image(&mut self, image: &mut Self::I, data: &[u8]);
    fn copy_buffer_to_buffer(
        &mut self,
        src: &mut Self::B,
        dst: &mut Self::B,
        offset: u64,
        len: u64,
    );
    fn copy_buffer_to_image(&mut self, src: &mut Self::B, dst: &mut Self::I, offset: u64);
}

pub trait TaskFuture {
    fn wait(self);
}
