use serde::{Deserialize, Serialize};

#[repr(C)]
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default)]
pub struct PbrMaterial {
    // --- 16-byte Aligned Fields (Vec4 / Color4) ---
    pub base_color: glam::Vec4,
    pub specular_color: glam::Vec4,
    pub transmission_color: glam::Vec4,
    pub subsurface_color: glam::Vec4,
    pub coat_color: glam::Vec4,
    pub fuzz_color: glam::Vec4,
    pub emission_color: glam::Vec4,

    // --- 16-byte Aligned Groups (Vec3 + f32 scalar filler) ---
    pub transmission_scatter: glam::Vec3,
    pub transmission_scatter_anisotropy: f32, // Fills 4-byte padding after Vec3

    pub subsurface_radius_scale: glam::Vec3,
    pub subsurface_scatter_anisotropy: f32, // Fills 4-byte padding after Vec3

    // --- 4-byte Scalar Fields (f32 / u32) ---
    pub base_weight: f32,
    pub base_metalness: f32,
    pub base_diffuse_roughness: f32,
    pub specular_weight: f32,

    pub specular_roughness: f32,
    pub specular_roughness_anisotropy: f32,
    pub specular_ior: f32,
    pub transmission_weight: f32,

    pub transmission_depth: f32,
    pub transmission_dispersion_scale: f32,
    pub transmission_dispersion_abbe_number: f32,
    pub subsurface_weight: f32,

    pub subsurface_radius: f32,
    pub coat_weight: f32,
    pub coat_roughness: f32,
    pub coat_roughness_anisotropy: f32,

    pub coat_ior: f32,
    pub coat_darkening: f32,
    pub fuzz_weight: f32,
    pub fuzz_roughness: f32,

    pub emission_luminance: f32,
    pub thin_film_weight: f32,
    pub thin_film_thickness: f32,
    pub thin_film_ior: f32,

    pub geometry_opacity: f32,
    pub geometry_thin_walled: u32,
    pub _pad0: f32, // Padding to bring total struct size to a multiple of 16 bytes
    pub _pad1: f32,
}

impl PbrMaterial {
    /// Creates a material with default values adhering to the OpenPBR specification.
    pub fn open_pbr() -> Self {
        Self {
            // Base
            base_color: glam::Vec4::new(0.8, 0.8, 0.8, 1.0),
            base_weight: 1.0,
            base_metalness: 0.0,
            base_diffuse_roughness: 0.0,

            // Specular
            specular_color: glam::Vec4::ONE,
            specular_weight: 1.0,
            specular_roughness: 0.3,
            specular_roughness_anisotropy: 0.0,
            specular_ior: 1.5,

            // Transmission
            transmission_color: glam::Vec4::ONE,
            transmission_weight: 0.0,
            transmission_depth: 0.0,
            transmission_scatter: glam::Vec3::ZERO,
            transmission_scatter_anisotropy: 0.0,
            transmission_dispersion_scale: 0.0,
            transmission_dispersion_abbe_number: 20.0,

            // Subsurface
            subsurface_color: glam::Vec4::ONE,
            subsurface_weight: 0.0,
            subsurface_radius: 1.0,
            subsurface_radius_scale: glam::Vec3::ONE,
            subsurface_scatter_anisotropy: 0.0,

            // Coat
            coat_color: glam::Vec4::ONE,
            coat_weight: 0.0,
            coat_roughness: 0.0,
            coat_roughness_anisotropy: 0.0,
            coat_ior: 1.6,
            coat_darkening: 1.0,

            // Fuzz
            fuzz_color: glam::Vec4::ONE,
            fuzz_weight: 0.0,
            fuzz_roughness: 0.5,

            // Emission
            emission_color: glam::Vec4::ONE,
            emission_luminance: 0.0,

            // Thin Film
            thin_film_weight: 0.0,
            thin_film_thickness: 0.5, // 0.5 micrometers (500nm)
            thin_film_ior: 1.5,

            // Geometry
            geometry_opacity: 1.0,
            geometry_thin_walled: 0,

            // Padding
            _pad0: 0.0,
            _pad1: 0.0,
        }
    }
}

impl Default for PbrMaterial {
    fn default() -> Self {
        Self::open_pbr()
    }
}
