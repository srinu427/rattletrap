use std::mem::ManuallyDrop;

use anyhow::Context;
use ash::{khr, vk};
use gpu_allocator::vulkan::Allocator;

use crate::logic::display::renderer::wrappers::{
    instance::InstanceSafe, queue::Queue, semaphore::TimelineSemaphorePool,
};

#[derive(Debug)]
pub struct AdapterInfo {
    pub gpu: vk::PhysicalDevice,
    pub name: String,
    pub vram: u64,
    pub graphics_qf: u32,
    pub unified_mem: bool,
}

pub fn select_adapter(
    instance: &ash::Instance,
    surface_instance: &khr::surface::Instance,
    surface: vk::SurfaceKHR,
) -> anyhow::Result<AdapterInfo> {
    let gpus = unsafe { instance.enumerate_physical_devices()? };
    let mut supported_gpus = vec![];
    for gpu in &gpus {
        let qf_props = unsafe { instance.get_physical_device_queue_family_properties(*gpu) };
        let graphics_qf = qf_props
            .into_iter()
            .enumerate()
            .filter(|(_idx, props)| props.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .filter(|(idx, _props)| unsafe {
                surface_instance
                    .get_physical_device_surface_support(*gpu, *idx as _, surface)
                    .unwrap_or(false)
            })
            .max_by_key(|(_idx, props)| props.queue_count);
        if let Some((qf, qf_prop)) = graphics_qf {
            let gpu_props = unsafe { instance.get_physical_device_properties(*gpu) };
            let mem_props = unsafe { instance.get_physical_device_memory_properties(*gpu) };
            supported_gpus.push((gpu, qf, qf_prop, gpu_props, mem_props));
        }
    }
    supported_gpus.sort_by_key(|g| {
        g.4.memory_heaps_as_slice()
            .iter()
            .map(|h| h.size)
            .sum::<u64>()
    });
    let selected_gpu = supported_gpus
        .iter()
        .find(|g| g.3.device_type == vk::PhysicalDeviceType::DISCRETE_GPU)
        .unwrap_or(supported_gpus.first().context("no supported gpus found")?);
    let gpu_name = selected_gpu
        .3
        .device_name_as_c_str()
        .map_or("UNKNOWN_DEVICE_NAME".to_string(), |cs| {
            cs.to_string_lossy().to_string()
        });
    let mut gpu_vram = 0;
    for mh in selected_gpu.4.memory_heaps_as_slice() {
        if mh.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            gpu_vram += mh.size;
        }
    }
    let mut gpu_unified_mem = false;
    for mt in selected_gpu.4.memory_types_as_slice() {
        if mt
            .property_flags
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            && mt
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            gpu_unified_mem = true;
            break;
        }
    }
    Ok(AdapterInfo {
        gpu: *selected_gpu.0,
        name: gpu_name,
        vram: gpu_vram,
        graphics_qf: selected_gpu.1 as _,
        unified_mem: gpu_unified_mem,
    })
}

fn get_device_extensions() -> Vec<*const i8> {
    vec![
        khr::swapchain::NAME.as_ptr(),
        // ext::descriptor_indexing::NAME.as_ptr(),
        // khr::dynamic_rendering::NAME.as_ptr(),
        #[cfg(target_os = "macos")]
        khr::portability_subset::NAME.as_ptr(),
    ]
}

fn create_device(
    instance: &ash::Instance,
    selected_gpu: &AdapterInfo,
) -> anyhow::Result<(ash::Device, vk::Queue)> {
    let queue_priorities = [1.0];
    let queue_infos = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(selected_gpu.graphics_qf)
        .queue_priorities(&queue_priorities)];
    let device_extensions = get_device_extensions();
    let mut device_12_features = vk::PhysicalDeviceVulkan12Features::default()
        // .descriptor_indexing(true)
        // .runtime_descriptor_array(true)
        // .shader_sampled_image_array_non_uniform_indexing(true)
        // .descriptor_binding_sampled_image_update_after_bind(true)
        // .descriptor_binding_partially_bound(true)
        // .descriptor_binding_variable_descriptor_count(true)
        .timeline_semaphore(true);
    let device_features = vk::PhysicalDeviceFeatures::default();
    let device_create_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_infos)
        .enabled_extension_names(&device_extensions)
        .enabled_features(&device_features)
        .push_next(&mut device_12_features);
    let device = unsafe {
        instance
            .create_device(selected_gpu.gpu, &device_create_info, None)
            .context("vk device creation failed")?
    };
    let gfx_queue = unsafe { device.get_device_queue(selected_gpu.graphics_qf, 0) };
    Ok((device, gfx_queue))
}

pub struct Device {
    pub timeline_semaphore_pool: TimelineSemaphorePool,
    pub allocator: ManuallyDrop<Allocator>,
    pub graphics_q: Queue,
    pub swapchain_device: khr::swapchain::Device,
    pub device: ash::Device,
    pub gpu_info: AdapterInfo,
    pub inst: InstanceSafe,
}

impl Drop for Device {
    fn drop(&mut self) {
        self.timeline_semaphore_pool.destroy(&self.device);
        self.graphics_q.destroy(&self.device);
        unsafe {
            drop(ManuallyDrop::take(&mut self.allocator));
            self.device.destroy_device(None);
        }
    }
}
