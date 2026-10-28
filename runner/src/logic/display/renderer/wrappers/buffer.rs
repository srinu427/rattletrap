use std::marker::PhantomData;

use anyhow::Context;
use ash::vk;
use bytemuck::Pod;
use gpu_allocator::{
    MemoryLocation,
    vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator},
};

use crate::logic::display::renderer::wrappers::{command::CommandRecorder, device::Device};

fn create_buffer(
    device: &ash::Device,
    allocator: &mut Allocator,
    mut usage: vk::BufferUsageFlags,
    size: u64,
    cpu_write: bool,
) -> anyhow::Result<(vk::Buffer, Allocation)> {
    usage |= vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    let buffer = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default().size(size).usage(usage),
            None,
        )?
    };
    let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
    let allocation = allocator.allocate(&AllocationCreateDesc {
        name: &format!("buffer_{:?}", buffer),
        requirements,
        location: if cpu_write {
            MemoryLocation::CpuToGpu
        } else {
            MemoryLocation::GpuOnly
        },
        linear: true,
        allocation_scheme: AllocationScheme::GpuAllocatorManaged,
    })?;
    unsafe {
        device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset())?;
    }
    Ok((buffer, allocation))
}

fn write_data_wrapper(
    device: &mut Device,
    command_recorder: &mut CommandRecorder,
    buffer: vk::Buffer,
    allocation: &mut Allocation,
    offset: usize,
    data: &[u8],
) -> anyhow::Result<()> {
    if device.gpu_info.unified_mem {
        let alloc_mem = allocation
            .mapped_slice_mut()
            .with_context(|| "allocation's memory isn't accessible by host")?;
        alloc_mem[offset..(offset + data.len())].copy_from_slice(data);
    } else {
        let (stage_buffer, mut stage_allocation) = create_buffer(
            &device.device,
            &mut device.allocator,
            vk::BufferUsageFlags::TRANSFER_SRC,
            data.len() as _,
            true,
        )?;
        let alloc_mem = stage_allocation
            .mapped_slice_mut()
            .with_context(|| "stage buffer memory isn't accessible by host")?;
        alloc_mem[..data.len()].copy_from_slice(data);
        command_recorder.copy_b2b(
            &device,
            stage_buffer,
            0,
            buffer,
            offset as _,
            data.len() as _,
        )?;
        command_recorder.preserve_buffer(stage_buffer, stage_allocation);
    }
    Ok(())
}

pub struct GpuObj<T: Pod> {
    pub handle: vk::Buffer,
    pub allocation: Option<Allocation>,
    _phantom_data: PhantomData<T>,
}

impl<T: Pod> GpuObj<T> {
    pub fn new(device: &mut Device, usage: vk::BufferUsageFlags) -> anyhow::Result<Self> {
        let size = size_of::<T>();
        let (handle, allocation) = create_buffer(
            &device.device,
            &mut device.allocator,
            usage,
            size as u64,
            device.gpu_info.unified_mem,
        )?;
        Ok(Self {
            handle,
            allocation: Some(allocation),
            _phantom_data: Default::default(),
        })
    }

    pub fn write(
        &mut self,
        device: &mut Device,
        command_recorder: &mut CommandRecorder,
        data: &T,
    ) -> anyhow::Result<()> {
        write_data_wrapper(
            device,
            command_recorder,
            self.handle,
            self.allocation
                .as_mut()
                .with_context(|| "GpuObj is already destroyed")?,
            0,
            bytemuck::bytes_of(data),
        )?;
        Ok(())
    }

    pub fn destroy(&mut self, device: &mut Device) {
        if let Some(allocation) = self.allocation.take() {
            unsafe {
                device.device.destroy_buffer(self.handle, None);
            }
            if let Err(e) = device.allocator.free(allocation) {
                log::warn!("GpuObj allocation free error: {e}")
            }
        }
    }
}

pub struct GpuVec<T> {
    pub handle: vk::Buffer,
    pub allocation: Option<Allocation>,
    pub len: usize,
    pub capacity: usize,
    usage: vk::BufferUsageFlags,
    _phantom_data: PhantomData<T>,
}

impl<T: Pod> GpuVec<T> {
    pub fn new(device: &mut Device, usage: vk::BufferUsageFlags) -> anyhow::Result<Self> {
        let size = size_of::<T>();
        let (handle, allocation) = create_buffer(
            &device.device,
            &mut device.allocator,
            usage,
            size as u64,
            device.gpu_info.unified_mem,
        )?;
        Ok(Self {
            handle,
            allocation: Some(allocation),
            len: 0,
            capacity: 1,
            usage,
            _phantom_data: Default::default(),
        })
    }

    fn grow(
        &mut self,
        device: &mut Device,
        command_recorder: &mut CommandRecorder,
        min_size: usize,
    ) -> anyhow::Result<()> {
        if self.capacity > min_size {
            return Ok(());
        }
        let size = size_of::<T>();
        let new_capacity = min_size.next_power_of_two();
        let (new_buffer, new_allocation) = create_buffer(
            &device.device,
            &mut device.allocator,
            self.usage,
            (new_capacity * size) as _,
            device.gpu_info.unified_mem,
        )?;

        todo!()
    }

    pub fn destroy(&mut self, device: &mut Device) {
        if let Some(allocation) = self.allocation.take() {
            unsafe {
                device.device.destroy_buffer(self.handle, None);
            }
            if let Err(e) = device.allocator.free(allocation) {
                log::warn!("GpuVec allocation free error: {e}")
            }
        }
    }
}
