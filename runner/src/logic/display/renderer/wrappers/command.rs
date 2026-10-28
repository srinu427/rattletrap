use ash::vk;
use gpu_allocator::vulkan::Allocation;

use crate::logic::display::renderer::wrappers::device::Device;

pub struct CommandRecorder {
    handle: vk::CommandBuffer,
    preserve_buffers: Vec<(vk::Buffer, Allocation)>,
    is_recording: bool,
}

impl CommandRecorder {
    pub fn begin(&mut self, device: &ash::Device) -> anyhow::Result<()> {
        if !self.is_recording {
            unsafe {
                device.begin_command_buffer(
                    self.handle,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
            }
            self.is_recording = true;
        }
        Ok(())
    }

    pub fn end(&mut self, device: &ash::Device) -> anyhow::Result<()> {
        if self.is_recording {
            unsafe {
                device.end_command_buffer(self.handle)?;
            }
            self.is_recording = false;
        }
        Ok(())
    }

    pub fn copy_b2b(
        &mut self,
        device: &Device,
        src: vk::Buffer,
        src_offset: u64,
        dst: vk::Buffer,
        dst_offset: u64,
        size: u64,
    ) -> anyhow::Result<()> {
        self.begin(&device.device)?;
        unsafe {
            device.device.cmd_copy_buffer(
                self.handle,
                src,
                dst,
                &[vk::BufferCopy::default()
                    .src_offset(src_offset)
                    .dst_offset(dst_offset)
                    .size(size)],
            );
            device.device.cmd_pipeline_barrier(
                self.handle,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::BY_REGION,
                &[],
                &[vk::BufferMemoryBarrier::default()
                    .buffer(dst)
                    .dst_access_mask(vk::AccessFlags::default())
                    .dst_queue_family_index(device.graphics_q.family)
                    .offset(dst_offset)
                    .size(size)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .src_queue_family_index(device.graphics_q.family)],
                &[],
            );
        }
        Ok(())
    }

    pub fn preserve_buffer(&mut self, buffer: vk::Buffer, allocation: Allocation) {
        self.preserve_buffers.push((buffer, allocation));
    }
}
