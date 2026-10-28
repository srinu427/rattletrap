use ash::vk;

pub struct GpuQueue {
    pub handle: vk::Queue,
    pub family: u32,
    pub cmd_pool: vk::CommandPool,
    pub cmd_buffers: Vec<vk::CommandBuffer>,
}

pub struct Queue {
    pub handle: vk::Queue,
    pub family: u32,
    pub cmd_pool: vk::CommandPool,
    pub cmd_buffers: Vec<vk::CommandBuffer>,
}

impl Queue {
    pub fn new(device: &ash::Device, queue: vk::Queue, queue_family: u32) -> anyhow::Result<Self> {
        let cmd_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                    .queue_family_index(queue_family),
                None,
            )?
        };
        Ok(Self {
            handle: queue,
            family: queue_family,
            cmd_pool,
            cmd_buffers: Default::default(),
        })
    }

    pub fn get_cmd_buffer(&mut self, device: &ash::Device) -> anyhow::Result<vk::CommandBuffer> {
        let cb = self.cmd_buffers.pop();
        let cb = match cb {
            Some(t) => t,
            None => {
                let mut cbs = unsafe {
                    device.allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_buffer_count(16)
                            .command_pool(self.cmd_pool)
                            .level(vk::CommandBufferLevel::PRIMARY),
                    )?
                };
                let cb = cbs.remove(0);
                self.cmd_buffers.extend(cbs);
                cb
            }
        };
        Ok(cb)
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        self.cmd_buffers.clear();
        unsafe {
            device.destroy_command_pool(self.cmd_pool, None);
        }
    }
}
