use ash::vk;

pub struct TimelineSemaphore {
    handle: vk::Semaphore,
    value: u64,
}

pub struct TimelineSemaphorePool {
    allocated: Vec<TimelineSemaphore>,
}

impl TimelineSemaphorePool {
    pub fn new(&mut self, device: &ash::Device) -> anyhow::Result<TimelineSemaphore> {
        let timeline_semaphore = match self.allocated.pop() {
            Some(t) => t,
            None => {
                let handle = unsafe {
                    device.create_semaphore(
                        &vk::SemaphoreCreateInfo::default().push_next(
                            &mut vk::SemaphoreTypeCreateInfo::default()
                                .semaphore_type(vk::SemaphoreType::TIMELINE)
                                .initial_value(0),
                        ),
                        None,
                    )?
                };
                TimelineSemaphore { handle, value: 0 }
            }
        };
        Ok(timeline_semaphore)
    }

    pub fn reclaim(&mut self, timeline_semaphore: TimelineSemaphore) {
        self.allocated.push(timeline_semaphore);
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        for tl_sem in self.allocated.drain(..) {
            unsafe {
                device.destroy_semaphore(tl_sem.handle, None);
            }
        }
    }
}
