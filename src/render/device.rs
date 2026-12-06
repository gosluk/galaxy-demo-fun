use crate::simulation::{InitialScene, Simulation, LEGACY_CLOUD_LIMIT, MAX_CLOUD_PARTICLES};

const VRAM_RESERVE: u64 = 1 << 30;

pub(super) fn scene_limits(adapter: &wgpu::Adapter, scene: &InitialScene) -> Result<wgpu::Limits, String> {
    let supported = adapter.limits();
    let max_buffer = supported.max_buffer_size.min(u64::from(supported.max_storage_buffer_binding_size));
    let spare = scene.body_slot_count() - scene.bodies.len();
    let budget = available_vram(adapter);
    let max_count = match budget {
        Some(free) => {
            let max_count = affordable_count(spare, max_buffer, free.saturating_sub(VRAM_RESERVE));
            if scene.bodies.len() > LEGACY_CLOUD_LIMIT && scene.bodies.len() <= max_count {
                eprintln!("GPU memory: {} MiB available, 1024 MiB reserved, up to {max_count} starting bodies", free >> 20);
            }
            max_count
        }
        None => {
            let max_count = affordable_count(spare, max_buffer, u64::MAX).min(LEGACY_CLOUD_LIMIT);
            if scene.bodies.len() > max_count {
                return Err(format!(
                    "The adapter cannot verify the 1 GiB VRAM reserve or fit the body buffer. Use at most {max_count} starting particles on this adapter, or select a Vulkan adapter that reports its memory budget."
                ));
            }
            max_count
        }
    };
    if scene.bodies.len() > max_count {
        return Err(format!(
            "This scene exceeds the adapter's buffer limit or the VRAM budget with 1 GiB reserved. Use at most {max_count} starting particles with the current GPU memory budget."
        ));
    }

    let body_bytes = Simulation::body_buffer_size(scene.body_slot_count());
    let defaults = wgpu::Limits::default();
    Ok(wgpu::Limits {
        max_buffer_size: defaults.max_buffer_size.max(body_bytes),
        max_storage_buffer_binding_size: defaults.max_storage_buffer_binding_size.max(body_bytes as u32),
        ..defaults
    })
}

fn affordable_count(spare: usize, max_buffer: u64, budget: u64) -> usize {
    let mut low = 0;
    let mut high = MAX_CLOUD_PARTICLES;
    while low < high {
        let middle = low + (high - low).div_ceil(2);
        let slots = middle + spare;
        if Simulation::body_buffer_size(slots) <= max_buffer && Simulation::estimated_gpu_bytes(slots) <= budget {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    low
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn particle_capacity_checks_reserve_buffer_size_and_hard_cap() {
        let spare = 32_768;
        let count = 10_000_000;
        let size = Simulation::body_buffer_size(count + spare);
        let free = VRAM_RESERVE + Simulation::estimated_gpu_bytes(count + spare);
        assert_eq!(affordable_count(spare, size, u64::MAX), count);
        assert_eq!(affordable_count(spare, u64::MAX, free - VRAM_RESERVE), count);
        assert_eq!(affordable_count(spare, u64::MAX, free - VRAM_RESERVE - 1), count - 1);
        assert_eq!(affordable_count(spare, u64::MAX, u64::MAX), MAX_CLOUD_PARTICLES);
    }

    #[test]
    #[ignore = "manual GPU benchmark with up to sixteen million particles"]
    fn benchmark_large_cloud_physics() {
        use crate::{scenario::AVAILABLE, simulation::CollisionStats};
        use std::time::Instant;

        pollster::block_on(async {
            let adapter = wgpu::Instance::default().request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            }).await.expect("graphics adapter");
            let cloud = AVAILABLE.iter().find(|scenario| scenario.id == "hydrogen-cloud").unwrap();
            for (count, scale) in [(2_000_000, 1.0), (5_000_000, 1.0), (10_000_000, 1.0),
                (10_000_000, 0.75), (MAX_CLOUD_PARTICLES, 1.0)]
            {
                let values = cloud.launch_values(&["--particles".into(), count.to_string()]).unwrap();
                let mut scene = cloud.initial_scene(&values).unwrap();
                if scale != 1.0 {
                    for body in &mut scene.bodies {
                        for axis in &mut body.position_mass[..3] { *axis *= scale; }
                    }
                }
                let required_limits = scene_limits(&adapter, &scene).unwrap();
                let (device, queue) = request(&adapter, &wgpu::DeviceDescriptor {
                    required_limits, ..Default::default()
                }).await.unwrap();
                let simulation = Simulation::new(&device, &queue, &scene, CollisionStats::initial(&scene.bodies));
                drop(scene);
                let step = || {
                    let mut encoder = device.create_command_encoder(&Default::default());
                    simulation.step(&mut encoder);
                    device.poll(wgpu::Maintain::WaitForSubmissionIndex(queue.submit([encoder.finish()])));
                };
                step();
                let start = Instant::now();
                for _ in 0..3 { step(); }
                eprintln!("{count} particles, radius scale {scale}: {:.2} physics steps/s", 3.0 / start.elapsed().as_secs_f64());
            }
        });
    }
}

#[cfg(target_os = "linux")]
fn available_vram(adapter: &wgpu::Adapter) -> Option<u64> {
    use ash::vk;
    use wgpu::hal::vulkan::Api;

    // Query the same Vulkan physical device as the wgpu adapter, before allocating scene buffers.
    unsafe {
        adapter.as_hal::<Api, _, _>(|adapter| {
            let adapter = adapter?;
            let shared = adapter.shared_instance();
            if shared.instance_api_version() < vk::API_VERSION_1_1 {
                return None;
            }
            let instance = shared.raw_instance();
            let physical = adapter.raw_physical_device();
            let extensions = instance.enumerate_device_extension_properties(physical).ok()?;
            if !extensions.iter().any(|ext| std::ffi::CStr::from_ptr(ext.extension_name.as_ptr()) == vk::ExtMemoryBudgetFn::name()) {
                return None;
            }
            let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut properties = vk::PhysicalDeviceMemoryProperties2::builder().push_next(&mut budget).build();
            instance.get_physical_device_memory_properties2(physical, &mut properties);
            let memory = properties.memory_properties;
            memory.memory_heaps[..memory.memory_heap_count as usize].iter().enumerate()
                .filter(|(index, heap)| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) && budget.heap_budget[*index] > 0)
                .map(|(index, _)| budget.heap_budget[index].saturating_sub(budget.heap_usage[index]))
                .max()
        })
    }
}

#[cfg(not(target_os = "linux"))]
fn available_vram(_adapter: &wgpu::Adapter) -> Option<u64> {
    None
}

pub(super) async fn request(
    adapter: &wgpu::Adapter,
    desc: &wgpu::DeviceDescriptor<'_>,
) -> Result<(wgpu::Device, wgpu::Queue), wgpu::RequestDeviceError> {
    #[cfg(target_os = "linux")]
    match low_priority_device(adapter, desc) {
        Ok(Some(device)) => {
            eprintln!("GPU scheduling: Vulkan global priority LOW");
            return Ok(device);
        }
        Ok(None) => {}
        Err(error) => eprintln!("Could not enable low-priority GPU scheduling: {error}"),
    }
    eprintln!("GPU scheduling: driver default with idle gaps between submissions");
    adapter.request_device(desc, None).await
}

#[cfg(target_os = "linux")]
fn low_priority_device(
    adapter: &wgpu::Adapter,
    desc: &wgpu::DeviceDescriptor<'_>,
) -> Result<Option<(wgpu::Device, wgpu::Queue)>, String> {
    use ash::vk;
    use wgpu::hal::vulkan::Api;

    // wgpu 0.19 uses queue family 0 for both work and presentation.
    const FAMILY: u32 = 0;
    let features = desc.required_features;
    // Only Vulkan calls run inside the callback, while wgpu holds its adapter lock.
    let opened = unsafe {
        adapter.as_hal::<Api, _, _>(|adapter| {
            let Some(adapter) = adapter else { return Ok(None); };
            let shared = adapter.shared_instance();
            let instance = shared.raw_instance();
            let physical = adapter.raw_physical_device();
            let extension = vk::KhrGlobalPriorityFn::name();
            let available = instance.enumerate_device_extension_properties(physical)
                .map_err(|error| error.to_string())?;
            if shared.instance_api_version() < vk::API_VERSION_1_1
                || !available.iter().any(|p| std::ffi::CStr::from_ptr(p.extension_name.as_ptr()) == extension)
            {
                return Ok(None);
            }

            let mut priorities = vk::QueueFamilyGlobalPriorityPropertiesKHR::default();
            let mut families = vec![vk::QueueFamilyProperties2::default();
                instance.get_physical_device_queue_family_properties2_len(physical)];
            let Some(family) = families.get_mut(FAMILY as usize) else { return Ok(None); };
            *family = vk::QueueFamilyProperties2::builder().push_next(&mut priorities).build();
            instance.get_physical_device_queue_family_properties2(physical, &mut families);
            let supported = &priorities.priorities[..priorities.priority_count as usize];
            if !supported.contains(&vk::QueueGlobalPriorityKHR::LOW) {
                return Ok(None);
            }
            let mut priority = vk::DeviceQueueGlobalPriorityCreateInfoKHR::builder()
                .global_priority(vk::QueueGlobalPriorityKHR::LOW);
            let queues = [vk::DeviceQueueCreateInfo::builder()
                .queue_family_index(FAMILY).queue_priorities(&[0.0]).push_next(&mut priority).build()];
            let mut extensions = adapter.required_device_extensions(features);
            extensions.push(extension);
            let names: Vec<_> = extensions.iter().map(|name| name.as_ptr()).collect();
            let mut enabled = adapter.physical_device_features(&extensions, features);
            let info = enabled.add_to_device_create_builder(vk::DeviceCreateInfo::builder()
                .queue_create_infos(&queues).enabled_extension_names(&names));

            // Use the same adapter, queue family, extensions, and features for
            // creation and import. The HAL takes ownership of the raw device.
            let raw = instance.create_device(physical, &info, None).map_err(|error| error.to_string())?;
            adapter.device_from_raw(raw, true, &extensions, features, FAMILY, 0)
                .map(Some).map_err(|error| error.to_string())
        })
    }?;
    let Some(opened) = opened else { return Ok(None); };
    // `opened` came from this adapter with the features in `desc`.
    unsafe { adapter.create_device_from_hal::<Api>(opened, desc, None) }
        .map(Some)
        .map_err(|error| error.to_string())
}
