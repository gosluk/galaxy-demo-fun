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
