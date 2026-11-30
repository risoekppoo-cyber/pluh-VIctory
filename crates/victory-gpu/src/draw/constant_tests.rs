use super::*;

#[test]
fn a_table_consumer_reads_its_preceding_gpu_writer() {
    let Some(host) = crate::host::host() else {
        assert!(std::env::var_os("VICTORY_TEST_NEED_HOST").is_none());
        return;
    };
    let list = host.new_list().unwrap();
    if !list.accepts_produced_constants() {
        return;
    }
    #[repr(align(256))]
    struct Guest([u32; 128]);
    let mut guest = Box::new(Guest([7; 128]));
    let address = guest.0.as_mut_ptr() as u64;
    crate::shadow::register(address as usize, address, 512);
    let writer = crate::shadow::find(address, 256).unwrap();
    #[repr(C)]
    struct HeapDesc(D3D12_DESCRIPTOR_HEAP_DESC, [u64; 2]);
    let desc = HeapDesc(
        D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 3,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            ..Default::default()
        },
        [0; 2],
    );
    let mut object = std::ptr::null();
    let null = std::ptr::null();
    assert_eq!(
        crate::descriptor::create_heap(
            null,
            (&raw const desc).cast(),
            std::ptr::from_ref(&ID3D12DescriptorHeap::IID).cast(),
            &mut object
        ),
        0
    );
    let heap = crate::descriptor::heap(object);
    crate::descriptor::create_cbv(
        null,
        &[address as u32, (address >> 32) as u32, 256, 0],
        heap.start,
    );
    let mut state = State::default();
    state.set_heaps(&[object]);
    state.set_table(true, 1, heap.start);
    let used = [UsedResource {
        root: RootType::Table,
        slot: 1,
        table_offset_dwords: 0,
        kind: ResourceType::Cbv,
        lower_bound: 0,
        stride: 0,
        dwords: 8,
        user_data: 0,
        written: false,
    }];
    let plan = TablePlan::new(&used, &[]);
    let bind = |state: &mut State| state.tables(&list, &plan, true)[0].1 / 32;
    let first = bind(&mut state);

    let source = r#"
        cbuffer Values : register(b0) { uint value; };
        cbuffer Input : register(b1) { uint replacement; };
        RWByteAddressBuffer result : register(u0);
        [RootSignature("DescriptorTable(CBV(b0)), UAV(u0), RootConstants(num32BitConstants=1,b1)")]
        [numthreads(1,1,1)] void main() { result.Store(0, replacement != 0 ? replacement : value); }
    "#;
    let code = crate::host::compile(
        source,
        windows::core::s!("main"),
        windows::core::s!("cs_5_1"),
    )
    .unwrap();
    let (out, mapped) = host.shared_buffer(1024).unwrap();
    let descriptor_heap = heap.host().unwrap();
    // Heap setup probes the driver's descriptor limit before creating its
    // smaller fallback. Check the commands below in their own debug scope.
    if std::env::var_os("VICTORY_D3D12_DEBUG").is_some() {
        let _ = host.log_messages();
    }
    // SAFETY: the objects and mappings outlive execution; each dispatch
    // writes four bytes inside its own output slice.
    unsafe {
        let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).unwrap();
        let pso: ID3D12PipelineState = host
            .device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })
            .unwrap();
        list.list.SetPipelineState(&pso);
        list.list.SetComputeRootSignature(&root);
        list.list
            .SetDescriptorHeaps(&[Some(descriptor_heap.heap.clone())]);
        let dispatch = |index, output, replacement| {
            list.list
                .SetComputeRootDescriptorTable(0, descriptor_heap.gpu_handle(index));
            list.list.SetComputeRootUnorderedAccessView(1, output);
            list.list.SetComputeRoot32BitConstant(2, replacement, 0);
            list.list.Dispatch(1, 1, 1);
        };
        dispatch(first, out.GetGPUVirtualAddress(), 0);
        // Write a distinct value on the GPU, declaring the same live writer as
        // a skinning dispatch. Title bytes still contain 7 at recording time.
        list.begin_constant_dispatch();
        writer.refresh(&list, address, 256);
        writer.gpu_writes(&list, address, 256);
        dispatch(first, writer.gpu(address), 42);
        list.end_constant_dispatch(true);
        assert_eq!(bind(&mut state), first, "unpublished write");
        list.list.ResourceBarrier(&[crate::host::transition(
            &writer.buffer,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )]);
        list.publish_constant_writes();
        let second = bind(&mut state);
        dispatch(second, out.GetGPUVirtualAddress() + 256, 0);
        // A dropped dispatch cannot become the latest GPU writer.
        list.begin_constant_dispatch();
        writer.gpu_writes(&list, address, 256);
        list.end_constant_dispatch(false);
        list.publish_constant_writes();
        assert_eq!(bind(&mut state), second);

        list.begin_constant_dispatch();
        writer.gpu_writes(&list, address, 256);
        dispatch(first, writer.gpu(address), 84);
        list.end_constant_dispatch(true);
        list.list.ResourceBarrier(&[crate::host::transition(
            &writer.buffer,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )]);
        list.publish_constant_writes();
        let latest = bind(&mut state);
        assert_ne!(latest, second);
        dispatch(latest, out.GetGPUVirtualAddress() + 512, 0);
        dispatch(second, out.GetGPUVirtualAddress() + 768, 0);
        // A partial newer alias or an in-place write prevents selecting a
        // single owner for the full view. An unrelated range leaves it live.
        list.forget_constant_producer(address as usize + 256, 64);
        assert_eq!(bind(&mut state), latest);
        list.forget_constant_producer(address as usize + 128, 32);
        assert_ne!(bind(&mut state), latest);
        list.close();
        if std::env::var_os("VICTORY_D3D12_DEBUG").is_some() {
            assert_eq!(host.log_messages(), None, "D3D12 command recording error");
        }
        host.execute(&[&list]);
        assert_eq!(mapped.cast::<u32>().read(), 7);
        assert_eq!(mapped.add(256).cast::<u32>().read(), 42);
        assert_eq!(mapped.add(512).cast::<u32>().read(), 84);
        assert_eq!(mapped.add(768).cast::<u32>().read(), 42);
    }
    state.reset(null);
    type Release = extern "system" fn(This) -> u32;
    crate::object::slot::<Release>(object, 0x10)(object);
    crate::shadow::unregister(address as usize, address);
}
