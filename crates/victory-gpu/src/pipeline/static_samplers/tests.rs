//! NewtonMiles’s cross-process point/linear filter readback probe.
use super::*;
use windows::core::{HSTRING, Interface, PCWSTR};
/// Runs a minimal compute shader that samples a 2x1 `[0.0, 1.0]` texture at
/// `u = 0.5` through static sampler `s0` (linear -> `0.5`, point -> `0.0` or
/// `1.0`), returning the sampled float.
fn run_static_sampler_probe(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    pso: &ID3D12PipelineState,
    uav_param: u32,
) -> f32 {
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
    };
    // SAFETY: self-contained D3D12 probe on a local device, synced by fence before drop.
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .unwrap();
        let alloc: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .unwrap();
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, Some(pso))
            .unwrap();

        let heap_props = |ty| D3D12_HEAP_PROPERTIES {
            Type: ty,
            ..Default::default()
        };
        let buf_desc = |size, flags| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let mut tex: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &heap_props(D3D12_HEAP_TYPE_DEFAULT),
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 2,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R32_FLOAT,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut tex,
            )
            .unwrap();
        let tex = tex.unwrap();

        let mut upload: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &heap_props(D3D12_HEAP_TYPE_UPLOAD),
                D3D12_HEAP_FLAG_NONE,
                &buf_desc(256, D3D12_RESOURCE_FLAG_NONE),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut upload,
            )
            .unwrap();
        let upload = upload.unwrap();
        let mut ptr = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut ptr)).unwrap();
        let floats = std::slice::from_raw_parts_mut(ptr.cast::<f32>(), 2);
        floats[0] = 0.0;
        floats[1] = 1.0;
        upload.Unmap(0, None);

        let mut uav_buf: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &heap_props(D3D12_HEAP_TYPE_DEFAULT),
                D3D12_HEAP_FLAG_NONE,
                &buf_desc(256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                None,
                &mut uav_buf,
            )
            .unwrap();
        let uav_buf = uav_buf.unwrap();

        let mut readback: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &heap_props(D3D12_HEAP_TYPE_READBACK),
                D3D12_HEAP_FLAG_NONE,
                &buf_desc(256, D3D12_RESOURCE_FLAG_NONE),
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )
            .unwrap();
        let readback = readback.unwrap();

        let srv_heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .unwrap();
        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_FLOAT,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        };
        device.CreateShaderResourceView(
            &tex,
            Some(&srv_desc),
            srv_heap.GetCPUDescriptorHandleForHeapStart(),
        );

        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&tex),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&upload),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R32_FLOAT,
                        Width: 2,
                        Height: 1,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
        let barrier = |res: &ID3D12Resource, before, after| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::transmute_copy(res),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        };
        list.ResourceBarrier(&[barrier(
            &tex,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )]);
        list.SetDescriptorHeaps(&[Some(srv_heap.clone())]);
        list.SetComputeRootSignature(root);
        if uav_param == 1 {
            list.SetComputeRootDescriptorTable(0, srv_heap.GetGPUDescriptorHandleForHeapStart());
        }
        list.SetComputeRootUnorderedAccessView(uav_param, uav_buf.GetGPUVirtualAddress());
        list.Dispatch(1, 1, 1);
        list.ResourceBarrier(&[barrier(
            &uav_buf,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyBufferRegion(&readback, 0, &uav_buf, 0, 4);
        list.Close().unwrap();

        let cmd_list: ID3D12CommandList = list.cast().unwrap();
        queue.ExecuteCommandLists(&[Some(cmd_list)]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 1).unwrap();
        while fence.GetCompletedValue() < 1 {
            std::thread::yield_now();
        }

        let mut out_ptr = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut out_ptr)).unwrap();
        let value = *out_ptr.cast::<f32>();
        readback.Unmap(0, None);
        value
    }
}

/// Cross-process real-GPU test: a PSO cached in `ID3D12PipelineLibrary` with
/// a linear static sampler keeps linear filtering in a second process that
/// registers a point sampler first, once `static-samplers.bin` is
/// pre-registered right after `D3D12CreateDevice`.
#[test]
fn static_sampler_preregistration_preserves_filter_across_processes() {
    const SHADER_51: &str = "
        Texture2D<float> src : register(t0);
        RWStructuredBuffer<float> dst : register(u0);
        SamplerState samp : register(s0);
        [numthreads(1, 1, 1)]
        void main() { dst[0] = src.SampleLevel(samp, float2(0.5, 0.5), 0); }
    ";
    const SHADER_66: &str = "
        RWStructuredBuffer<float> dst : register(u0);
        SamplerState p0 : register(s0, space1);
        SamplerState p1 : register(s1, space1);
        [numthreads(1, 1, 1)]
        void main() {
            Texture2D<float> src = ResourceDescriptorHeap[0];
            float a = src.SampleLevel(p0, float2(0.5, 0.5), 0);
            float b = src.SampleLevel(p1, float2(0.5, 0.5), 0);
            dst[0] = b + a * 0.0;
        }
    ";
    let make_sampler = |filter, space| D3D12_STATIC_SAMPLER_DESC {
        Filter: filter,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        BorderColor: D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK,
        MaxLOD: f32::MAX,
        ShaderRegister: 0,
        RegisterSpace: space,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        ..Default::default()
    };
    let dxc = std::env::var_os("VICTORY_PC_DXC")
        .map(PathBuf::from)
        .or_else(|| {
            victory_shader::emit::validator::Validator::default_path()
                .map(|p| p.with_file_name("dxc.exe"))
        })
        .filter(|p| p.exists());
    let bindless = dxc.is_some();
    let linear = make_sampler(D3D12_FILTER_MIN_MAG_MIP_LINEAR, u32::from(bindless));
    let point = make_sampler(D3D12_FILTER_MIN_MAG_MIP_POINT, u32::from(bindless));

    if let Ok(role) = std::env::var("VICTORY_TEST_SS_ROLE") {
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory1};
        let dir = PathBuf::from(std::env::var_os("VICTORY_TEST_SS_DIR").unwrap());
        let mut device: Option<ID3D12Device> = None;
        // Prefer a discrete NVIDIA adapter when present (laptops default adapter 0 to iGPU).
        // SAFETY: enumerating DXGI adapters and creating a local D3D12 device.
        unsafe {
            let mut picked: Option<IDXGIAdapter1> = None;
            if let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() {
                let mut i = 0;
                while let Ok(a) = factory.EnumAdapters1(i) {
                    if let Ok(desc) = a.GetDesc1()
                        && desc.VendorId == 0x10DE
                    {
                        picked = Some(a);
                        break;
                    }
                    i += 1;
                }
            }
            let ok = match &picked {
                Some(a) => D3D12CreateDevice(
                    a,
                    windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0,
                    &mut device,
                ),
                None => D3D12CreateDevice(
                    None,
                    windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0,
                    &mut device,
                ),
            };
            if ok.is_err() {
                return;
            }
        };
        let device = device.unwrap();
        super::super::library::use_pipeline_cache(dir.clone());
        init(&device);
        let device1: ID3D12Device1 = device.cast().unwrap();
        let cs = if let Some(dxc) = &dxc {
            let hlsl = dir.join("probe.hlsl");
            let dxil = dir.join("probe.dxil");
            if !dxil.exists() {
                std::fs::write(&hlsl, SHADER_66).unwrap();
                let status = std::process::Command::new(dxc)
                    .args(["-nologo", "-T", "cs_6_6", "-E", "main", "-Fo"])
                    .arg(&dxil)
                    .arg(&hlsl)
                    .status()
                    .unwrap();
                assert!(status.success(), "dxc cs_6_6 failed");
            }
            std::fs::read(&dxil).unwrap()
        } else {
            crate::host::compile(
                SHADER_51,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
            )
            .unwrap()
        };
        let range = D3D12_DESCRIPTOR_RANGE1 {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_NONE,
            OffsetInDescriptorsFromTableStart: 0,
        };
        let params = [
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: &range,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let build_probe_root = || -> ID3D12RootSignature {
            let mut s0 = point;
            s0.ShaderRegister = 0;
            let mut s1 = linear;
            s1.ShaderRegister = 1;
            let ss = if bindless { vec![s0, s1] } else { vec![linear] };
            let (flags, root_params): (D3D12_ROOT_SIGNATURE_FLAGS, &[D3D12_ROOT_PARAMETER1]) =
                if bindless {
                    (
                        D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                            | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                        &params[1..],
                    )
                } else {
                    (D3D12_ROOT_SIGNATURE_FLAG_NONE, &params[..])
                };
            let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
                Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
                Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                    Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                        NumParameters: root_params.len() as u32,
                        pParameters: root_params.as_ptr(),
                        NumStaticSamplers: ss.len() as u32,
                        pStaticSamplers: ss.as_ptr(),
                        Flags: flags,
                    },
                },
            };
            // SAFETY: `params` and `ss` are live through serialization and creation.
            unsafe {
                let mut blob: Option<ID3DBlob> = None;
                D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).unwrap();
                let blob = blob.unwrap();
                let bytes = std::slice::from_raw_parts(
                    blob.GetBufferPointer().cast::<u8>(),
                    blob.GetBufferSize(),
                );
                device.CreateRootSignature(0, bytes).unwrap()
            }
        };
        let uav_param = u32::from(!bindless);
        let pso_name = HSTRING::from("ss-probe");
        match role.as_str() {
            "write" => {
                let _compose_root = crate::compose::root_signature(&device).unwrap();
                assert!(matches!(
                    prepare(&device, &[point, linear]),
                    Cache::Ordered(_)
                ));
                let root = build_probe_root();
                let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    // SAFETY: `root` outlives `desc`.
                    pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: cs.as_ptr().cast(),
                        BytecodeLength: cs.len(),
                    },
                    ..Default::default()
                };
                // SAFETY: valid descriptors and live library.
                unsafe {
                    let pso: ID3D12PipelineState =
                        device.CreateComputePipelineState(&desc).unwrap();
                    let val = run_static_sampler_probe(&device, &root, &pso, uav_param);
                    assert!((val - 0.5).abs() < 0.01, "writer expected ~0.5, got {val}");
                    let lib: ID3D12PipelineLibrary1 = device1
                        .CreatePipelineLibrary::<ID3D12PipelineLibrary>(&[])
                        .unwrap()
                        .cast()
                        .unwrap();
                    lib.StorePipeline(PCWSTR(pso_name.as_ptr()), &pso).unwrap();
                    let mut bytes = vec![0u8; lib.GetSerializedSize()];
                    lib.Serialize(&mut bytes).unwrap();
                    std::fs::write(dir.join("probe-library.bin"), &bytes).unwrap();
                }
            }
            "read_prereg" => {
                let (_, order) = read_samplers_file(&dir).unwrap();
                let compositor = D3D12_STATIC_SAMPLER_DESC {
                    BorderColor: D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK,
                    ..linear
                };
                assert_eq!(
                    order,
                    [
                        sampler_key(&compositor),
                        sampler_key(&point),
                        sampler_key(&linear)
                    ]
                );
                // Register 10 distinct POINT samplers before building the probe root
                // (simulates different startup order in a later run; after foxhound 7fa0e95).
                let _keep_flipped: Vec<ID3D12RootSignature> = (0..10u32)
                    .map(|i| {
                        let mut s = point;
                        s.MipLODBias = i as f32 / 64.0;
                        register_dummy_samplers(&device, &[sampler_key(&s)]).unwrap()
                    })
                    .collect();
                let root = build_probe_root();
                let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    // SAFETY: `root` outlives `desc`.
                    pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: cs.as_ptr().cast(),
                        BytecodeLength: cs.len(),
                    },
                    ..Default::default()
                };
                let blob = std::fs::read(dir.join("probe-library.bin")).unwrap();
                // SAFETY: `blob` outlives `lib`.
                let val = unsafe {
                    let lib: ID3D12PipelineLibrary1 = device1
                        .CreatePipelineLibrary::<ID3D12PipelineLibrary>(&blob)
                        .unwrap()
                        .cast()
                        .unwrap();
                    let pso = lib
                        .LoadComputePipeline(PCWSTR(pso_name.as_ptr()), &desc)
                        .unwrap();
                    run_static_sampler_probe(&device, &root, &pso, uav_param)
                };
                assert!(
                    (val - 0.5).abs() < 0.01,
                    "pre-registered library PSO expected ~0.5, got {val}"
                );
            }
            _ => panic!("unknown role {role}"),
        }
        return;
    }

    if crate::host::host().is_none() {
        return; // no host GPU here
    }
    let dir = tempfile::tempdir().unwrap();
    let exe = std::env::current_exe().unwrap();
    let test_name = "pipeline::static_samplers::tests::static_sampler_preregistration_preserves_filter_across_processes";
    for role in ["write", "read_prereg"] {
        let status = std::process::Command::new(&exe)
            .args(["--exact", test_name])
            .env("VICTORY_TEST_SS_ROLE", role)
            .env("VICTORY_STATIC_SAMPLER_TABLE", "table")
            .env("VICTORY_TEST_SS_DIR", dir.path())
            .status()
            .unwrap();
        assert!(status.success(), "child role {role} failed");
    }
}

#[test]
fn static_sampler_cache_ids_track_slot_positions_and_epoch() {
    assert_ne!(
        cache_id(2, [0, 1].into_iter()),
        cache_id(2, [1, 0].into_iter())
    );
    assert_ne!(cache_id(1, [0].into_iter()), cache_id(2, [0].into_iter()));
}

#[test]
fn static_sampler_scope_separates_cached_psos_only_when_affected() {
    let name = || super::super::library::name("graphics", b"root", &[b"pixel"], "state");
    let original = name();
    {
        let _tracked = Scope::enter(cache_id(9, [2].into_iter()));
        let tracked = name();
        assert_ne!(original, tracked);
        {
            let _empty = Scope::enter(Cache::Usual);
            assert_eq!(name(), original);
        }
        assert_eq!(name(), tracked);
    }
    assert_eq!(name(), original);
}

#[test]
fn corrupt_or_duplicate_static_sampler_table_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let keys = [[1; 10], [2; 10]];
    write_samplers_file(dir.path(), 19, &keys).unwrap();
    assert_eq!(read_samplers_file(dir.path()), Some((19, keys.to_vec())));
    write_samplers_file(dir.path(), 19, &[keys[0], keys[0]]).unwrap();
    assert!(read_samplers_file(dir.path()).is_none());
    std::fs::write(dir.path().join(SAMPLERS_FILE), b"not-valid-samplers\n").unwrap();
    assert!(read_samplers_file(dir.path()).is_none());
    std::fs::write(dir.path().join(SAMPLERS_FILE), b"# epoch 0\n1 1 1 1 1 1 1 1 1 1\n").unwrap();
    assert!(read_samplers_file(dir.path()).is_none());
}

#[test]
fn a_line_reads_back_as_its_sampler() {
    let w: SamplerKey = [0x15, 3, 3, 3, 0, 1, 1, 0, 0, 0x4140_0000];
    assert_eq!(parse_line(&line(&w)), Some(w));
    assert_eq!(parse_line("15 3 3"), None);
    assert_eq!(parse_line("15 3 3 3 0 1 1 0 0 41400000 7"), None);
    assert_eq!(parse_line(""), None);
    // Headerless single-line list from earlier cache format uses epoch 1.
    assert_eq!(parse_samplers_text(&format!("{}\n", line(&w))), Some((1, vec![w])));
    // Default mode is Table (VICTORY_SAMPLER_ORDER default ON), with bypass & off escape hatches.
    assert_eq!(mode_from(None, None), Mode::Table);
    assert_eq!(mode_from(None, Some("0")), Mode::Off);
    assert_eq!(mode_from(Some("bypass"), None), Mode::Bypass);
    assert_eq!(mode_from(Some("0"), None), Mode::Off);
    assert_eq!(mode_from(Some("table"), Some("0")), Mode::Table);
}
