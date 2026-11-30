use super::*;
use windows::{Win32::Graphics::Direct3D12::*, core::Interface};

#[test]
fn two_small_registered_buffers_keep_their_staging_and_gpu_writes_separate() {
    let require = std::env::var_os("VICTORY_TEST_SMALL_STAGING").is_some_and(|v| v == "1");
    if !cards()
        || (card_limits().0 > 65536 && !card_all())
        || !crate::toggled!("VICTORY_SMALL_STAGING")
    {
        assert!(!require, "the test requires the 64 KiB card-buffer policy");
        return;
    }
    let Some(host) = host() else { return };
    if !host.card_ready() {
        assert!(!require, "the test requires a working card-buffer backend");
        return;
    }
    #[repr(align(4096))]
    struct Guest([u8; 4096]);
    let (mut a, mut b) = (Box::new(Guest([0x14; 4096])), Box::new(Guest([0x73; 4096])));
    let (first, second) = (a.0.as_mut_ptr() as u64, b.0.as_mut_ptr() as u64);
    const LEN: usize = 324;
    for address in [first, second] {
        register(address as usize, address, LEN as u64);
    }
    let (left, right) = (
        find(first, LEN as u64).unwrap(),
        find(second, LEN as u64).unwrap(),
    );
    assert!(left.small_staging.is_some() && right.small_staging.is_some());
    assert_eq!(
        left.card_sides().unwrap().0.as_raw(),
        right.card_sides().unwrap().0.as_raw()
    );
    assert_ne!(left.buffer.as_raw(), right.buffer.as_raw());
    assert_ne!(left.staging_offset(), right.staging_offset());
    eprintln!(
        "D3D12 staging slices at {} and {} bytes",
        left.staging_offset(),
        right.staging_offset()
    );

    let list = host.new_list().unwrap();
    let (output, got) = host.shared_buffer(1024).unwrap();
    let (upload, bytes) = host.upload_buffer(256).unwrap();
    left.refresh(&list, first, LEN as u64);
    right.refresh(&list, second, LEN as u64);
    right.gpu_writes(&list, second + 8, 4);
    // SAFETY: the submitted commands hold these live resources; both source
    // intervals and the two disjoint output intervals fit the buffers.
    unsafe {
        bytes.cast::<u32>().write(0x01234567);
        list.list
            .CopyBufferRegion(&output, 0, &left.buffer, 0, LEN as u64);
        list.list
            .CopyBufferRegion(&output, 512, &right.buffer, 0, LEN as u64);
        list.list.ResourceBarrier(&[crate::host::transition(
            &right.buffer,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
        list.list.CopyBufferRegion(&right.buffer, 8, &upload, 0, 4);
        list.list.ResourceBarrier(&[crate::host::transition(
            &right.buffer,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COMMON,
        )]);
    }
    list.close();
    host.execute(&[&list]);
    unsafe {
        assert_eq!(std::slice::from_raw_parts(got, LEN), &[0x14; LEN]);
        assert_eq!(std::slice::from_raw_parts(got.add(512), LEN), &[0x73; LEN]);
    }
    assert!(a.0[..LEN].iter().all(|b| *b == 0x14));
    assert_eq!(&b.0[8..12], &0x01234567_u32.to_le_bytes());
    assert!(b.0[..8].iter().chain(&b.0[12..LEN]).all(|b| *b == 0x73));
    for address in [first, second] {
        unregister(address as usize, address);
    }
}
