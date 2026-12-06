use super::{continues, join_ranges, touches};

#[test]
fn a_late_texture_readback_blocks_a_following_cpu_copy() {
    use super::{INFINITE, WHY_READ, WaitForSingleObject, blocked_by, host, read_backs};

    let Some(host) = host() else {
        eprintln!("no D3D12 device; texture readback dependency not tested");
        return;
    };
    let mut title = [0u8; 64];
    let producer = host.new_list().unwrap();
    let (upload, upload_bytes) = host.upload_buffer(512).unwrap();
    let readback = host.read_back_buffer(512).unwrap();
    // SAFETY: the live upload mapping holds 512 bytes; the producer is
    // open and both buffers hold the full transfer range.
    unsafe {
        upload_bytes.write_bytes(0x5a, 512);
        producer.list.CopyBufferRegion(&readback, 0, &upload, 0, 512);
    }
    producer.defer_read_back(readback, title.as_mut_ptr(), [16, 2, 32]);
    producer.close();

    let (submitted, sent) = host.submit(&[&producer], &[], true).unwrap();
    // SAFETY: the submission lock is held and the event and fence are
    // ours. The test keeps the producer, upload and destination alive.
    unsafe {
        host.fence.SetEventOnCompletion(*submitted, host.event).unwrap();
        WaitForSingleObject(host.event, INFINITE);
    }
    if let Some(plan) = sent.card {
        host.card_done(plan);
    }
    if let Some(own) = sent.own {
        own.landed();
    }
    drop(submitted);

    let consumer = host.new_list().unwrap();
    let mut taken = [0u8; 16];
    consumer.defer_copy(taken.as_mut_ptr(), title[32..].as_ptr(), taken.len());
    assert_eq!(blocked_by(&sent.texture_back_ranges, &[&consumer], false), Some(WHY_READ));
    assert_eq!(
        sent.texture_back_ranges,
        [(title.as_ptr() as usize, title.as_ptr() as usize + 48)]
    );
    read_backs(&producer);
    assert_eq!(title[..16], [0x5a; 16]);
    assert_eq!(title[16..32], [0; 16]);
    assert_eq!(title[32..48], [0x5a; 16]);
    consumer.close();
}

/// Copies join only when both ends continue and the whole does not
/// overlap itself.
#[test]
fn copies_join_only_end_to_end_and_apart() {
    // (destination, source, bytes)
    assert!(continues((1000, 5000, 16), (1016, 5016, 32)));
    assert!(continues((5000, 1000, 16), (5016, 1016, 32)));
    // A gap, or only one side continues.
    assert!(!continues((1000, 5000, 16), (1020, 5016, 32)));
    assert!(!continues((1000, 5000, 16), (1016, 5020, 32)));
    assert!(!continues((1000, 5000, 16), (1000, 5000, 16)));
    // Together they would overlap: the second reads what the first wrote.
    assert!(!continues((1000, 1016, 16), (1016, 1032, 16)));
    assert!(!continues((1016, 1000, 16), (1032, 1016, 16)));
    // They touch without overlapping.
    assert!(continues((1000, 1032, 16), (1016, 1048, 16)));
    assert!(!continues((usize::MAX - 8, 0, 8), (0, 8, 8)));
}

/// Ranges are found by what they hold, not by where they start, and a
/// range that only touches another's end does not touch it.
#[test]
fn ranges_touch_where_they_overlap() {
    let mut ranges = Vec::new();
    join_ranges(&mut ranges, [(40, 50), (10, 20), (20, 25), (45, 60), (7, 7)]);
    assert_eq!(ranges, [(10, 25), (40, 60)]);
    join_ranges(&mut ranges, [(25, 40)]);
    assert_eq!(ranges, [(10, 60)]);
    let ranges = [(10usize, 25usize), (40, 60), (100, 101)];
    for (from, to, hit) in [
        (0, 10, false),
        (0, 11, true),
        (24, 25, true),
        (25, 40, false),
        (25, 41, true),
        (59, 200, true),
        (60, 100, false),
        (100, 101, true),
        (101, 500, false),
        (30, 30, false),
        (50, 50, false),
    ] {
        assert_eq!(touches(&ranges, from, to), hit, "{from}..{to}");
    }
    assert!(!touches(&[], 0, usize::MAX));
}
