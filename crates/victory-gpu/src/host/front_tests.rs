use super::{Deferred, Step, Touch, fold_touches, front_spans, join_keys};
use std::sync::Arc;

#[test]
fn cache_belongs_to_one_recording_and_rejects_appends() {
    let mut d = Deferred::default();
    assert!(d.closed_plan().is_none());
    d.seal_front(true);
    assert!(d.closed_plan().unwrap().copies.is_empty());
    d.copies.push(Step::Copy(10, 20, 4));
    assert!(d.closed_plan().is_none());

    d.seal_front(true);
    let first = d.closed_plan().unwrap();
    assert!(Arc::ptr_eq(&first, &d.closed_plan().unwrap()));
    // Extending the tail copy changes no refresh or texture.
    if let Some(Step::Copy(_, _, len)) = d.copies.last_mut() {
        *len += 4;
    }
    assert!(Arc::ptr_eq(&first, &d.closed_plan().unwrap()));

    d.copies.insert(0, Step::Copy(100, 200, 4));
    assert!(d.closed_plan().is_none());
    d.seal_front(true);
    assert!(!Arc::ptr_eq(&first, &d.closed_plan().unwrap()));

    d.clear_reuse();
    d.copies.extend([Step::Copy(1, 2, 4), Step::Copy(3, 4, 4)]);
    assert!(d.closed_plan().is_none());
    d.seal_front(true);
    d.clear_reuse_v2(false);
    d.copies.extend([Step::Copy(1, 2, 4), Step::Copy(3, 4, 4)]);
    assert!(d.closed_plan().is_none());
}

/// Random submissions of lists (refreshes and shaders' writes of a few
/// copies, new parts now and then): each list folded on its own and the
/// folds joined in order give what the whole submission's touches give,
/// span for span, in the same order (renderer port #6's planning).
#[test]
fn lists_folded_apart_and_joined_give_the_submissions_spans() {
    let mut seed = 0x9e37_79b9_u64;
    let mut next = |n: usize| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as usize % n
    };
    for _ in 0..3000 {
        let lists = 1 + next(8);
        let copies = 1 + next(6);
        let mut parts = Vec::new();
        let mut whole: Vec<Touch> = Vec::new();
        let mut folds = Vec::new();
        for n in 0..lists {
            if n > 0 && next(4) == 0 {
                parts.push(n);
                whole.push(Touch::Part);
            }
            let mut mine: Vec<Touch> = Vec::new();
            for _ in 0..next(12) {
                let key = 0x1000 * (1 + next(copies));
                if next(5) == 0 {
                    mine.push(Touch::Write(key));
                    whole.push(Touch::Write(key));
                } else {
                    let from = next(100);
                    let to = from + next(50);
                    mine.push(Touch::Refresh(key, from, to));
                    whole.push(Touch::Refresh(key, from, to));
                }
            }
            folds.push(fold_touches(mine.into_iter()));
        }
        let want = front_spans(whole.into_iter());
        let got = join_keys(folds.iter().map(|f| f.as_slice()), &parts);
        assert_eq!(got, want, "parts {parts:?}");
    }
}
