use groggy::storage::matrix::{
    memory::{
        get_f32_memory_pool, get_f64_memory_pool, get_i32_memory_pool, get_i64_memory_pool,
        get_memory_pool, AdvancedMemoryPool, MemoryError,
    },
    NumericType,
};
use std::sync::Arc;

#[test]
fn generic_and_typed_pool_access_share_one_instance_across_threads() {
    fn check<T: NumericType>() {
        let pool = get_memory_pool::<T>();
        let other = std::thread::spawn(get_memory_pool::<T>).join().unwrap();
        assert!(std::ptr::eq(pool, other));
    }
    check::<bool>();
    check::<i32>();
    check::<i64>();
    check::<i128>();
    check::<f32>();
    check::<f64>();
    assert!(std::ptr::eq(
        get_memory_pool::<f64>(),
        get_f64_memory_pool()
    ));
    assert!(std::ptr::eq(
        get_memory_pool::<f32>(),
        get_f32_memory_pool()
    ));
    assert!(std::ptr::eq(
        get_memory_pool::<i64>(),
        get_i64_memory_pool()
    ));
    assert!(std::ptr::eq(
        get_memory_pool::<i32>(),
        get_i32_memory_pool()
    ));
}

#[test]
fn reuse_and_clear_preserve_actual_outstanding_bytes() {
    let pool = AdvancedMemoryPool::<i64>::new();
    let mut first = pool.allocate(128).unwrap();
    first.as_slice_mut().fill(7);
    let bytes = first.as_slice().len() * std::mem::size_of::<i64>();
    assert_eq!(pool.stats().current_usage_bytes, bytes);
    pool.deallocate(first);
    assert_eq!(pool.stats().current_usage_bytes, 0);
    let reused = pool.allocate(64).unwrap();
    assert_eq!(reused.as_slice().len(), 128);
    assert!(reused.as_slice().iter().all(|&value| value == 0));
    assert_eq!(pool.stats().current_usage_bytes, bytes);
    assert_eq!(pool.stats().cache_hits, 1);
    assert_eq!(pool.stats().total_allocations, 2);
    pool.clear();
    assert_eq!(pool.stats().current_usage_bytes, bytes);
    pool.deallocate(reused);
    assert_eq!(pool.stats().current_usage_bytes, 0);
    assert_eq!(pool.stats().peak_usage_bytes, bytes);
    pool.clear();
    let _fresh = pool.allocate(64).unwrap();
    assert_eq!(pool.stats().cache_hits, 1);
}

#[test]
fn invalid_pool_sizes_reject_before_cache_or_statistics_change() {
    let pool = AdvancedMemoryPool::<i64>::new();
    let buffer = pool.allocate(64).unwrap();
    pool.deallocate(buffer);
    for size in [usize::MAX, usize::MAX - 63, usize::MAX / 8 + 1] {
        assert!(matches!(pool.allocate(size), Err(MemoryError::InvalidSize)));
    }
    assert_eq!(pool.stats().total_allocations, 1);
    assert_eq!(pool.stats().current_usage_bytes, 0);
    assert_eq!(pool.stats().cache_hits, 0);
    pool.deallocate(pool.allocate(64).unwrap());
    assert_eq!(pool.stats().cache_hits, 1);
    assert_eq!(pool.stats().current_usage_bytes, 0);
}

#[test]
fn concurrent_pool_returns_balance_live_usage() {
    let pool = Arc::new(AdvancedMemoryPool::<f64>::new());
    let threads: Vec<_> = (0..4)
        .map(|_| {
            let pool = pool.clone();
            std::thread::spawn(move || {
                for _ in 0..100 {
                    let buffer = pool.allocate(64).unwrap();
                    assert!(buffer.as_slice().iter().all(|&value| value == 0.0));
                    pool.deallocate(buffer);
                }
            })
        })
        .collect();
    for thread in threads {
        thread.join().unwrap();
    }
    assert_eq!(pool.stats().current_usage_bytes, 0);
    assert_eq!(pool.stats().total_allocations, 400);
    assert!(pool.stats().cache_hits > 0);
    assert!(pool.stats().peak_usage_bytes > 0);
}

#[test]
fn rounded_bucket_keys_do_not_allow_undersized_cached_buffers() {
    let pool = AdvancedMemoryPool::<i64>::new();
    let small = pool.allocate(129).unwrap();
    assert_eq!(small.as_slice().len(), 192);
    pool.deallocate(small);
    // 192 and 256 share rounded bucket key 256, but 192 cannot hold 193 values.
    let large = pool.allocate(193).unwrap();
    assert!(large.as_slice().len() >= 193);
    assert_eq!(pool.stats().cache_hits, 0);
    assert_eq!(pool.stats().current_usage_bytes, large.as_slice().len() * 8);
    pool.deallocate(large);
    pool.deallocate(pool.allocate(129).unwrap());
    assert_eq!(pool.stats().cache_hits, 1);
    assert_eq!(pool.stats().current_usage_bytes, 0);
}
