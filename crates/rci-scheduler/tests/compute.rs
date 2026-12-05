use rci_scheduler::{ComputeConfig, ComputeContext, ExecutionError, KernelPolicy};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[test]
fn bounded_shared_context_partitions_rows_and_reuses_scratch() {
    let context = Arc::new(
        ComputeContext::new(ComputeConfig {
            threads: 4,
            scratch_bytes: 4096,
            kernel_policy: KernelPolicy::Auto,
        })
        .unwrap(),
    );
    let active = AtomicUsize::new(0);
    let maximum = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..3 {
            let context = &context;
            let active = &active;
            let maximum = &maximum;
            scope.spawn(move || {
                let mut output = vec![0usize; 256];
                let stats = context
                    .execute_rows(&mut output, 2, 16, 32, |row, part, scratch| {
                        let count = active.fetch_add(1, Ordering::SeqCst) + 1;
                        maximum.fetch_max(count, Ordering::SeqCst);
                        assert_eq!(scratch.len(), 32);
                        for (index, value) in part.iter_mut().enumerate() {
                            *value = row * 2 + index;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(2));
                        active.fetch_sub(1, Ordering::SeqCst);
                        Ok::<_, ()>(())
                    })
                    .unwrap();
                assert_eq!(stats.effective_threads, 4);
                assert_eq!(output, (0..256).collect::<Vec<_>>());
            });
        }
    });
    assert!(maximum.load(Ordering::SeqCst) <= 4);
    assert_eq!(context.retained_workspace_bytes(), 512);
}

#[test]
fn exhaustion_falls_back_and_panics_join_workers_without_poisoning() {
    let context = ComputeContext::new(ComputeConfig {
        threads: 4,
        scratch_bytes: 0,
        ..ComputeConfig::default()
    })
    .unwrap();
    let mut output = vec![0.; 128];
    let result = context.execute_rows(&mut output, 1, 16, 1024, |row, _, scratch| {
        assert!(scratch.is_empty());
        assert_ne!(row, 32, "intentional worker panic");
        Ok::<_, ()>(())
    });
    assert!(matches!(result, Err(ExecutionError::Executor(_))));
    let stats = context
        .execute_rows(&mut output, 1, 16, 1024, |_, part, _| {
            part.fill(1.);
            Ok::<_, ()>(())
        })
        .unwrap();
    assert_eq!(stats.workspace_bytes, 0);
    assert_eq!(output, vec![1.; 128]);
    assert!(
        ComputeContext::new(ComputeConfig {
            threads: 0,
            ..ComputeConfig::default()
        })
        .is_err()
    );
}
