//! Shared bounded scoped compute execution, separate from request hosting.

#![deny(unsafe_code)]

use std::sync::Mutex;

/// Extensible: annotated `#[non_exhaustive]` because runtime capabilities and backends grow as support is added.
/// See `docs/API_POLICY.md` enum-extensibility rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum KernelPolicy {
    Auto,
    Scalar,
}

#[derive(Debug, Clone, Copy)]
pub struct ComputeConfig {
    pub threads: usize,
    pub scratch_bytes: usize,
    pub kernel_policy: KernelPolicy,
}
impl Default for ComputeConfig {
    fn default() -> Self {
        Self {
            threads: 1,
            scratch_bytes: 64 * 1024 * 1024,
            kernel_policy: KernelPolicy::Auto,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeError {
    InvalidThreadCount,
    InvalidShape,
    ScratchBudgetExceeded,
    AllocationFailed,
    WorkerSpawn,
    WorkerPanicked,
    Poisoned,
}
impl std::fmt::Display for ComputeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "compute execution: {self:?}")
    }
}
impl std::error::Error for ComputeError {}

#[derive(Debug)]
pub enum ExecutionError<Error> {
    Executor(ComputeError),
    Operation(Error),
}

#[derive(Debug, Clone, Copy)]
pub struct ExecutionStats {
    pub requested_threads: usize,
    pub effective_threads: usize,
    pub workspace_bytes: usize,
    pub retained_workspace_bytes: usize,
}

#[derive(Debug)]
pub struct ComputeContext {
    config: ComputeConfig,
    workspace: Mutex<Vec<f32>>,
}
impl Default for ComputeContext {
    fn default() -> Self {
        Self::new(ComputeConfig::default()).expect("valid default compute configuration")
    }
}
impl ComputeContext {
    pub fn new(config: ComputeConfig) -> Result<Self, ComputeError> {
        if config.threads == 0 || config.threads > 256 {
            return Err(ComputeError::InvalidThreadCount);
        }
        Ok(Self {
            config,
            workspace: Mutex::new(Vec::new()),
        })
    }
    pub fn config(&self) -> ComputeConfig {
        self.config
    }
    pub fn retained_workspace_bytes(&self) -> usize {
        self.workspace
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .capacity()
            * 4
    }
    pub fn execute_rows<Value: Send, Error: Send, Function>(
        &self,
        output: &mut [Value],
        row_width: usize,
        minimum_rows_per_task: usize,
        workspace_per_worker: usize,
        function: Function,
    ) -> Result<ExecutionStats, ExecutionError<Error>>
    where
        Function: Fn(usize, &mut [Value], &mut [f32]) -> Result<(), Error> + Sync,
    {
        let executor = ExecutionError::Executor;
        if row_width == 0 || minimum_rows_per_task == 0 || output.len() % row_width != 0 {
            return Err(executor(ComputeError::InvalidShape));
        }
        let rows = output.len() / row_width;
        let threads = self
            .config
            .threads
            .min((rows / minimum_rows_per_task).max(1));
        let rows_per_task = rows.div_ceil(threads).max(1);
        let actual_threads = rows.div_ceil(rows_per_task).max(1);
        let requested_elements = actual_threads
            .checked_mul(workspace_per_worker)
            .ok_or_else(|| executor(ComputeError::ScratchBudgetExceeded))?;
        let scratch_per_worker = if requested_elements
            .checked_mul(4)
            .is_some_and(|bytes| bytes <= self.config.scratch_bytes)
            && self.config.kernel_policy != KernelPolicy::Scalar
        {
            workspace_per_worker
        } else {
            0
        };
        let elements = actual_threads * scratch_per_worker;
        let mut workspace = self
            .workspace
            .lock()
            .map_err(|_| executor(ComputeError::Poisoned))?;
        if workspace.capacity() < elements {
            *workspace = Vec::new();
            workspace
                .try_reserve_exact(elements)
                .map_err(|_| executor(ComputeError::AllocationFailed))?;
            if workspace.capacity() > self.config.scratch_bytes / 4 {
                *workspace = Vec::new();
                return Err(executor(ComputeError::ScratchBudgetExceeded));
            }
        }
        workspace.resize(elements, 0.);
        std::thread::scope(|scope| {
            let mut remaining_workspace = &mut workspace[..];
            let mut parts = output.chunks_mut(rows_per_task * row_width).enumerate();
            let first = parts.next();
            let (first_scratch, remaining) = remaining_workspace.split_at_mut(scratch_per_worker);
            remaining_workspace = remaining;
            let mut handles = Vec::new();
            let mut failure = None;
            for (index, part) in parts {
                let (scratch, remaining) = remaining_workspace.split_at_mut(scratch_per_worker);
                remaining_workspace = remaining;
                let function = &function;
                match std::thread::Builder::new()
                    .name(format!("rci-compute-{index}"))
                    .spawn_scoped(scope, move || {
                        function(index * rows_per_task, part, scratch)
                    }) {
                    Ok(handle) => handles.push(handle),
                    Err(_) => {
                        failure = Some(executor(ComputeError::WorkerSpawn));
                        break;
                    }
                }
            }
            if failure.is_none() {
                if let Some((_, part)) = first {
                    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        function(0, part, first_scratch)
                    })) {
                        Ok(Ok(())) => {}
                        Ok(Err(error)) => failure = Some(ExecutionError::Operation(error)),
                        Err(_) => failure = Some(executor(ComputeError::WorkerPanicked)),
                    }
                }
            }
            for handle in handles {
                let result = match handle.join() {
                    Ok(Ok(())) => None,
                    Ok(Err(error)) => Some(ExecutionError::Operation(error)),
                    Err(_) => Some(executor(ComputeError::WorkerPanicked)),
                };
                if failure.is_none() {
                    failure = result;
                }
            }
            match failure {
                Some(error) => Err(error),
                None => Ok(()),
            }
        })?;
        Ok(ExecutionStats {
            requested_threads: self.config.threads,
            effective_threads: actual_threads,
            workspace_bytes: elements * 4,
            retained_workspace_bytes: workspace.capacity() * 4,
        })
    }
}
