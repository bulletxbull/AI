//! AETHER Execution Environment: workspaces, sandboxed execution, toolchains, tests, analysis,
//! planning and the code-testing loop.
pub mod workspace;
pub mod sandbox;
pub mod toolchain;
pub mod analyze;
pub mod testrun;
pub mod planner;
pub mod coder;
pub mod terminal;

/// Everything the assistant needs to run code for one user.
pub struct ExecEnv {
    pub sandbox: sandbox::Sandbox,
    pub toolchains: toolchain::Toolchains,
    pub workspace: workspace::Workspace,
}

impl ExecEnv {
    pub fn new(workspace: workspace::Workspace) -> ExecEnv {
        let mut sandbox = sandbox::Sandbox::detect();
        let toolchains = toolchain::Toolchains::detect();
        toolchains.configure(&mut sandbox);
        ExecEnv { sandbox, toolchains, workspace }
    }
}
