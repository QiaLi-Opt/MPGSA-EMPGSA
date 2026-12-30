function diagnostics = mpgsa_initial_diagnostics()
% Counters include every SSN call, including all enhanced-method branches.
diagnostics.converged = false;
diagnostics.stop_reason = 'maxiter';
diagnostics.failure_stage = '';
diagnostics.failure_message = '';
diagnostics.ssn_calls = 0;
diagnostics.ssn_iterations = 0;
diagnostics.ssn_iteration_count_valid = true;
diagnostics.ssn_failures = 0;
diagnostics.ssn_times = zeros(0,1);
diagnostics.last_ssn_iterations = 0;
diagnostics.last_ssn_residual = Inf;
diagnostics.last_ssn_stop_flag = [];
diagnostics.last_ssn_inner_tol = [];
diagnostics.residual_valid = false;
diagnostics.last_residual_norm = Inf;
diagnostics.last_residual_scaled_squared = Inf;
diagnostics.last_residual_step_size = [];
diagnostics.last_residual_iteration = [];
diagnostics.last_branch_count = 0;
end
