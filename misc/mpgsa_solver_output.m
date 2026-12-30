function output = mpgsa_solver_output(X,F,times,iteration,iter,num_linesearch,line_fail,diagnostics,tstart)
% Return the last accepted iterate on every exit, with honest certificates.
diagnostics.converged = strcmp(diagnostics.stop_reason,'converged');
diagnostics.outer_iterations = iter;
diagnostics.accepted_steps = numel(F)-1;
diagnostics.last_accepted_iteration = iteration(end);
diagnostics.line_search_reductions = num_linesearch;
diagnostics.line_search_failures = line_fail;
diagnostics.feasibility_error = norm(X'*X-eye(size(X,2)),'fro');
diagnostics.final_objective = F(end);
if diagnostics.ssn_calls > 0
    diagnostics.mean_ssn = diagnostics.ssn_iterations/diagnostics.ssn_calls;
else
    diagnostics.mean_ssn = 0;
end
if diagnostics.residual_valid
    diagnostics.residual_norm = diagnostics.last_residual_norm;
    diagnostics.residual_scaled_squared = diagnostics.last_residual_scaled_squared;
    diagnostics.residual_step_size = diagnostics.last_residual_step_size;
    diagnostics.residual_iteration = diagnostics.last_residual_iteration;
else
    % A direction at the previous iterate is not a residual at the returned X.
    diagnostics.residual_norm = Inf;
    diagnostics.residual_scaled_squared = Inf;
    diagnostics.residual_step_size = [];
    diagnostics.residual_iteration = [];
end
output.X = X;
output.F = F;
output.sparsity = sum(abs(X(:)) <= 1e-5)/numel(X);
output.iteration = iteration;
output.iter = iter;
output.flag_succ = double(diagnostics.converged);
output.converged = diagnostics.converged;
output.stop_reason = diagnostics.stop_reason;
output.num_linesearch = num_linesearch;
output.mean_ssn = diagnostics.mean_ssn;
output.Vf_stop = diagnostics.residual_norm;
output.SSN_num = diagnostics.ssn_calls;
output.SSN_iterations = diagnostics.ssn_iterations;
output.SSN_fail = diagnostics.ssn_failures;
output.line_fail = line_fail;
output.SSN_SingleTime = diagnostics.ssn_times;
output.diagnostics = diagnostics;
times(end) = toc(tstart);
output.time = times;
end
