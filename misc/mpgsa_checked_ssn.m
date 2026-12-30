function [PY,Lam,diagnostics,ok,reason] = mpgsa_checked_ssn(n,p,X,t,center,mut,inner_tol,prox_fun,inner_iter,Lam0,Dn,pDn,diagnostics)
% Check the SSN status, returned residual, and output dimensions.
ok = false;
reason = '';
PY = [];
Lam = Lam0;
diagnostics.residual_valid = false;
if ~isreal(center) || ~isequal(size(center),[n,p]) || ...
        any(~isfinite(center(:))) || ~isfinite(t) || t <= 0 || ...
        ~isfinite(mut) || ~isfinite(inner_tol) || inner_tol <= 0
    reason = 'nonfinite';
    diagnostics.failure_message = 'The subproblem input is not finite or has an invalid step size.';
    return;
end
diagnostics.ssn_calls = diagnostics.ssn_calls + 1;
diagnostics.last_ssn_inner_tol = inner_tol;
diagnostics.last_ssn_iterations = 0;
diagnostics.last_ssn_residual = Inf;
diagnostics.last_ssn_stop_flag = [];
tssn = tic;
try
    [PY,j,Lam,residual,stop_flag] = Semi_newton_matrix(n,p,X,t,center,mut,inner_tol,prox_fun,inner_iter,Lam0,Dn,pDn);
catch exception
    diagnostics.ssn_times(end+1,1) = toc(tssn);
    diagnostics.ssn_failures = diagnostics.ssn_failures + 1;
    diagnostics.ssn_iteration_count_valid = false;
    diagnostics.failure_message = exception.message;
    reason = 'ssn_failed';
    return;
end
diagnostics.ssn_times(end+1,1) = toc(tssn);
diagnostics.last_ssn_iterations = j;
diagnostics.last_ssn_residual = residual;
diagnostics.last_ssn_stop_flag = stop_flag;
valid_count = isnumeric(j) && isreal(j) && isscalar(j) && isfinite(j) && j >= 0 && j == fix(j);
if valid_count
    diagnostics.ssn_iterations = diagnostics.ssn_iterations + j;
else
    diagnostics.ssn_iteration_count_valid = false;
end
finite_output = isnumeric(PY) && isreal(PY) && isequal(size(PY),[n,p]) ...
    && all(isfinite(PY(:))) && isnumeric(Lam) && isreal(Lam) ...
    && isequal(size(Lam),[p,p]) && all(isfinite(Lam(:))) ...
    && isnumeric(residual) && isreal(residual) && isscalar(residual) ...
    && isfinite(residual) && residual >= 0 ...
    && (isnumeric(stop_flag) || islogical(stop_flag)) && isreal(stop_flag) ...
    && isscalar(stop_flag) && isfinite(stop_flag) && valid_count;
if ~finite_output
    reason = 'ssn_nonfinite';
    diagnostics.failure_message = 'SSN returned nonfinite or invalid output.';
elseif stop_flag ~= 0 || residual > sqrt(inner_tol)
    reason = 'ssn_failed';
    diagnostics.failure_message = 'SSN did not satisfy its status and residual checks.';
else
    ok = true;
end
if ~ok
    diagnostics.ssn_failures = diagnostics.ssn_failures + 1;
end
end
