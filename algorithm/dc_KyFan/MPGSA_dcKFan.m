function [X_MPGSA_dcKFan,F_MPGSA_dcKFan,sparsity,time_MPGSA_dcKFan,iter,flag_succ,num_linesearch,mean_ssn,F,iteration,Vf_stop,SSN_num,inner_flag,num_inexact,diagnostics] = MPGSA_dcKFan(option)
% Minimize the sparse trace ratio on X'X = I.
% Outputs 1:14 retain their original order; output 15 describes termination.
% X is the unthresholded final feasible iterate; sparsity only counts entries.

tstart = tic;
mpgsa_validate_options(option, true, false, false);
n = option.n;
p = option.p;
mu = option.mu;
X = option.phi_init;
[state,reason,message] = mpgsa_evaluate(option,X,true,false);
if ~isempty(reason)
    error('MPGSA:InvalidInitialObjective','%s',message);
end
maxiter = option.maxiter;
tol = option.tol;
inner_iter = option.inner_iter;
t_min = 1e-4;
t_max = 5;
alpha = 1;
F = state.F;
times = 0;
iteration = 0;
iter = 0;
num_linesearch = 0;
num_inexact = 0;
diagnostics = mpgsa_initial_diagnostics();
prox_fun = @(b,lambda,p) proximal_l1(b,lambda,p);
% The large-p SSN path uses matrix-free CG and does not need duplication maps.
if p < 15
    Dn = sparse(DuplicationM(p));
    pDn = (Dn'*Dn)\Dn';
else
    Dn = [];
    pDn = [];
end
Lam = zeros(p);
X_old = zeros(n,p);
dX_old = zeros(n,p);
can_iterate = true;
try
    if option.type == 1
        L = 2*abs(eigs(full(option.B),1));
    else
        L = 2*(svds(full(option.B),1))^2;
    end
catch exception
    can_iterate = false;
    diagnostics.stop_reason = 'initialization_failed';
    diagnostics.failure_stage = 'step_size';
    diagnostics.failure_message = exception.message;
end
if can_iterate && (~isreal(L) || ~isfinite(L) || L <= 0)
    can_iterate = false;
    diagnostics.stop_reason = 'nonfinite';
    diagnostics.failure_stage = 'step_size';
    diagnostics.failure_message = 'The initial Lipschitz step size is invalid.';
end
if can_iterate
    t = 1/L;
end

if can_iterate && maxiter > 0
for iter = 1:maxiter
    [smoothGrad,reason,message,dX] = mpgsa_gradient(option,state,false);
    if ~isempty(reason)
        diagnostics.stop_reason = reason;
        diagnostics.failure_stage = 'gradient';
        diagnostics.failure_message = message;
        break;
    end
    subgrad_KyFan = zeros(n,p);
    [~,pos] = sort(abs(X(:)),'descend');
    subgrad_KyFan(pos(1:option.K)) = sign(X(pos(1:option.K)));
    f_diff = smoothGrad-mu*subgrad_KyFan;
    delta_X = X-X_old;
    delta_dX = dX-dX_old;
    a = sum(sum(delta_X.*delta_X));
    b = abs(sum(sum(delta_X.*delta_dX)));
    if any(~isfinite(dX(:))) || ~isfinite(a) || ~isfinite(b)
        diagnostics.stop_reason = 'nonfinite';
        diagnostics.failure_stage = 'step_size';
        diagnostics.failure_message = 'The BB step-size data are not finite.';
        break;
    end
    if iter == 1
        denom = state.f*L;
        if isfinite(denom) && denom > 0
            t = max(t_min,min(t_max,2*state.g^2/denom));
        else
            t = t_max;
        end
    elseif b ~= 0
        t = max(t_min,min(t_max,a/b));
    else
        t = t_max;
    end
    dX_old = dX;
    if alpha < t_min || num_inexact > 10
        inner_tol = 1e-7*max(5e-16,min(1e-14,1e-5*tol*t^2));
    else
        inner_tol = 1e-7*max(1e-13,min(1e-11,1e-3*tol*t^2));
    end
    [PY,Lam,diagnostics,ok,reason] = mpgsa_checked_ssn(n,p,X,t,X-t*f_diff,mu*t,inner_tol,prox_fun,inner_iter,Lam,Dn,pDn,diagnostics);
    diagnostics.last_branch_count = 1;
    if ~ok
        diagnostics.stop_reason = reason;
        diagnostics.failure_stage = 'subproblem';
        break;
    end
    D = PY-X;
    normDsquared = norm(D,'fro')^2;
    scaledResidual = normDsquared/t^2;
    if ~isfinite(normDsquared) || ~isfinite(scaledResidual)
        diagnostics.stop_reason = 'nonfinite';
        diagnostics.failure_stage = 'residual';
        diagnostics.failure_message = 'The outer stopping residual is not finite.';
        break;
    end
    diagnostics.residual_valid = true;
    diagnostics.last_residual_norm = sqrt(normDsquared);
    diagnostics.last_residual_scaled_squared = scaledResidual;
    diagnostics.last_residual_step_size = t;
    diagnostics.last_residual_iteration = iteration(end);
    if scaledResidual < tol
        diagnostics.stop_reason = 'converged';
        break;
    end

    alpha = 1;
    accepted = false;
    while true
        [Z,reason,message] = mpgsa_polar(PY);
        if ~isempty(reason)
            diagnostics.stop_reason = reason;
            diagnostics.failure_stage = 'retraction';
            diagnostics.failure_message = message;
            break;
        end
        [trial,reason,message] = mpgsa_evaluate(option,Z,true,false);
        if ~isempty(reason)
            diagnostics.stop_reason = reason;
            diagnostics.failure_stage = 'trial_objective';
            diagnostics.failure_message = message;
            break;
        end
        F_trial = trial.F;
        % Keep the original Armijo inequality, including its strictness.
        if ~(F_trial > F(end)-0.5/t*alpha*normDsquared)
            accepted = true;
            break;
        end
        alpha = 0.5*alpha;
        num_linesearch = num_linesearch+1;
        if alpha < t_min
            num_inexact = num_inexact+1;
            diagnostics.stop_reason = 'line_search_failed';
            diagnostics.failure_stage = 'line_search';
            diagnostics.failure_message = 'No trial satisfied the line-search condition.';
            break;
        end
        PY = X+alpha*D;
    end
    if ~accepted
        break;
    end
    X_old = X;
    X = Z;
    state = trial;
    F(end+1) = state.F;
    times(end+1) = toc(tstart);
    iteration(end+1) = iter;
    % The tested direction belongs to the previous X, not this accepted trial.
    diagnostics.residual_valid = false;
end
end

output = mpgsa_solver_output(X,F,times,iteration,iter,num_linesearch,num_inexact,diagnostics,tstart);
X_MPGSA_dcKFan = output.X;
F_MPGSA_dcKFan = output.F(end);
sparsity = output.sparsity;
time_MPGSA_dcKFan = output.time;
flag_succ = output.flag_succ;
mean_ssn = output.mean_ssn;
Vf_stop = output.Vf_stop;
SSN_num = output.SSN_num;
inner_flag = output.SSN_fail;
diagnostics = output.diagnostics;
fprintf(1,'MPGSA_dcKFan:                 %1.3f         %1.6e           %1.4f         %3.6f              %d                  %1.2e          %d                 %d               %d\n',iter,F(end),time_MPGSA_dcKFan(end),sparsity,num_linesearch,Vf_stop,SSN_num,inner_flag,num_inexact);
end
