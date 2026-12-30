function problem = problem_dc_max(para,mu)
%% Construct the diagonal test problem using MATLAB's default quadprog call.
% para.n and para.K specify the dimension and Ky Fan parameter.
% Optional para.max_generation_attempts (default 100) bounds resampling when
% quadprog fails or the resulting fixture does not meet the original 1e-6
% stationarity tolerance. No alternate QP solver or minimizer is substituted.

if ~isstruct(para) || ~isscalar(para) || ~isfield(para, 'n') || ...
        ~isfield(para, 'K')
    error('problem_dc_max:InvalidParameters', 'para must contain n and K.');
end
n = para.n;
k = para.K;
if ~isnumeric(n) || ~isreal(n) || ~isscalar(n) || ~isfinite(n) || ...
        n ~= fix(n) || ~isnumeric(k) || ~isreal(k) || ~isscalar(k) || ...
        ~isfinite(k) || k ~= fix(k) || k < 1 || n < k + 2
    error('problem_dc_max:InvalidParameters', ...
        'n and K must be finite integers with K >= 1 and n >= K + 2.');
end
if ~isnumeric(mu) || ~isreal(mu) || ~isscalar(mu) || ~isfinite(mu) || mu < 0
    error('problem_dc_max:InvalidParameters', 'mu must be a finite nonnegative scalar.');
end
max_generation_attempts = 100;
if isfield(para, 'max_generation_attempts')
    max_generation_attempts = para.max_generation_attempts;
end
if ~isnumeric(max_generation_attempts) || ~isreal(max_generation_attempts) || ...
        ~isscalar(max_generation_attempts) || ~isfinite(max_generation_attempts) || ...
        max_generation_attempts < 1 || max_generation_attempts ~= fix(max_generation_attempts)
    error('problem_dc_max:InvalidParameters', ...
        'max_generation_attempts must be a positive finite integer.');
end
if exist('quadprog', 'file') == 0
    error('problem_dc_max:MissingQuadprog', ...
        'quadprog is required to construct this test problem.');
end

accepted = false;
last_failure = 'no candidate';
for generation_attempt = 1:max_generation_attempts
    % Retain the original k-by-k random draw so seeded paper trials consume
    % the same random numbers. Only its first column defines the fixture.
    Z = randn(k);
    Z = Z(:,1);
    [~,idx] = sort(abs(Z),'descend');
    sortZ = Z(idx);

    X_stationary = zeros(n,1);
    X_stationary(1:k) = sortZ + sign(sortZ);
    X_stationary(k+1:k+2) = X_stationary(k);
    X_stationary = X_stationary / norm(X_stationary,2);

    b = 10 * rand(n,1);
    b = sort(b,'descend');
    B = diag(b);
    if any(~isfinite(X_stationary)) || any(~isfinite(b)) || any(b <= 0)
        last_failure = 'nonfinite or degenerate random candidate';
        continue;
    end

    sub_KyFan = zeros(n,1);
    sub_KyFan(1:k) = sign(X_stationary(1:k));
    W = mu * (sign(X_stationary) - sub_KyFan);

    t = X_stationary' * B * X_stationary;
    U = 2 * B * X_stationary;
    M = -(diag(2 * X_stationary)/t - (U*(X_stationary .^ 2)')/(t^2));

    H = [M X_stationary]' * [M X_stationary];
    H=(H+H')/2;
    f = [M X_stationary]' * W;
    A1 = -ones(n,1);
    A1(end+1) = 0;
    A = diag(A1);
    c = zeros(n+1,1);
    if ~isfinite(t) || t <= 0 || any(~isfinite(H(:))) || any(~isfinite(f))
        last_failure = 'nonfinite quadratic program';
        continue;
    end

    try
        [x,~,flag,~] = quadprog(H,f,A,c);
    catch qp_error
        error('problem_dc_max:QuadprogError', ...
            'quadprog threw an error on generation attempt %d: %s', ...
            generation_attempt, qp_error.message);
    end
    if ~isnumeric(flag) || ~isreal(flag) || ~isscalar(flag) || ~isfinite(flag)
        last_failure = 'quadprog returned an invalid exit flag';
        continue;
    end
    if flag <= 0
        last_failure = sprintf('quadprog exitflag %g is not successful', flag);
        continue;
    end
    if ~isnumeric(x) || ~isreal(x) || ~isequal(size(x), [n+1,1]) || ...
            any(~isfinite(x))
        last_failure = 'quadprog returned an empty, malformed, or nonfinite solution';
        continue;
    end
    a = x(1:n);
    r = x(end);
    constraint_violation = max(0, -min(a));
    testeq = norm((W + M * a + r * X_stationary),'fro');
    if constraint_violation > 1e-8
        last_failure = sprintf('quadprog constraint violation %.3g exceeds 1e-8', constraint_violation);
    elseif ~isfinite(testeq) || testeq >= 1e-6
        last_failure = sprintf('stationarity residual %.3g does not meet 1e-6', testeq);
    elseif any(~isfinite(a ./ b))
        last_failure = 'nonfinite diagonal ratio in the known optimum';
    else
        accepted = true;
        break;
    end
end
if ~accepted
    error('problem_dc_max:GenerationFailed', ...
        ['Could not construct a valid fixture after %d attempts: %s. ' ...
         'Check quadprog diagnostics or explicitly increase para.max_generation_attempts.'], ...
        max_generation_attempts, last_failure);
end

A = diag(a);
problem.A = A;
problem.B = B;
problem.OptVal = -max(a./b);
X_noise = (X_stationary + 0.01 * (-1+2*rand));
X0 = X_noise / norm(X_noise,2);
problem.X0 = X0;
problem.mu = mu;
problem.Xstar = X_stationary;
problem.Xnoise = X_noise;
problem.generation_diagnostics = struct('attempts', generation_attempt, ...
    'qp_exitflag', flag, 'stationarity_residual', testeq, ...
    'constraint_violation', constraint_violation);
end
