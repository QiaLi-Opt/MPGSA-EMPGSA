function mpgsa_validate_options(option, is_dc, is_nonsmooth, is_enhanced)
% Validate inputs before there is a feasible iterate to return on failure.
if ~isstruct(option) || ~isscalar(option)
    error('MPGSA:InvalidOptions','option must be a scalar structure.');
end
required = {'n','p','phi_init','B','mu','maxiter','tol','inner_iter'};
if is_nonsmooth
    required = [required, {'Ahalf','t'}];
else
    required = [required, {'A','type'}];
end
if is_dc
    required = [required, {'K'}];
end
if is_enhanced
    required = [required, {'eta'}];
end
for k = 1:numel(required)
    if ~isfield(option,required{k})
        error('MPGSA:InvalidOptions','Missing option.%s.',required{k});
    end
end
n = option.n;
p = option.p;
if ~finite_scalar(n) || ~finite_scalar(p) || n ~= fix(n) || ...
        p ~= fix(p) || p < 1 || n <= p
    error('MPGSA:InvalidOptions','Dimensions must be integers with n > p >= 1.');
end
X = option.phi_init;
if ~finite_matrix(X,[n,p])
    error('MPGSA:InvalidInitialPoint','phi_init must be a finite real n-by-p matrix.');
end
if norm(X'*X-eye(p),'fro') > 1e-8*max(1,sqrt(p))
    error('MPGSA:InvalidInitialPoint','phi_init must have orthonormal columns.');
end
if ~finite_matrix(option.B,[n,n])
    error('MPGSA:InvalidOptions','B must be a finite real n-by-n matrix.');
end
if is_nonsmooth
    if ~isa(option.Ahalf,'function_handle')
        error('MPGSA:InvalidOptions','Ahalf must be a function handle.');
    end
    if ~finite_scalar(option.t) || option.t <= 0
        error('MPGSA:InvalidOptions','t must be finite and positive.');
    end
else
    if ~finite_matrix(option.A,[n,n])
        error('MPGSA:InvalidOptions','A must be a finite real n-by-n matrix.');
    end
    if ~finite_scalar(option.type)
        error('MPGSA:InvalidOptions','type must be a finite real scalar.');
    end
end
if ~finite_scalar(option.mu) || option.mu < 0 || ...
        ~finite_scalar(option.tol) || option.tol <= 0
    error('MPGSA:InvalidOptions','mu must be nonnegative and tol must be positive.');
end
for field = {'maxiter','inner_iter'}
    value = option.(field{1});
    if ~finite_scalar(value) || value < 0 || value ~= fix(value)
        error('MPGSA:InvalidOptions','%s must be a nonnegative integer.',field{1});
    end
end
if is_dc && (~finite_scalar(option.K) || option.K ~= fix(option.K) || ...
        option.K < 1 || option.K > n*p)
    error('MPGSA:InvalidOptions','K must be an integer between 1 and n*p.');
end
if is_enhanced && (~finite_scalar(option.eta) || option.eta <= 0)
    error('MPGSA:InvalidOptions','eta must be finite and positive.');
end
end

function valid = finite_scalar(value)
valid = isnumeric(value) && isreal(value) && isscalar(value) && isfinite(value);
end

function valid = finite_matrix(value, expected_size)
valid = isnumeric(value) && isreal(value) && isequal(size(value),expected_size) ...
    && all(isfinite(value(:)));
end
