function [x,k,res,flag] = conjgrad(A,b,tol,maxiter)
%CONJGRAD Conjugate gradients for a symmetric positive-definite operator.
% B and X may be matrices, with the Frobenius inner product. TOL is an
% absolute residual tolerance; it is not raised to a fixed floor.
% The first three outputs retain their original order. FLAG is 0 after
% convergence, 1 at the iteration limit, and 2 for a breakdown/nonfinite
% operator result. RES is always the explicitly recomputed ||B-A(X)||_F.

if nargin < 3, tol = 1e-7; end
if nargin < 4, maxiter = numel(b); end
validateattributes(b,{'numeric'},{'real','finite','nonempty'});
validateattributes(tol,{'numeric'},{'real','scalar','finite','positive'});
validateattributes(maxiter,{'numeric'},{'real','scalar','finite','integer','nonnegative'});
x = zeros(size(b));
r = b;
res = norm(r,'fro');
k = 0;
flag = 1;
if res <= tol
    flag = 0;
    return;
end
p = r;
rr = sum(r(:).*r(:));
for step = 1:maxiter
    Ap = A(p);
    if ~isequal(size(Ap),size(b)) || any(~isfinite(Ap(:)))
        flag = 2;
        break;
    end
    curvature = sum(p(:).*Ap(:));
    if ~isfinite(curvature) || curvature <= 0 || ~isfinite(rr)
        flag = 2;
        break;
    end
    alpha = rr/curvature;
    candidate = x+alpha*p;
    if ~isfinite(alpha) || any(~isfinite(candidate(:)))
        flag = 2;
        break;
    end
    x = candidate;
    k = step;
    r = r-alpha*Ap;
    rrNew = sum(r(:).*r(:));
    res = norm(r,'fro');
    if ~isfinite(res) || ~isfinite(rrNew)
        flag = 2;
        break;
    end
    if res <= tol
        % Check the true residual before reporting convergence.
        Ax = A(x);
        if ~isequal(size(Ax),size(b)) || any(~isfinite(Ax(:)))
            flag = 2;
            break;
        end
        r = b-Ax;
        res = norm(r,'fro');
        if res <= tol
            flag = 0;
            return;
        end
        % Restart if rounding made the recursive residual optimistic.
        rr = sum(r(:).*r(:));
        p = r;
    else
        p = r+(rrNew/rr)*p;
        rr = rrNew;
    end
end
Ax = A(x);
if ~isequal(size(Ax),size(b)) || any(~isfinite(Ax(:)))
    res = Inf;
    flag = 2;
else
    res = norm(b-Ax,'fro');
    if isfinite(res) && res <= tol
        flag = 0;
    elseif ~isfinite(res)
        flag = 2;
    end
end
end
