function [Z,reason,message] = mpgsa_polar(PY)
% Preserve the original polar formula, guarding its domain before division.
Z = [];
reason = '';
message = '';
gram = PY'*PY;
if any(~isfinite(gram(:))) || ~isreal(gram)
    reason = 'nonfinite';
    message = 'The retraction Gram matrix is not finite.';
    return;
end
try
    [U,SIGMA,S] = svd(gram);
    SIGMA = diag(SIGMA);
    if any(~isfinite(SIGMA)) || any(SIGMA <= 0)
        reason = 'retraction_failed';
        message = 'The polar retraction requires a positive definite Gram matrix.';
        return;
    end
    Z = PY*(U*diag(sqrt(1./SIGMA))*S');
catch exception
    reason = 'retraction_failed';
    message = exception.message;
    return;
end
if any(~isfinite(Z(:))) || ~isreal(Z)
    reason = 'nonfinite';
    message = 'The polar retraction returned nonfinite values.';
elseif norm(Z'*Z-eye(size(Z,2)),'fro') > 1e-8*max(1,sqrt(size(Z,2)))
    reason = 'retraction_failed';
    message = 'The polar retraction did not produce orthonormal columns.';
end
end
