function [state,reason,message] = mpgsa_evaluate(option,X,is_dc,is_nonsmooth)
% Evaluate the objective at the exact, unthresholded iterate.
state = struct();
reason = '';
message = '';
try
    state.BX = option.B*X;
    if is_nonsmooth
        state.AX = option.Ahalf(X);
    else
        state.AX = option.A*X;
    end
catch exception
    reason = 'operator_failed';
    message = exception.message;
    return;
end
if ~isnumeric(state.AX) || ~isreal(state.AX) || ~isequal(size(state.AX),size(X)) ...
        || ~isnumeric(state.BX) || ~isreal(state.BX) || ~isequal(size(state.BX),size(X))
    reason = 'operator_failed';
    message = 'The objective operators must return a real matrix of the same size as X.';
    return;
end
if any(~isfinite(state.AX(:))) || any(~isfinite(state.BX(:)))
    reason = 'nonfinite';
    message = 'An objective operator returned nonfinite values.';
    return;
end
if is_nonsmooth
    state.normAX = sum(sum(abs(state.AX)));
    state.f = state.normAX^2;
else
    state.normAX = [];
    state.f = sum(sum(X.*state.AX));
end
state.g = sum(sum(X.*state.BX));
if ~isfinite(state.f) || ~isfinite(state.g)
    reason = 'nonfinite';
    message = 'The objective numerator or denominator is not finite.';
    return;
end
if state.g <= 0
    reason = 'invalid_domain';
    message = 'The objective denominator must be positive.';
    return;
end
magnitudes = abs(X);
state.F_without_h2 = -state.f/state.g + sum(option.mu.*sum(magnitudes));
state.F = state.F_without_h2;
if is_dc
    state.F = state.F - option.mu*kpNorm(magnitudes(:),option.K,1);
end
if ~isfinite(state.F)
    reason = 'nonfinite';
    message = 'The objective value is not finite.';
end
end
