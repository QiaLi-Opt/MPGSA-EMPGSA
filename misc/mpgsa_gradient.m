function [gradient,reason,message,denominator_term] = mpgsa_gradient(option,state,is_nonsmooth)
% Smooth part of the subproblem, excluding the selected Ky Fan branch.
gradient = [];
reason = '';
message = '';
denominator_term = 2*state.f*state.BX/state.g^2;
if is_nonsmooth
    try
        adjoint = option.Ahalf(sign(state.AX));
    catch exception
        reason = 'operator_failed';
        message = exception.message;
        return;
    end
    if ~isnumeric(adjoint) || ~isreal(adjoint) || ~isequal(size(adjoint),size(state.AX))
        reason = 'operator_failed';
        message = 'Ahalf must return a real matrix of the same size as X.';
        return;
    end
    gradient = denominator_term - 2*state.normAX*adjoint/state.g;
else
    gradient = denominator_term - 2*state.AX/state.g;
end
if any(~isfinite(gradient(:)))
    reason = 'nonfinite';
    message = 'The subproblem gradient is not finite.';
end
end
