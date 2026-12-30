function [success, stop_reason] = experiment_solver_status(output, flag, expected_size)
% Validate a solver run before counting it or using its projection in an SVM.
% A finite last iterate from a failed run is still a failed run. The original
% output and metrics are left intact for inspection by the experiment script.
success = false;
stop_reason = 'invalid_output';
if ~isstruct(output) || ~isscalar(output)
    return;
end
if isfield(output, 'stop_reason') && ischar(output.stop_reason) && ...
        isrow(output.stop_reason) && ~isempty(output.stop_reason)
    stop_reason = output.stop_reason;
else
    stop_reason = 'solver_failed';
end
if strcmp(stop_reason, 'converged')
    stop_reason = 'solver_failed';
end
if ~(isnumeric(flag) || islogical(flag)) || ~isreal(flag) || ...
        ~isscalar(flag) || ~isfinite(flag) || flag ~= 1
    return;
end
if isfield(output, 'converged')
    converged = output.converged;
    if ~(isnumeric(converged) || islogical(converged)) || ...
            ~isreal(converged) || ~isscalar(converged) || ...
            ~isfinite(converged) || converged ~= 1
        return;
    end
end

stop_reason = 'invalid_output';
if ~isfield(output, 'X') || ~isnumeric(output.X) || ...
        ~isreal(output.X) || ~isequal(size(output.X), expected_size)
    return;
end
if any(~isfinite(output.X(:)))
    stop_reason = 'nonfinite_output';
    return;
end
required_fields = {'fval', 'iter', 'time', 'spar'};
optional_fields = {'num_linesearch', 'Vf_stop', 'SSN_num', 'SSN_fail', 'line_fail'};
for field_id = 1:numel(required_fields)
    if ~isfield(output, required_fields{field_id})
        return;
    end
end
fields = [required_fields, optional_fields];
for field_id = 1:numel(fields)
    name = fields{field_id};
    if isfield(output, name)
        value = output.(name);
        if ~isnumeric(value) || ~isreal(value) || ~isscalar(value)
            return;
        end
        if ~isfinite(value)
            stop_reason = 'nonfinite_output';
            return;
        end
    end
end
success = true;
stop_reason = 'converged';
end
