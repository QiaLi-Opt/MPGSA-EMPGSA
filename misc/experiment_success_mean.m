function value = experiment_success_mean(values, success)
% Average only finite values from successful runs; no successes means NaN.
if ~isnumeric(values) || ~isreal(values) || ...
        ~(isnumeric(success) || islogical(success)) || ~isreal(success) || ...
        numel(values) ~= numel(success)
    error('Experiment:InvalidSummary', ...
        'Values and success flags must be real arrays with the same number of entries.');
end
values = values(:);
success = success(:);
eligible = (success == 1) & isfinite(values);
if any(eligible)
    value = mean(values(eligible));
else
    value = NaN;
end
end
