function [out,flag_succ] = algo_MPGSA_dcKFan_max_nonsmooth(option)
% Organize solver output without discarding the last valid iterate on failure.
repo_root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(repo_root,'algorithm','dc_KyFan'));

[X,Fval,sparsity,time,end_iter,flag_succ,num_linesearch,mean_ssn,F, ...
    iteration,Vf_stop,SSN_num,SSN_fail,line_fail,diagnostics] = MPGSA_dcKFan_max_nonsmooth(option);

out.X = X;
out.time = time(end);
out.times = time;
out.iter = end_iter;
out.fval = Fval;
out.fvals = F;
out.spar = sparsity;
out.iteration = iteration;
out.num_linesearch = num_linesearch;
out.Vf_stop = Vf_stop;
out.SSN_num = SSN_num;
out.SSN_fail = SSN_fail;
out.line_fail = line_fail;
out.mean_ssn = mean_ssn;
out.SSN_iterations = diagnostics.ssn_iterations;
out.diagnostics = diagnostics;
out.converged = diagnostics.converged;
out.stop_reason = diagnostics.stop_reason;
end
